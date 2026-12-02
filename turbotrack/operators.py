import json
import os
import subprocess
import tempfile
import time

import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import deps, props, scene_build

_JOB = {"proc": None, "dir": None, "started": 0.0}


def _settings(context):
    return context.scene.turbotrack


def _redraw(context):
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type in ("VIEW_3D", "CLIP_EDITOR", "PROPERTIES"):
                area.tag_redraw()


# ------------------------------------------------------------------ footage

class TT_OT_load_footage(bpy.types.Operator, ImportHelper):
    """Load a video file or image sequence and set the scene up to match it"""
    bl_idname = "turbotrack.load_footage"
    bl_label = "Load Footage"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(
        default="*.mp4;*.mov;*.mkv;*.avi;*.mxf;*.webm;*.m4v;*.mts;*.m2ts;*.mpg;*.mpeg;*.wmv;*.flv;*.ogv;"
                "*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.exr;*.bmp;*.webp;*.dpx;*.cin",
        options={"HIDDEN"})

    def execute(self, context):
        try:
            clip = bpy.data.movieclips.load(self.filepath, check_existing=True)
        except Exception as e:
            self.report({"ERROR"}, "Cannot load footage: %s" % e)
            return {"CANCELLED"}
        s = _settings(context)
        s.clip = clip
        scene = context.scene
        w, h = clip.size[:]
        if w > 0 and h > 0:
            scene.render.resolution_x, scene.render.resolution_y = w, h
            scene.render.resolution_percentage = 100
        try:
            fps = float(clip.fps)
            if fps > 0:
                r = round(fps)
                if abs(fps - r) < 1e-3:
                    scene.render.fps, scene.render.fps_base = int(r), 1.0
                else:
                    import math
                    scene.render.fps = int(math.ceil(fps))
                    scene.render.fps_base = math.ceil(fps) / fps
        except Exception:
            pass
        scene.frame_start = clip.frame_start
        scene.frame_end = clip.frame_start + clip.frame_duration - 1
        scene.active_clip = clip
        self.report({"INFO"}, "Loaded %s: %dx%d, %d frames" % (clip.name, w, h, clip.frame_duration))
        return {"FINISHED"}


# -------------------------------------------------------------------- solve

class TT_OT_solve(bpy.types.Operator):
    """Track and solve the camera in the background (Blender stays responsive)"""
    bl_idname = "turbotrack.solve"
    bl_label = "Solve Camera"

    _timer = None

    @classmethod
    def poll(cls, context):
        s = _settings(context)
        return s.clip is not None and not s.running

    def execute(self, context):
        info = deps.env_info().get("info")
        if info is not None and not info.get("ok"):
            self.report({"ERROR"}, "Dependencies missing - click 'Install Dependencies' in the TurboTrack panel")
            return {"CANCELLED"}
        err = start_job(context)
        if err:
            self.report({"ERROR"}, err)
            return {"CANCELLED"}
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.25, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        st = poll_job(context)
        _redraw(context)
        if st is None:
            return {"PASS_THROUGH"}
        self._finish(context)
        if st.get("error"):
            self.report({"WARNING"} if st["error"] == "Cancelled" else {"ERROR"}, "TurboTrack: %s" % st["error"])
            return {"CANCELLED"}
        ok, msg = import_job(context, st["result"])
        self.report({"INFO"} if ok else {"ERROR"}, "TurboTrack: " + msg)
        return {"FINISHED"} if ok else {"CANCELLED"}

    def _finish(self, context):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        end_job(context)

    def cancel(self, context):
        self._finish(context)


def start_job(context):
    """Write the job file and launch the solver process. Returns an error string or None."""
    s = _settings(context)
    clip = s.clip
    if clip is None:
        return "No footage loaded"
    path = bpy.path.abspath(clip.filepath)
    if not os.path.exists(path):
        return "Footage file not found: %s" % path

    q = dict(props.QUALITY[s.quality])
    if s.adv_features:
        q["max_features"] = s.adv_features
    if s.adv_proxy:
        q["proxy_size"] = s.adv_proxy
    if s.adv_kf_gap:
        q["kf_max_gap"] = s.adv_kf_gap
    params = dict(q)
    params.update({
        "focal_mode": s.focal_mode, "focal_mm": s.focal_mm, "sensor_mm": s.sensor_mm,
        "refine_focal": bool(s.refine_focal) if s.focal_mode == "KNOWN" else True,
        "motion": s.motion, "distortion": s.distortion, "use_gpu": s.use_gpu,
        "hw_decode": s.hw_decode, "full_ba": s.full_ba, "outlier_px": s.outlier_px,
        "lens_mode": s.lens_mode, "use_metadata": s.use_metadata, "relink": s.relink,
    })
    first, last = 0, None
    if s.use_scene_range:
        first = max(0, context.scene.frame_start - clip.frame_start)
        last = max(first, context.scene.frame_end - clip.frame_start)
    job_dir = tempfile.mkdtemp(prefix="turbotrack_")
    job = {
        "footage": path, "out_dir": job_dir, "deps_dir": deps.deps_dir(),
        "first_frame": first, "last_frame": last,
        "expected_size": list(clip.size[:]), "params": params,
    }
    jp = os.path.join(job_dir, "job.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=1)
    log = open(os.path.join(job_dir, "stdout.txt"), "w")
    try:
        proc = subprocess.Popen([deps.python_exe(), "-s", os.path.join(deps.ENGINE_DIR, "worker.py"), jp],
                                stdout=log, stderr=subprocess.STDOUT, env=deps.clean_env(),
                                cwd=job_dir, **deps.subprocess_kwargs())
    except Exception as e:
        return "Could not start solver: %s" % e
    _JOB.update(proc=proc, dir=job_dir, started=time.time(), log=log)
    s.running = True
    s.progress = 0.0
    s.status = "Starting solver..."
    s.last_error = ""
    s.job_dir = job_dir
    return None


def _read_progress():
    p = os.path.join(_JOB["dir"], "progress.json")
    if not os.path.exists(p):
        return None
    for _ in range(3):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            time.sleep(0.02)
    return None


def poll_job(context):
    """Update progress; return the final state dict when finished, else None."""
    s = _settings(context)
    proc = _JOB["proc"]
    st = _read_progress()
    if st:
        s.progress = float(st.get("progress", 0.0))
        el = int(time.time() - _JOB["started"])
        s.status = "%s  [%d:%02d]" % (st.get("message") or st.get("stage", ""), el // 60, el % 60)
    finished = st is not None and st.get("done")
    if not finished and proc is not None and proc.poll() is not None:
        finished = True
        tail = ""
        try:
            with open(os.path.join(_JOB["dir"], "stdout.txt"), "r", errors="replace") as f:
                tail = f.read()[-600:]
        except Exception:
            pass
        st = {"error": "Solver process exited unexpectedly (code %s). %s" % (proc.returncode, tail)}
    if not finished:
        return None
    if st.get("error"):
        s.last_error = st["error"]
        s.status = "Cancelled" if st["error"] == "Cancelled" else "Failed"
    return st


def end_job(context):
    s = _settings(context)
    s.running = False
    try:
        _JOB["log"].close()
    except Exception:
        pass
    _JOB["proc"] = None


def import_job(context, path):
    """Build the Blender scene from a result file. Returns (ok, message)."""
    try:
        msg = _import(context, path)
        return True, msg
    except Exception as e:
        import traceback
        traceback.print_exc()
        s = _settings(context)
        s.last_error = "Import failed: %s" % e
        s.status = "Failed"
        return False, s.last_error


def _import(context, path):
    s = _settings(context)
    data = np.load(path)
    res = {k: data[k] for k in data.files}
    if "meta_sensor_mm" in res and s.focal_mode == "AUTO" and s.camera_preset == "CUSTOM":
        s.sensor_mm = float(res["meta_sensor_mm"])
    root, cam, pc = scene_build.build_scene(context, res, s.clip, s)
    n_solved = int(res["solved"].sum())
    s.has_result = True
    s.res_rms = float(res["rms"])
    s.res_solved = n_solved
    s.res_frames = int(len(res["solved"]))
    s.res_focal_mm = float(res["focal_px"]) * s.sensor_mm / float(res["width"])
    s.res_k1 = float(res["k1"])
    s.res_time = time.time() - _JOB["started"]
    s.res_points = int(len(res["points"]))
    s.res_tripod = bool(res["tripod"])
    s.res_zoom = bool(res.get("zoom", False))
    s.res_camera = str(res.get("camera_name", ""))
    s.res_gps = ""
    s.progress = 1.0
    if s.auto_orient and not s.res_tripod and len(res["points"]) >= 10:
        try:
            context.view_layer.update()
            scene_build.orient(context.scene, root, cam, pc, cam_height=s.camera_height)
        except Exception as e:
            print("TurboTrack: auto orient failed:", e)
    elif s.res_tripod:
        try:
            context.view_layer.update()
            C, Fw, Up = scene_build.camera_samples(cam, context.scene)
            up = Up.mean(0)
            Q = scene_build.rotation_to_z(up / np.linalg.norm(up))
            M = np.eye(4)
            M[:3, :3] = Q
            M[:3, 3] = -Q @ C[0] + np.array([0, 0, s.camera_height])
            scene_build.apply_world_transform(root, M)
        except Exception as e:
            print("TurboTrack: tripod orient failed:", e)
    if s.use_gps_scale and "gps_enu" in res and not s.res_tripod:
        try:
            context.view_layer.update()
            ok, msg = scene_build.gps_scale(context.scene, root, cam, res)
            s.res_gps = msg
            print("TurboTrack GPS:", msg)
        except Exception as e:
            print("TurboTrack: GPS scale failed:", e)
    # look through the solved camera
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                for sp in area.spaces:
                    if sp.type == "VIEW_3D":
                        sp.region_3d.view_perspective = "CAMERA"
    s.status = "Solved %d/%d frames, error %.2f px in %.0fs" % (n_solved, s.res_frames, s.res_rms, s.res_time)
    try:
        bpy.ops.ed.undo_push(message="TurboTrack Solve")
    except Exception:
        pass
    return s.status



class TT_OT_cancel(bpy.types.Operator):
    """Stop the running solve"""
    bl_idname = "turbotrack.cancel"
    bl_label = "Cancel Solve"

    def execute(self, context):
        if _JOB.get("dir"):
            try:
                open(os.path.join(_JOB["dir"], "cancel"), "w").close()
            except OSError:
                pass
        proc = _JOB.get("proc")
        if proc is not None:
            def killer():
                if proc.poll() is None:
                    proc.kill()
                return None
            bpy.app.timers.register(killer, first_interval=5.0)
        return {"FINISHED"}


class TT_OT_open_log(bpy.types.Operator):
    """Open the solve log in Blender's text editor"""
    bl_idname = "turbotrack.open_log"
    bl_label = "Show Solve Log"

    def execute(self, context):
        d = _settings(context).job_dir
        p = os.path.join(d, "solve_log.txt")
        if not d or not os.path.exists(p):
            self.report({"WARNING"}, "No log available")
            return {"CANCELLED"}
        name = "TurboTrack_log.txt"
        txt = bpy.data.texts.get(name) or bpy.data.texts.new(name)
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            txt.from_string(f.read())
        self.report({"INFO"}, "Log loaded into Text Editor as '%s'" % name)
        return {"FINISHED"}


# ------------------------------------------------------------- dependencies

class TT_OT_install_deps(bpy.types.Operator):
    """Download and install PyTorch (GPU), OpenCV and NumPy for the solver (one-time, ~3 GB)"""
    bl_idname = "turbotrack.install_deps"
    bl_label = "Install Dependencies"

    gpu: EnumProperty(items=[("auto", "Auto", ""), ("cuda", "NVIDIA CUDA", ""), ("cpu", "CPU only", "")],
                      default="auto")
    _timer = None

    def execute(self, context):
        if deps.install_running():
            return {"CANCELLED"}
        deps.start_install(self.gpu)
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.5, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        deps.install_state()
        _redraw(context)
        if deps.install_running():
            return {"PASS_THROUGH"}
        context.window_manager.event_timer_remove(self._timer)
        st = deps.install_state() or {}
        if st.get("error"):
            self.report({"ERROR"}, "TurboTrack install failed: %s" % st["error"])
        else:
            self.report({"INFO"}, "TurboTrack dependencies installed")
        deps.check_env_async(force=True)
        return {"FINISHED"}


class TT_OT_check_deps(bpy.types.Operator):
    """Re-check the solver environment (GPU, PyTorch, OpenCV)"""
    bl_idname = "turbotrack.check_deps"
    bl_label = "Re-check"

    def execute(self, context):
        deps.check_env_async(force=True)
        return {"FINISHED"}


# ----------------------------------------------------------- scene tools

def _solve_objects(op):
    root = scene_build.find_role("root")
    cam = scene_build.find_role("camera")
    pc = scene_build.find_role("points")
    if root is None or cam is None or pc is None:
        op.report({"ERROR"}, "No TurboTrack solve in this file - solve a camera first")
        return None
    return root, cam, pc


def _ensure_object_mode(context):
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
        return True
    return False


class TT_OT_auto_orient(bpy.types.Operator):
    """Automatically find the floor, make it Z-up, put the origin where the camera looks and set scale from camera height"""
    bl_idname = "turbotrack.auto_orient"
    bl_label = "Auto Orient"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        objs = _solve_objects(self)
        if not objs:
            return {"CANCELLED"}
        _ensure_object_mode(context)
        root, cam, pc = objs
        root.matrix_world.identity()
        context.view_layer.update()
        found = scene_build.orient(context.scene, root, cam, pc, cam_height=_settings(context).camera_height)
        self.report({"INFO"} if found else {"WARNING"},
                    "Floor found and aligned" if found else
                    "No clear floor found - used camera up direction instead (use 'Floor from Selection')")
        return {"FINISHED"}


class TT_OT_floor_from_selection(bpy.types.Operator):
    """Select 3 or more points on the floor (Edit Mode on TT_PointCloud), then click to make them the floor"""
    bl_idname = "turbotrack.floor_from_selection"
    bl_label = "Floor from Selection"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        objs = _solve_objects(self)
        if not objs:
            return {"CANCELLED"}
        was_edit = _ensure_object_mode(context)
        root, cam, pc = objs
        P = scene_build.selected_world_points(pc)
        if len(P) < 3:
            self.report({"ERROR"}, "Select at least 3 points of TT_PointCloud in Edit Mode")
            return {"CANCELLED"}
        c, n = scene_build.fit_plane(P)
        context.view_layer.update()
        scene_build.orient(context.scene, root, cam, pc, floor_c=c, floor_n=n, origin=c,
                           cam_height=_settings(context).camera_height)
        if was_edit:
            bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class TT_OT_origin_from_selection(bpy.types.Operator):
    """Move the scene so the selected point(s) become the world origin"""
    bl_idname = "turbotrack.origin_from_selection"
    bl_label = "Origin from Selection"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        objs = _solve_objects(self)
        if not objs:
            return {"CANCELLED"}
        was_edit = _ensure_object_mode(context)
        root, cam, pc = objs
        P = scene_build.selected_world_points(pc)
        if len(P) < 1:
            self.report({"ERROR"}, "Select at least 1 point of TT_PointCloud in Edit Mode")
            return {"CANCELLED"}
        M = np.eye(4)
        M[:3, 3] = -P.mean(0)
        scene_build.apply_world_transform(root, M)
        if was_edit:
            bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class TT_OT_scale_from_selection(bpy.types.Operator):
    """Select exactly 2 points with a known real-world distance, set the distance, then click"""
    bl_idname = "turbotrack.scale_from_selection"
    bl_label = "Set Scale from 2 Points"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        objs = _solve_objects(self)
        if not objs:
            return {"CANCELLED"}
        was_edit = _ensure_object_mode(context)
        root, cam, pc = objs
        P = scene_build.selected_world_points(pc)
        if len(P) != 2:
            self.report({"ERROR"}, "Select exactly 2 points of TT_PointCloud in Edit Mode")
            return {"CANCELLED"}
        d = float(np.linalg.norm(P[0] - P[1]))
        if d < 1e-12:
            return {"CANCELLED"}
        s = _settings(context).scale_distance / d
        M = np.eye(4)
        M[:3, :3] *= s
        scene_build.apply_world_transform(root, M)
        if was_edit:
            bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class TT_OT_add_shadow_catcher(bpy.types.Operator):
    """Add a floor plane that only catches shadows (Cycles), for compositing CG onto the footage"""
    bl_idname = "turbotrack.add_shadow_catcher"
    bl_label = "Add Shadow Catcher"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _ensure_object_mode(context)
        scene = context.scene
        bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0, 0, 0))
        ob = context.active_object
        ob.name = "TT_ShadowCatcher"
        try:
            ob.is_shadow_catcher = True
        except Exception:
            pass
        scene.render.engine = "CYCLES"
        scene.render.film_transparent = True
        self.report({"INFO"}, "Shadow catcher added (render engine set to Cycles, transparent film)")
        return {"FINISHED"}


class TT_OT_add_test_object(bpy.types.Operator):
    """Add a test cube standing on the floor at the origin to check the track"""
    bl_idname = "turbotrack.add_test_object"
    bl_label = "Add Test Cube"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _ensure_object_mode(context)
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0, 0, 0.25))
        context.active_object.name = "TT_TestCube"
        return {"FINISHED"}


class TT_OT_setup_compositing(bpy.types.Operator):
    """Composite the render over the original footage (with matching lens distortion)"""
    bl_idname = "turbotrack.setup_compositing"
    bl_label = "Setup Compositing"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = _settings(context)
        scene = context.scene
        clip = s.clip
        if clip is None:
            self.report({"ERROR"}, "No footage loaded")
            return {"CANCELLED"}
        scene.render.film_transparent = True
        try:
            tree, out_node = self._get_tree(scene)
        except Exception as e:
            self.report({"ERROR"}, "Could not create compositor nodes: %s" % e)
            return {"CANCELLED"}
        nodes, links = tree.nodes, tree.links
        rl = nodes.new("CompositorNodeRLayers")
        rl.location = (-500, 200)
        mc = nodes.new("CompositorNodeMovieClip")
        mc.clip = clip
        mc.location = (-500, -150)
        src = rl.outputs["Image"]
        if abs(s.res_k1) > 1e-6:
            dist = nodes.new("CompositorNodeMovieDistortion")
            dist.clip = clip
            try:
                dist.distortion_type = "DISTORT"
            except Exception:
                pass
            dist.location = (-250, 200)
            links.new(src, dist.inputs[0])
            src = dist.outputs[0]
        ao = nodes.new("CompositorNodeAlphaOver")
        ao.location = (0, 0)
        # inputs: [factor?], background, foreground (names differ between versions)
        img_inputs = [i for i in ao.inputs if i.type == "RGBA"]
        links.new(mc.outputs["Image"], img_inputs[0])
        links.new(src, img_inputs[1])
        links.new(ao.outputs[0], out_node.inputs[0])
        try:
            viewer = nodes.new("CompositorNodeViewer")
            viewer.location = (250, -200)
            links.new(ao.outputs[0], viewer.inputs[0])
        except Exception:
            pass
        self.report({"INFO"}, "Compositing set up: render over footage")
        return {"FINISHED"}

    def _get_tree(self, scene):
        # Blender 5.x: compositor node groups
        if hasattr(scene, "compositing_node_group"):
            ng = bpy.data.node_groups.new("TurboTrack Compositing", "CompositorNodeTree")
            ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
            out = ng.nodes.new("NodeGroupOutput")
            out.location = (300, 0)
            scene.compositing_node_group = ng
            try:
                scene.render.use_compositing = True
            except Exception:
                pass
            return ng, out
        # Blender 4.x
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()
        out = tree.nodes.new("CompositorNodeComposite")
        out.location = (300, 0)
        return tree, out


classes = (
    TT_OT_load_footage, TT_OT_solve, TT_OT_cancel, TT_OT_open_log,
    TT_OT_install_deps, TT_OT_check_deps,
    TT_OT_auto_orient, TT_OT_floor_from_selection, TT_OT_origin_from_selection,
    TT_OT_scale_from_selection, TT_OT_add_shadow_catcher, TT_OT_add_test_object,
    TT_OT_setup_compositing,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
