"""Turn a solve result into a Blender scene: animated camera, point cloud,
footage background, lens settings, plus scene orientation helpers."""

import math

import bpy
import numpy as np
from mathutils import Matrix

ROLE = "turbotrack_role"
# OpenCV world (x right, y down, z forward) -> Blender world (z up)
A_CV2BL = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
FLIP_CAM = np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes -> Blender camera axes


def get_collection(scene):
    coll = bpy.data.collections.get("TurboTrack")
    if coll is None:
        coll = bpy.data.collections.new("TurboTrack")
    if coll.name not in scene.collection.children:
        try:
            scene.collection.children.link(coll)
        except RuntimeError:
            pass
    return coll


def find_role(role):
    for ob in bpy.data.objects:
        if ob.get(ROLE) == role:
            return ob
    return None


def remove_previous():
    for ob in list(bpy.data.objects):
        if ob.get(ROLE) in ("root", "camera", "points"):
            data = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if data is not None and data.users == 0:
                if isinstance(data, bpy.types.Camera):
                    bpy.data.cameras.remove(data)
                elif isinstance(data, bpy.types.Mesh):
                    bpy.data.meshes.remove(data)


# --------------------------------------------------------------- animation

def _fcurves_for(obj):
    ad = obj.animation_data
    act = ad.action if ad else None
    if act is None:
        return None
    try:  # Blender 4.4+ layered / slotted actions
        from bpy_extras import anim_utils
        cb = anim_utils.action_get_channelbag_for_slot(act, ad.action_slot)
        if cb is not None:
            return cb.fcurves
    except Exception:
        pass
    return getattr(act, "fcurves", None)


def set_animation(obj, frames, locs, eulers):
    """Fast keyframing of location + euler rotation for many frames."""
    n = len(frames)
    if n == 0:
        return
    obj.animation_data_clear()
    obj.location = locs[0]
    obj.rotation_euler = eulers[0]
    obj.keyframe_insert("location", frame=float(frames[0]))
    obj.keyframe_insert("rotation_euler", frame=float(frames[0]))
    fcs = _fcurves_for(obj)
    fast_ok = False
    if fcs is not None:
        try:
            data = {("location", i): locs[:, i] for i in range(3)}
            data.update({("rotation_euler", i): eulers[:, i] for i in range(3)})
            for fc in fcs:
                key = (fc.data_path, fc.array_index)
                if key not in data:
                    continue
                vals = data[key]
                kp = fc.keyframe_points
                if len(kp) < n:
                    kp.add(n - len(kp))
                co = np.empty(2 * n, np.float32)
                co[0::2] = frames
                co[1::2] = vals
                kp.foreach_set("co", co)
                try:
                    kp.foreach_set("interpolation", [1] * n)  # LINEAR
                except Exception:
                    for k in kp:
                        k.interpolation = "LINEAR"
                for k in kp:
                    k.handle_left_type = "AUTO_CLAMPED"
                    k.handle_right_type = "AUTO_CLAMPED"
                fc.update()
            fast_ok = True
        except Exception as e:  # pragma: no cover
            print("TurboTrack: fast keyframing failed, falling back:", e)
    if not fast_ok:
        obj.animation_data_clear()
        for f, l, e in zip(frames, locs, eulers):
            obj.location = l
            obj.rotation_euler = e
            obj.keyframe_insert("location", frame=float(f))
            obj.keyframe_insert("rotation_euler", frame=float(f))
        fcs = _fcurves_for(obj)
        if fcs is not None:
            for fc in fcs:
                for k in fc.keyframe_points:
                    k.interpolation = "LINEAR"


def set_lens_animation(cam_data, frames, lens_mm):
    """Animate the camera focal length (zoom shots)."""
    cam_data.animation_data_clear()
    cam_data.lens = float(lens_mm[0])
    cam_data.keyframe_insert("lens", frame=float(frames[0]))
    fcs = _fcurves_for(cam_data)
    n = len(frames)
    try:
        fc = [f for f in fcs if f.data_path == "lens"][0]
        kp = fc.keyframe_points
        if len(kp) < n:
            kp.add(n - len(kp))
        co = np.empty(2 * n, np.float32)
        co[0::2] = frames
        co[1::2] = lens_mm
        kp.foreach_set("co", co)
        for k in kp:
            k.interpolation = "LINEAR"
        fc.update()
    except Exception:
        cam_data.animation_data_clear()
        for f, l in zip(frames, lens_mm):
            cam_data.lens = float(l)
            cam_data.keyframe_insert("lens", frame=float(f))


def gps_scale(scene, root, cam, res):
    """Scale the solve to real metres using the DJI GPS track.
    Only applied when the flight path is long enough and the shapes agree."""
    enu = np.asarray(res["gps_enu"], float)
    solved = np.asarray(res["solved"], bool)
    ok = solved & np.isfinite(enu).all(1)
    if ok.sum() < 10:
        return False, "GPS: not enough samples"
    start = scene.frame_start - int(res["frame_ids"][np.nonzero(solved)[0][0]])
    idx = np.nonzero(ok)[0]
    cur = scene.frame_current
    C = []
    for i in idx:
        scene.frame_set(int(start + res["frame_ids"][i]))
        C.append(np.array(cam.matrix_world)[:3, 3].copy())
    scene.frame_set(cur)
    C = np.array(C)
    G = enu[idx]
    # spatial extent (robust to GPS jitter, unlike summed step lengths)
    path = float(np.linalg.norm(np.percentile(G, 95, axis=0) - np.percentile(G, 5, axis=0)))
    if path < 15.0:
        return False, "GPS: drone moved too little for GPS scale (%.1f m)" % path
    A = C - C.mean(0)
    B = G - G.mean(0)
    U, D, Vt = np.linalg.svd(B.T @ A)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1
    s = float(np.trace(np.diag(D) @ S) / max((A * A).sum(), 1e-12))
    Rm = U @ S @ Vt
    resid = np.sqrt(((s * (A @ Rm.T) - B) ** 2).sum(1).mean())
    if resid > 0.3 * np.sqrt((B * B).sum(1).mean()):
        return False, "GPS: path shape does not match the solve (%.1f m off), scale not applied" % resid
    M = np.eye(4)
    M[:3, :3] *= s
    apply_world_transform(root, M)
    return True, "GPS: scaled to real metres (moved %.0f m, fit %.1f m)" % (path, resid)


# ------------------------------------------------------------- point cloud

def point_display_group(radius):
    ng = bpy.data.node_groups.get("TT_PointDisplay")
    if ng is None:
        ng = bpy.data.node_groups.new("TT_PointDisplay", "GeometryNodeTree")
        ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gi = ng.nodes.new("NodeGroupInput")
        go = ng.nodes.new("NodeGroupOutput")
        m2p = ng.nodes.new("GeometryNodeMeshToPoints")
        m2p.name = "MeshToPoints"
        gi.location, m2p.location, go.location = (-300, 0), (0, 0), (300, 0)
        ng.links.new(gi.outputs[0], m2p.inputs["Mesh"])
        ng.links.new(m2p.outputs[0], go.inputs[0])
    try:
        ng.nodes["MeshToPoints"].inputs["Radius"].default_value = radius
    except Exception:
        pass
    return ng


def create_point_cloud(name, pts, cols, coll, radius):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", pts.astype(np.float32).ravel())
    if len(cols):
        try:
            attr = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
            rgba = np.ones((len(cols), 4), np.float32)
            rgba[:, :3] = (cols.astype(np.float32) / 255.0) ** 2.2
            attr.data.foreach_set("color", rgba.ravel())
            me.color_attributes.active_color = attr
        except Exception:
            pass
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    try:
        mod = ob.modifiers.new("PointDisplay", "NODES")
        mod.node_group = point_display_group(radius)
        mod.show_in_editmode = False
    except Exception as e:
        print("TurboTrack: point display modifier unavailable:", e)
    ob.hide_render = True
    ob.display_type = "SOLID"
    return ob


# ------------------------------------------------------------- main import

def build_scene(context, res, clip, settings):
    scene = context.scene
    if context.object is not None and context.object.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
    remove_previous()
    coll = get_collection(scene)

    W, H = int(res["width"]), int(res["height"])
    R_all, t_all, solved = res["R"], res["t"], res["solved"].astype(bool)
    frame_ids = res["frame_ids"].astype(int)
    f_px = float(res["focal_px"])
    k1, k2 = float(res["k1"]), float(res["k2"])
    sensor = float(settings.sensor_mm)
    start = clip.frame_start if clip is not None else scene.frame_start

    root = bpy.data.objects.new("TT_Solve", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.5
    root[ROLE] = "root"
    coll.objects.link(root)

    cam_data = bpy.data.cameras.new("TT_Camera")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = sensor
    cam_data.lens = f_px * sensor / W
    cam_data.clip_start = 0.01
    cam_data.clip_end = 10000.0
    cam = bpy.data.objects.new("TT_Camera", cam_data)
    cam[ROLE] = "camera"
    coll.objects.link(cam)
    cam.parent = root
    cam.rotation_mode = "XYZ"

    # poses
    idx = np.nonzero(solved)[0]
    frames = (start + frame_ids[idx]).astype(np.float64)
    locs = np.zeros((len(idx), 3))
    eulers = np.zeros((len(idx), 3))
    prev = None
    for j, i in enumerate(idx):
        R, t = R_all[i], t_all[i]
        C = -R.T @ t
        Rb = A_CV2BL @ R.T @ FLIP_CAM
        locs[j] = A_CV2BL @ C
        e = Matrix(Rb.tolist()).to_euler("XYZ", prev) if prev is not None else Matrix(Rb.tolist()).to_euler("XYZ")
        eulers[j] = e[:]
        prev = e
    set_animation(cam, frames, locs, eulers)
    if bool(res.get("zoom", False)) and "focal_frames" in res:
        set_lens_animation(cam_data, frames, res["focal_frames"][idx] * sensor / W)

    pts = res["points"] @ A_CV2BL.T if len(res["points"]) else np.zeros((0, 3))
    cols = res["colors"]
    extent = float(np.median(np.linalg.norm(pts - locs.mean(0), axis=1))) if len(pts) and len(locs) else 5.0
    radius = max(extent * 0.003, 1e-4) * settings.point_size
    pc = create_point_cloud("TT_PointCloud", pts, cols, coll, radius)
    pc[ROLE] = "points"
    pc.parent = root

    # scene + footage
    scene.camera = cam
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    fps = float(res.get("fps", 0) or 0)
    if clip is not None:
        try:
            fps = float(clip.fps) or fps
        except Exception:
            pass
    if fps > 0:
        r = round(fps)
        if abs(fps - r) < 1e-3:
            scene.render.fps, scene.render.fps_base = int(r), 1.0
        else:
            scene.render.fps = int(math.ceil(fps))
            scene.render.fps_base = math.ceil(fps) / fps
    if len(frames):
        scene.frame_start = int(frames[0])
        scene.frame_end = int(start + frame_ids[-1])
    if clip is not None:
        scene.active_clip = clip
        cam_data.show_background_images = True
        bg = cam_data.background_images.new()
        bg.source = "MOVIE_CLIP"
        bg.clip = clip
        bg.alpha = 1.0
        bg.display_depth = "BACK"
        try:
            bg.clip_user.use_render_undistorted = False
        except Exception:
            pass
        try:
            tc = clip.tracking.camera
            tc.sensor_width = sensor
            tc.units = "MILLIMETERS"
            tc.focal_length = f_px * sensor / W
            tc.distortion_model = "POLYNOMIAL"
            tc.k1, tc.k2, tc.k3 = k1, k2, 0.0
            try:
                tc.principal_point = (0.0, 0.0)
            except Exception:
                pass
        except Exception as e:
            print("TurboTrack: could not set clip lens data:", e)
    scene.frame_set(scene.frame_start)
    return root, cam, pc


# --------------------------------------------------------- orientation tools

def world_points(pc):
    me = pc.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(np.float64)
    M = np.array(pc.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def selected_world_points(pc):
    me = pc.data
    sel = np.zeros(len(me.vertices), bool)
    me.vertices.foreach_get("select", sel)
    return world_points(pc)[sel]


def camera_samples(cam, scene, n=60):
    """World-space camera centres, forward and up vectors over the shot."""
    fr = list(range(scene.frame_start, scene.frame_end + 1))
    step = max(1, len(fr) // n)
    cur = scene.frame_current
    C, Fw, Up = [], [], []
    for f in fr[::step]:
        scene.frame_set(f)
        M = np.array(cam.matrix_world)
        R = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
        C.append(M[:3, 3].copy())
        Fw.append(-R[:, 2])
        Up.append(R[:, 1])
    scene.frame_set(cur)
    return np.array(C), np.array(Fw), np.array(Up)


def fit_plane(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c)
    return c, Vt[-1]


def ransac_floor(P, up_prior, size, iters=400, seed=0):
    rng = np.random.default_rng(seed)
    tol = 0.012 * size
    best = None
    if len(P) < 10:
        return None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if n @ up_prior < 0:
            n = -n
        if n @ up_prior < math.cos(math.radians(35)):
            continue
        d = (P - s[0]) @ n
        inl = np.abs(d) < tol
        cnt = int(inl.sum())
        if best is None or cnt > best[0]:
            best = (cnt, inl)
    if best is None or best[0] < max(15, 0.04 * len(P)):
        return None
    c, n = fit_plane(P[best[1]])
    if n @ up_prior < 0:
        n = -n
    return c, n, best[1]


def rotation_to_z(n):
    n = n / np.linalg.norm(n)
    z = np.array([0, 0, 1.0])
    v = np.cross(n, z)
    s = np.linalg.norm(v)
    c = float(n @ z)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def apply_world_transform(root, M4):
    root.matrix_world = Matrix(M4.tolist()) @ root.matrix_world


def orient(scene, root, cam, pc, floor_c=None, floor_n=None, origin=None, cam_height=None):
    """Make the floor plane Z-up, aim the first camera along +Y, place the
    origin and optionally scale so the camera is at cam_height."""
    C, Fw, Up = camera_samples(cam, scene)
    up_prior = Up.mean(0)
    up_prior /= np.linalg.norm(up_prior)
    P = world_points(pc)
    size = float(np.median(np.linalg.norm(P - C.mean(0), axis=1))) if len(P) else 1.0
    found = True
    if floor_n is None:
        below = P[(P - C.mean(0)) @ up_prior < 0] if len(P) else P
        r = ransac_floor(below, up_prior, size) if len(below) >= 10 else None
        if r is None:
            found = False
            floor_n = up_prior
            h = (P - C.mean(0)) @ up_prior if len(P) else np.array([-1.0])
            floor_c = C.mean(0) + up_prior * float(np.percentile(h, 5))
        else:
            floor_c, floor_n, _ = r
    if (C.mean(0) - floor_c) @ floor_n < 0:
        floor_n = -floor_n
    Q = rotation_to_z(floor_n)
    # yaw: first camera looks along +Y
    f0 = Q @ Fw[0]
    yaw = math.atan2(f0[0], f0[1])
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    Q = Rz @ Q
    if origin is None:
        c0, d0 = C[0], Fw[0]
        denom = d0 @ floor_n
        lam = ((floor_c - c0) @ floor_n) / denom if abs(denom) > 1e-6 else -1
        if 0 < lam < 20 * size:
            origin = c0 + lam * d0
        else:
            origin = c0 - ((c0 - floor_c) @ floor_n) * floor_n
    else:
        # keep the chosen point but snap it onto the floor plane
        origin = origin - ((origin - floor_c) @ floor_n) * floor_n
    s = 1.0
    if cam_height:
        h0 = (C[0] - floor_c) @ floor_n
        if h0 > 1e-9:
            s = cam_height / h0
    M = np.eye(4)
    M[:3, :3] = s * Q
    M[:3, 3] = -s * (Q @ origin)
    apply_world_transform(root, M)
    return found
