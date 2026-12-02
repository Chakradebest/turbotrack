import bpy

from . import deps


def quality_label(rms, width):
    # thresholds in pixels at 1080p-equivalent
    r = rms / max(width / 1920.0, 1e-6)
    if r < 0.5:
        return "Excellent", "CHECKMARK"
    if r < 1.0:
        return "Good", "CHECKMARK"
    if r < 2.0:
        return "Usable - check it", "INFO"
    return "Poor - see tips", "ERROR"


def draw_env(layout):
    info = deps.env_info()
    box = layout.box()
    if deps.install_running():
        st = deps.install_state() or {}
        box.label(text="Installing dependencies...", icon="IMPORT")
        box.label(text=(st.get("message") or "")[:70])
        for line in (st.get("log") or [])[-3:]:
            box.label(text=line[:70])
        return False
    if info.get("running") and not info.get("checked"):
        box.label(text="Checking GPU / dependencies...", icon="TIME")
        return False
    i = info.get("info")
    if i is None:
        deps.check_env_async()
        box.label(text="Checking GPU / dependencies...", icon="TIME")
        return False
    if not i.get("ok"):
        box.label(text="Solver dependencies not installed", icon="ERROR")
        box.label(text="One-time download (~3 GB, a few minutes)")
        row = box.row()
        row.scale_y = 1.4
        row.operator("turbotrack.install_deps", icon="IMPORT")
        st = deps.install_state()
        if st and st.get("error"):
            box.label(text=st["error"][:80], icon="ERROR")
        box.operator("turbotrack.check_deps", icon="FILE_REFRESH")
        return False
    row = box.row()
    gpu = i.get("cuda") or "Metal" in i.get("device", "")
    row.label(text=i.get("device", "CPU"), icon="CHECKMARK" if gpu else "INFO")
    row.operator("turbotrack.check_deps", text="", icon="FILE_REFRESH")
    if not gpu:
        box.label(text="No GPU acceleration - solve runs on CPU", icon="INFO")
    return True


class TT_PT_main(bpy.types.Panel):
    bl_label = "TurboTrack Camera Solver"
    bl_idname = "TT_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TurboTrack"

    def draw(self, context):
        layout = self.layout
        s = context.scene.turbotrack
        ready = draw_env(layout)

        # 1. footage
        col = layout.column(align=True)
        col.label(text="1. Footage", icon="FILE_MOVIE")
        row = col.row(align=True)
        row.prop(s, "clip", text="")
        row.operator("turbotrack.load_footage", text="", icon="FILEBROWSER")
        if s.clip is None:
            col.operator("turbotrack.load_footage", icon="FILE_MOVIE")
        else:
            c = s.clip
            col.label(text="%d x %d  |  %d frames  |  %.3g fps" % (c.size[0], c.size[1], c.frame_duration, c.fps))

        # 2. camera
        layout.separator()
        col = layout.column()
        col.label(text="2. Camera", icon="CAMERA_DATA")
        col.prop(s, "camera_preset")
        col.prop(s, "motion")
        col.prop(s, "lens_mode")
        col.prop(s, "focal_mode")
        if s.focal_mode == "KNOWN":
            sub = col.column(align=True)
            sub.prop(s, "focal_mm")
            sub.prop(s, "sensor_mm")
            sub.prop(s, "refine_focal")
        col.prop(s, "distortion")
        col.prop(s, "quality")

        # 3. solve
        layout.separator()
        col = layout.column()
        col.label(text="3. Solve", icon="TRACKING")
        if s.running:
            col.progress(factor=s.progress, type="BAR", text="%d%%" % int(s.progress * 100))
            col.label(text=s.status[:80])
            col.operator("turbotrack.cancel", icon="CANCEL")
        else:
            row = col.row()
            row.scale_y = 2.0
            row.enabled = ready and s.clip is not None
            row.operator("turbotrack.solve", icon="PLAY")
            if s.last_error:
                box = col.box()
                for i, chunk in enumerate([s.last_error[j:j + 60] for j in range(0, min(len(s.last_error), 240), 60)]):
                    box.label(text=chunk, icon="ERROR" if i == 0 else "BLANK1")
                box.operator("turbotrack.open_log", icon="TEXT")


class TT_PT_advanced(bpy.types.Panel):
    bl_label = "Advanced"
    bl_parent_id = "TT_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TurboTrack"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = context.scene.turbotrack
        col = self.layout.column()
        col.prop(s, "use_scene_range")
        col.prop(s, "use_metadata")
        col.prop(s, "use_gps_scale")
        col.prop(s, "relink")
        col.prop(s, "use_gpu")
        col.prop(s, "hw_decode")
        col.prop(s, "full_ba")
        col.prop(s, "adv_features")
        col.prop(s, "adv_proxy")
        col.prop(s, "adv_kf_gap")
        col.prop(s, "outlier_px")
        col.prop(s, "auto_orient")


class TT_PT_result(bpy.types.Panel):
    bl_label = "Result & Scene Setup"
    bl_parent_id = "TT_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TurboTrack"

    @classmethod
    def poll(cls, context):
        return context.scene.turbotrack.has_result

    def draw(self, context):
        s = context.scene.turbotrack
        layout = self.layout
        box = layout.box()
        w = context.scene.render.resolution_x
        lbl, icon = quality_label(s.res_rms, w)
        box.label(text="Solve error: %.3f px  (%s)" % (s.res_rms, lbl), icon=icon)
        box.label(text="Frames solved: %d / %d" % (s.res_solved, s.res_frames))
        box.label(text="Focal: %.2f mm%s  |  k1 %.4f" % (s.res_focal_mm, " (zoom, animated)" if s.res_zoom else "",
                                                           s.res_k1))
        if s.res_camera:
            box.label(text="Camera: " + s.res_camera, icon="CAMERA_DATA")
        if s.res_gps:
            box.label(text=s.res_gps[:70], icon="WORLD")
        box.label(text="%d points  |  %s  |  %.0f s" % (s.res_points, "Tripod" if s.res_tripod else "Free move",
                                                       s.res_time))
        box.operator("turbotrack.open_log", icon="TEXT")

        col = layout.column(align=True)
        col.label(text="Orientation", icon="ORIENTATION_GLOBAL")
        col.prop(s, "camera_height")
        col.operator("turbotrack.auto_orient", icon="AUTO")
        col.separator()
        col.label(text="Manual (select points in Edit Mode):")
        col.operator("turbotrack.floor_from_selection", icon="MESH_PLANE")
        col.operator("turbotrack.origin_from_selection", icon="OBJECT_ORIGIN")
        row = col.row(align=True)
        row.prop(s, "scale_distance")
        row.operator("turbotrack.scale_from_selection", text="Set Scale")

        col = layout.column(align=True)
        col.label(text="VFX Setup", icon="SCENE_DATA")
        col.operator("turbotrack.add_test_object", icon="MESH_CUBE")
        col.operator("turbotrack.add_shadow_catcher", icon="SHADING_RENDERED")
        col.operator("turbotrack.setup_compositing", icon="NODE_COMPOSITING")


class TT_PT_clip(bpy.types.Panel):
    """Same controls in the Movie Clip Editor"""
    bl_label = "TurboTrack"
    bl_space_type = "CLIP_EDITOR"
    bl_region_type = "UI"
    bl_category = "TurboTrack"

    def draw(self, context):
        TT_PT_main.draw(self, context)


classes = (TT_PT_main, TT_PT_advanced, TT_PT_result, TT_PT_clip)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
