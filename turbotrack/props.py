import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)

QUALITY = {
    # proxy long side, features, keyframe max gap, final BA iterations
    "FAST": dict(proxy_size=1280, max_features=1200, kf_max_gap=15, final_iters=12),
    "BALANCED": dict(proxy_size=1920, max_features=2000, kf_max_gap=12, final_iters=20),
    "BEST": dict(proxy_size=2560, max_features=3000, kf_max_gap=8, final_iters=30),
}


PRESETS = {
    "DJI_MINI2": dict(sensor_mm=6.17, focal_mm=4.49, distortion="K1"),
    "DJI_MINI3": dict(sensor_mm=9.6, focal_mm=6.72, distortion="K1"),
    "SONY_FF": dict(sensor_mm=35.9),
    "SONY_APSC": dict(sensor_mm=23.5),
    "PHONE": dict(sensor_mm=9.8, focal_mm=7.0, distortion="K1K2"),
}


def _apply_preset(s):
    pr = PRESETS.get(s.camera_preset)
    if not pr:
        return
    s.sensor_mm = pr["sensor_mm"]
    if "focal_mm" in pr:
        s.focal_mm = pr["focal_mm"]
    if "distortion" in pr:
        s.distortion = pr["distortion"]


class TT_Settings(bpy.types.PropertyGroup):
    clip: PointerProperty(name="Footage", type=bpy.types.MovieClip,
                          description="Movie clip to solve (use Load Footage to import a video or image sequence)")
    quality: EnumProperty(
        name="Quality",
        items=[("FAST", "Fast", "Quick preview solve (1280px tracking)"),
               ("BALANCED", "Balanced", "Recommended. 1920px tracking, 2000 features"),
               ("BEST", "Best", "Maximum accuracy (2560px tracking, 3000 features, dense keyframes)")],
        default="BALANCED")
    focal_mode: EnumProperty(
        name="Focal Length",
        items=[("AUTO", "Auto", "Estimate the focal length from the footage"),
               ("KNOWN", "Known", "Use the lens focal length and sensor width you enter (most accurate)")],
        default="AUTO")
    focal_mm: FloatProperty(name="Focal (mm)", default=35.0, min=1.0, max=2000.0,
                            description="Lens focal length in millimetres")
    sensor_mm: FloatProperty(name="Sensor Width (mm)", default=36.0, min=1.0, max=200.0,
                             description="Width of the camera sensor (Full frame = 36, Super35 = 24.89, "
                                         "APS-C = 23.5, MFT = 17.3, iPhone main ~ 9.8)")
    refine_focal: BoolProperty(name="Refine Known Focal", default=False,
                               description="Let the solver fine-tune the focal length you entered")
    lens_mode: EnumProperty(
        name="Lens",
        items=[("AUTO", "Auto Detect", "Detect whether the focal length changes during the shot (zoom)"),
               ("FIXED", "Fixed / Prime", "Focal length does not change during the shot"),
               ("ZOOM", "Zooming", "The lens zooms during the shot: solve a focal length for every frame")],
        default="AUTO")
    camera_preset: EnumProperty(
        name="Camera",
        items=[("CUSTOM", "Custom / Auto", "Use the sensor width below; metadata is read automatically"),
               ("DJI_MINI2", "DJI Mini 2 / Mini SE", "1/2.3\" sensor, 4.49 mm (24 mm equivalent)"),
               ("DJI_MINI3", "DJI Mini 3 / 4 Pro", "1/1.3\" sensor, 24 mm equivalent"),
               ("SONY_FF", "Sony Full Frame (A7, A1, FX3...)", "35.9 mm sensor"),
               ("SONY_APSC", "Sony APS-C (A6xxx, ZV-E10, FX30)", "23.5 mm sensor"),
               ("PHONE", "Phone (main camera)", "Approx. 26 mm equivalent")],
        default="CUSTOM", update=lambda self, ctx: _apply_preset(self))
    use_metadata: BoolProperty(name="Read Camera Metadata", default=True,
                               description="Use DJI .SRT logs and Sony XML metadata (camera, lens, focal, GPS)")
    use_gps_scale: BoolProperty(name="Real-World Scale from GPS", default=True,
                                description="DJI clips with an .SRT log: scale the scene to real metres from GPS")
    relink: BoolProperty(name="Re-link Lost Tracks (experimental)", default=False,
                         description="Reconnect features lost in motion blur or occlusion")
    motion: EnumProperty(
        name="Camera Motion",
        items=[("AUTO", "Auto Detect", "Detect free-moving camera vs tripod/nodal pan"),
               ("FREE", "Free Move", "Handheld, dolly, drone, crane... (camera translates)"),
               ("TRIPOD", "Tripod / Nodal", "Camera only rotates (pan / tilt on a tripod)")],
        default="AUTO")
    distortion: EnumProperty(
        name="Lens Distortion",
        items=[("NONE", "None", "Assume no lens distortion"),
               ("K1", "Radial K1", "Solve one radial distortion coefficient (recommended)"),
               ("K1K2", "Radial K1+K2", "Solve two radial coefficients (wide / action-cam lenses)")],
        default="K1")
    use_scene_range: BoolProperty(name="Use Scene Frame Range", default=False,
                                  description="Only solve the scene's start/end frames instead of the whole clip")
    use_gpu: BoolProperty(name="Use GPU", default=True, description="Use CUDA / Metal for the solve")
    hw_decode: BoolProperty(name="Hardware Video Decoding", default=True)
    auto_orient: BoolProperty(name="Auto Orient Scene", default=True,
                              description="After solving, find the floor, make it Z-up and place the origin")
    camera_height: FloatProperty(name="Camera Height (m)", default=1.6, min=0.01, max=10000.0,
                                 description="Approximate height of the camera above the floor, used for scene scale")
    # advanced overrides (0 = use quality preset)
    adv_features: IntProperty(name="Features", default=0, min=0, max=20000,
                              description="Tracked features per frame (0 = preset)")
    adv_proxy: IntProperty(name="Tracking Resolution", default=0, min=0, max=8192,
                           description="Long side of the tracking proxy in pixels (0 = preset)")
    adv_kf_gap: IntProperty(name="Max Keyframe Gap", default=0, min=0, max=200,
                            description="Maximum frames between keyframes (0 = preset)")
    full_ba: BoolProperty(name="All-Frame Bundle Adjustment", default=True,
                          description="Jointly refine every frame on the GPU at the end (most accurate)")
    outlier_px: FloatProperty(name="Outlier Threshold (px @1080p)", default=2.5, min=0.5, max=20.0)
    point_size: FloatProperty(name="Point Display Size", default=1.0, min=0.01, max=100.0)
    scale_distance: FloatProperty(name="Distance", default=1.0, min=1e-6, unit="LENGTH",
                                  description="Real-world distance between the two selected points")

    # runtime state
    res_zoom: BoolProperty(default=False)
    res_camera: StringProperty(default="")
    res_gps: StringProperty(default="")
    running: BoolProperty(default=False)
    progress: FloatProperty(default=0.0, min=0.0, max=1.0, subtype="FACTOR")
    status: StringProperty(default="")
    last_error: StringProperty(default="")
    job_dir: StringProperty(default="")
    # results
    has_result: BoolProperty(default=False)
    res_rms: FloatProperty(default=0.0)
    res_solved: IntProperty(default=0)
    res_frames: IntProperty(default=0)
    res_focal_mm: FloatProperty(default=0.0)
    res_k1: FloatProperty(default=0.0)
    res_time: FloatProperty(default=0.0)
    res_points: IntProperty(default=0)
    res_tripod: BoolProperty(default=False)


def register():
    bpy.utils.register_class(TT_Settings)
    bpy.types.Scene.turbotrack = PointerProperty(type=TT_Settings)


def unregister():
    del bpy.types.Scene.turbotrack
    bpy.utils.unregister_class(TT_Settings)
