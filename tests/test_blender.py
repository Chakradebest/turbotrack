"""Run with a Python that has `bpy` (pip install bpy) or: blender -b -P test_blender.py -- <video> <result.npz>"""
import os, sys
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
video, result = argv[0], argv[1]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
print("Blender", bpy.app.version_string)
import turbotrack
turbotrack.register()
from turbotrack import scene_build

assert bpy.ops.turbotrack.load_footage(filepath=video) == {"FINISHED"}
scene = bpy.context.scene
s = scene.turbotrack
print("clip", s.clip.name, tuple(s.clip.size), s.clip.frame_duration, "scene range", scene.frame_start, scene.frame_end)
data = np.load(result); res = {k: data[k] for k in data.files}
root, cam, pc = scene_build.build_scene(bpy.context, res, s.clip, s)

fc = scene_build._fcurves_for(cam)
print("fcurves", len(fc), "keys per curve", [len(f.keyframe_points) for f in fc][:6])

def check(tag):
    W, H = res["width"], res["height"]
    errs = []
    P = scene_build.world_points(pc)
    Xcv = res["points"]
    for fi in [0, 57, len(res["frame_ids"]) - 1]:
        frame = s.clip.frame_start + int(res["frame_ids"][fi])
        scene.frame_set(frame)
        R, t, f = res["R"][fi], res["t"][fi], res["focal_px"]
        Pc = Xcv @ R.T + t
        ok = Pc[:, 2] > 0
        u = f * Pc[ok, 0] / Pc[ok, 2] + W / 2
        v = f * Pc[ok, 1] / Pc[ok, 2] + H / 2
        bl = np.array([world_to_camera_view(scene, cam, Vector(p))[:2] for p in P[ok]])
        errs.append(np.abs(bl[:, 0] * W - u).max()); errs.append(np.abs((1 - bl[:, 1]) * H - v).max())
    print(tag, "max |blender projection - solver projection| = %.2e px" % max(errs))
    assert max(errs) < 1e-2

check("before orient")
bpy.context.view_layer.update()
found = scene_build.orient(scene, root, cam, pc, cam_height=1.6)
bpy.context.view_layer.update()
check("after orient ")
C, Fw, Up = scene_build.camera_samples(cam, scene)
print("auto orient: floor found", found, "| first camera height %.3f" % C[0][2], "| up vector", np.round(Up[0], 3))

# operators
bpy.context.view_layer.objects.active = pc
for op in ["add_test_object", "add_shadow_catcher", "setup_compositing", "auto_orient"]:
    r = getattr(bpy.ops.turbotrack, op)()
    print(op, r)
# manual floor from selection: select 10 lowest points
me = pc.data
P = scene_build.world_points(pc)
sel = np.zeros(len(P), bool); sel[np.argsort(P[:, 2])[:30]] = True
me.vertices.foreach_set("select", sel)
bpy.context.view_layer.objects.active = pc
print("floor_from_selection", bpy.ops.turbotrack.floor_from_selection())
sel[:] = False; sel[:2] = True; me.vertices.foreach_set("select", sel)
s.scale_distance = 2.0
print("scale_from_selection", bpy.ops.turbotrack.scale_from_selection())
P = scene_build.selected_world_points(pc)
print("distance after scale: %.4f" % np.linalg.norm(P[0] - P[1]))
print("origin_from_selection", bpy.ops.turbotrack.origin_from_selection())
print("selected centroid after origin:", np.round(scene_build.selected_world_points(pc).mean(0), 6))
check("after tools  ")
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(result), "test_scene.blend"))
turbotrack.unregister()
print("ALL BLENDER TESTS PASSED")
