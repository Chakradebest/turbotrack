"""Blender-side test: animated zoom lens + GPS real-world scale (uses a solved result + its GT)."""
import os, sys
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
video, result, gt = argv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy
import turbotrack
turbotrack.register()
from turbotrack import scene_build
bpy.ops.turbotrack.load_footage(filepath=video)
scene = bpy.context.scene; s = scene.turbotrack
d = np.load(result); res = {k: d[k] for k in d.files}
g = np.load(gt)
n = len(res["frame_ids"])
# fake zoom: focal ramps 1x -> 1.5x
res["zoom"] = np.array(True)
res["focal_frames"] = res["focal_px"] * np.linspace(1.0, 1.5, n)
# fake GPS: true camera centres, in metres (x7.3), rotated 40 deg about up, plus 0.3 m noise
Cg = -np.einsum("nji,nj->ni", g["R"], g["t"])[res["frame_ids"]]
enu = np.stack([Cg[:, 0], Cg[:, 2], -Cg[:, 1]], 1) * 7.3
a = np.radians(40); Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
res["gps_enu"] = enu @ Rz.T + np.random.default_rng(0).normal(0, 0.3, enu.shape)
root, cam, pc = scene_build.build_scene(bpy.context, res, s.clip, s)
bpy.context.view_layer.update()
lens = []
for f in (scene.frame_start, (scene.frame_start + scene.frame_end) // 2, scene.frame_end):
    scene.frame_set(f); lens.append(cam.data.lens)
print("lens mm over shot:", np.round(lens, 2), "expected ratio 1.5 ->", round(lens[-1] / lens[0], 3))
assert abs(lens[-1] / lens[0] - 1.5) < 1e-3
scene_build.orient(scene, root, cam, pc, cam_height=1.6)
bpy.context.view_layer.update()
ok, msg = scene_build.gps_scale(scene, root, cam, res)
print(msg)
C = []
for f in range(scene.frame_start, scene.frame_end + 1):
    scene.frame_set(f); C.append(np.array(cam.matrix_world)[:3, 3].copy())
L = np.linalg.norm(np.diff(np.array(C), axis=0), axis=1).sum()
Lg = np.linalg.norm(np.diff(enu, axis=0), axis=1).sum()
print("camera path after GPS scale: %.2f m (true %.2f m, %.1f%% off)" % (L, Lg, 100 * abs(L - Lg) / Lg))
assert ok and abs(L - Lg) / Lg < 0.03
print("ZOOM + GPS BLENDER TEST PASSED")
