"""Full in-Blender flow: load footage -> launch solver process -> poll -> import.
Run with a Python that has bpy (pip install bpy) plus the solver deps."""
import os, sys, time
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
video = argv[0]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bpy
import turbotrack
turbotrack.register()
from turbotrack import operators, deps
deps.check_env_async(force=True)
while not deps.env_info()["checked"]:
    time.sleep(0.2)
print("env:", deps.env_info()["info"].get("summary"), deps.env_info()["info"].get("error"))
bpy.ops.turbotrack.load_footage(filepath=video)
ctx = bpy.context
s = ctx.scene.turbotrack
s.quality = "FAST"
mode = argv[1] if len(argv) > 1 else "full"
if mode == "range":
    s.use_scene_range = True
    ctx.scene.frame_start, ctx.scene.frame_end = 31, 150
err = operators.start_job(ctx)
assert err is None, err
t0 = time.time(); last = None; cancelled = False
while True:
    st = operators.poll_job(ctx)
    if s.status != last:
        last = s.status
        print("  %5.1f%% %s" % (s.progress * 100, s.status))
    if mode == "cancel" and not cancelled and s.progress > 0.2:
        bpy.ops.turbotrack.cancel(); cancelled = True
    if st is not None:
        break
    time.sleep(0.5)
operators.end_job(ctx)
if st.get("error"):
    print("RESULT ERROR:", st["error"]); 
    assert mode == "cancel" and st["error"] == "Cancelled"
    print("CANCEL TEST PASSED"); sys.exit(0)
ok, msg = operators.import_job(ctx, st["result"])
print(ok, msg)
assert ok
cam = ctx.scene.camera
print("camera", cam.name, "lens %.2fmm" % cam.data.lens, "frames", ctx.scene.frame_start, ctx.scene.frame_end)
print("clip lens: focal %.2f k1 %.4f" % (s.clip.tracking.camera.focal_length, s.clip.tracking.camera.k1))
print("IN-BLENDER SOLVE TEST PASSED (%s) in %.1fs" % (mode, time.time() - t0))
