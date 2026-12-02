# TurboTrack: Fast GPU Camera Solver for Blender

TurboTrack is a camera-tracking add-on for **Blender 4.2 – 5.x**. Point it at a video or image sequence (4K included), click **Solve Camera**, and you get an animated Blender camera that matches the footage, a 3D point cloud of the scene, the lens focal length and distortion, and a scene that's already oriented (floor = Z-up, sensible origin and scale). From there you can drop in CG objects, shadow catchers and compositing.

It's built for the case where COLMAP, GLOMAP or the built-in tracker take hours on a long shot.

---

## Why it's fast

| | COLMAP / GLOMAP on video | TurboTrack |
|---|---|---|
| Features | SIFT descriptors on every full-res 4K frame | Lucas-Kanade optical flow on a 1080–1440p proxy, frame to frame |
| Matching | Pairs of frames (exhaustive = N², e.g. 4 million pairs for 2 min @ 24 fps) | None needed, because tracks follow features through time |
| Solve | Every image is a "camera" in a huge unordered problem | Keyframes first, then every frame is registered and refined |
| Bundle adjustment | Ceres on the CPU | Custom Levenberg-Marquardt with implicit Schur complement + PCG in **PyTorch on the GPU (CUDA)** |
| Blender | Export → import round trip | Runs in a background process; Blender never freezes |

Most of the hours in GLOMAP/COLMAP go to treating a video like an unordered photo collection: extracting descriptors from every 4K frame, then matching frame pairs. Sequential tracking removes that step. The GPU then handles the heavy math (bundle adjustment over every frame).

### New in 1.1: built for drones, zoom lenses and difficult footage

| Problem | What TurboTrack does |
|---|---|
| **Zoom during the shot** (Sony zooms) | Solves a **focal length for every frame**. A smoothness prior on zoom *acceleration* keeps steady zooms free and removes jitter. Zoom is auto-detected by model comparison, including a multi-start search to escape the zoom-vs-dolly ambiguity. The Blender camera's lens is animated. |
| **Different lens/focal every shot** | Auto focal estimation per shot. It also reads camera metadata: DJI `.SRT` caption logs (focal, GPS), DJI model IDs (Mini 2 etc.), and Sony XAVC XML (body → sensor size, lens name → prime focal or zoom range). Metadata is only a *starting point*; the solver refines it. A prime lens skips zoom checks. |
| **Heavy motion blur / fast yaw** (Mini 2) | Every track is predicted from its own velocity plus the frame's global motion, measured by **phase correlation**, which survives blur because it relies on low frequencies. Tracking tolerances widen on blurred frames, and new features are only seeded on sharp frames. |
| **Lots of sky** | Grid cells without real texture (sky, haze, water, blank walls) fail an absolute corner-strength test and are put to sleep. Their feature budget moves to textured areas instead of producing junk tracks. |
| **No real-world scale** | DJI clips with an `.SRT` log: the GPS track scales the scene to **real metres**. It's only applied if the flight path is long enough (>15 m) and its shape matches the solve. |

Pipeline:
1. **Decode**: FFmpeg with hardware decoding where available, in its own thread.
2. **Track**: pyramidal LK, forward-backward checked, grid-distributed features, re-seeded continuously.
3. **Keyframes**: chosen automatically from parallax and track overlap.
4. **Model selection**: free-moving camera vs. tripod/nodal pan, detected automatically.
5. **Focal length**: estimated automatically (or entered by you), refined with radial lens distortion (K1 / K1+K2).
6. **Incremental keyframe solve**: robust PnP, triangulation, local + global GPU bundle adjustment, outlier rejection.
7. **Every frame**: registered, then one **joint GPU bundle adjustment over all frames** (no jitter from per-frame solving).
8. **Blender scene**: camera animation, point cloud, footage background, lens/distortion on the clip, auto floor/orientation.

---

## Install

1. Download `turbotrack-1.0.0.zip` (or build it: `python build_zip.py` → `dist/`).
2. In Blender: **Edit → Preferences → Get Extensions → (˅ menu, top right) → Install from Disk…** and pick the zip.
   *(Blender 4.1 and older: Preferences → Add-ons → Install…)*
3. Open the sidebar in the 3D Viewport (**N**) → **TurboTrack** tab.
4. Click **Install Dependencies** (one time). This downloads PyTorch with CUDA (about 3 GB) plus OpenCV into a private folder that only the solver uses. **Blender's own Python is not modified.** Allow network access if Blender asks.
   - The GPU is detected automatically. RTX 50-series (Blackwell) cards get a CUDA 12.8+ build.
   - When it finishes, the panel shows your GPU, e.g. `NVIDIA GeForce RTX 5080 (CUDA)`.
   - If Windows reports a path-too-long error, set **Preferences → Add-ons → TurboTrack → Dependency Folder** to a short path like `C:\TurboTrackDeps` and click Install again.

**GPU support:** NVIDIA (CUDA) is fully accelerated. Apple Silicon uses Metal. AMD and Intel GPUs, or no GPU, fall back to a multi-threaded CPU solve, which works but is slower.

---

## Use it (beginner workflow)

1. **Load Footage**: pick your `.mp4/.mov/.mkv/...` or the first image of a sequence (`.png/.jpg/.exr/.tif`). The scene resolution, frame rate and frame range are set to match.
2. **Camera**
   - *Camera Motion*: leave on **Auto Detect** (it works out handheld/drone/dolly vs. tripod pan).
   - *Focal Length*: **Auto**, or **Known** if you know the lens (e.g. 35 mm on a full-frame 36 mm sensor). Known is the most accurate.
   - *Lens Distortion*: **Radial K1** (default). Use **K1+K2** for GoPro and wide-angle lenses.
   - *Quality*: **Balanced** (default) · **Fast** for previews · **Best** for final shots.
3. **Solve Camera**. A progress bar shows each stage, and **Cancel** works at any time. Blender stays fully usable while it runs.
4. When it's done you're looking through the solved camera over your footage. The panel shows the **solve error**:
   - **< 0.5 px** (at 1080p) is excellent, **< 1 px** is good, and **> 2 px** means you should read the tips below.
5. **Scene setup** (Result panel):
   - **Auto Orient**: finds the floor, makes it Z-up, puts the origin where the camera looks, and scales so the camera sits at *Camera Height* (default 1.6 m).
   - Manual fixes: Tab into Edit Mode on `TT_PointCloud`, select points, then
     - **Floor from Selection** (3+ points on the ground)
     - **Origin from Selection**
     - **Set Scale** (exactly 2 points + their real distance)
   - **Add Test Cube** to check the track sticks.
   - **Add Shadow Catcher** gives a floor that only receives CG shadows (switches to Cycles + transparent film).
   - **Setup Compositing** composites the render over the plate, applying the solved lens distortion to the CG so it matches the footage.
6. Render. The camera, the plate and the distortion all line up.

The camera is parented to `TT_Solve`. Orientation tools only move that empty, so the solve itself is never damaged and you can re-orient as often as you like.

---

## DJI Mini 2 / Sony workflow

* **DJI:** turn on *Video Captions* in the DJI Fly app (camera settings). The drone then writes `DJI_xxxx.SRT` next to each clip. Keep the `.SRT` in the same folder with the same name as the video and TurboTrack reads it automatically (focal + GPS scale). Or pick **Camera: DJI Mini 2** in the panel.
* **Sony:** copy the `Cxxxx.MP4` together with its `CxxxxM01.XML` (or just the MP4, which also embeds the metadata). Body and lens are detected. For zoom lenses leave **Lens: Auto Detect**, or set **Zooming** if you know you zoomed.
* **Lens: Fixed / Prime** makes the solve faster when you know the focal length didn't change.

## Getting the best results

Camera tracking is geometry. The footage has to contain the information. No tracker (TurboTrack, SynthEyes, 3DEqualizer, PFTrack included) can get a perfect solve from every possible clip. These are the things that matter:

| Problem | What to do |
|---|---|
| Pure pan on a tripod | Fine. Auto detects it (or set *Tripod*). Note that a pan has no depth information, so the point cloud sits on a distant sphere. |
| Zoom during the shot | Supported (per-frame focal). Accuracy is lower than a fixed lens: about 5% absolute focal error on a 1.8× zoom in tests, though the zoom *ratio* and camera motion stay accurate. Set *Lens: Zooming* if auto-detect misses it. |
| Big moving objects (crowds, cars filling the frame) | Mostly handled by robust outlier rejection. If more than half the frame moves, the solve can fail. |
| Heavy motion blur / fast yaw | Handled by motion prediction and blur-aware tracking (tested with 30 frames of a 35 px smear). Frames where *everything* is smeared beyond recognition for a long stretch are interpolated and reported. |
| Mostly sky | Fine as long as some ground, horizon or structure is visible. A frame that is literally 100% blue sky has no geometry and can only be interpolated. |
| Featureless frames (blue/green screen without markers, sky, blank walls) | Add tracking markers on set. Nothing can track an empty surface. |
| Wrong focal length | Use **Known** focal length with the correct sensor width. Phone footage: around 26 mm equivalent → *Focal 26, Sensor 36*. |
| Wide/fisheye lens | Use *K1+K2*. Extreme fisheye (>120°) is outside the model. |
| Solve error high | Try *Quality: Best*, raise *Advanced → Features*, or check the log (**Show Solve Log**). |

Unsolved frames (if any) are left without keyframes and the panel tells you how many. The camera interpolates across them.

---

## Advanced settings

| Setting | Meaning |
|---|---|
| Use Scene Frame Range | Solve only the scene's start/end frames |
| Use GPU | Turn off to force CPU |
| Hardware Video Decoding | FFmpeg HW decode when available |
| All-Frame Bundle Adjustment | Final joint refinement of every frame (recommended) |
| Features / Tracking Resolution / Max Keyframe Gap | Override the quality preset |
| Outlier Threshold | Reprojection error (px at 1080p) above which a point is rejected |

Logs and intermediate results for every solve are written to a `turbotrack_*` folder in your temp directory (**Show Solve Log** opens it in Blender's Text Editor).

---

## Project layout

```
turbotrack/                 <- the add-on (zip this folder's contents)
  __init__.py               registration + preferences
  blender_manifest.toml     Blender extension manifest
  props.py ui.py operators.py scene_build.py deps.py
  engine/                   solver (no Blender imports, runs in its own process)
    worker.py               entry point launched by Blender
    video.py                decoding (HW accel, image sequences, EXR)
    tracker.py              KLT tracking
    sfm.py                  keyframes, init, incremental solve, zoom/tripod model selection
    metadata.py             DJI SRT / Sony XML camera metadata
    ba.py                   GPU bundle adjustment (PyTorch)
    install_deps.py check_env.py
tests/                      synthetic ground-truth tests (see below)
build_zip.py                builds dist/turbotrack-<version>.zip
```

### Tests

The solver is tested against rendered synthetic footage with exact ground truth (textured room, lens distortion, handheld path, an independently moving object as a distractor):

```bash
pip install bpy opencv-python-headless torch
python tests/make_synthetic.py --out syn_free --frames 240
python tests/run_e2e.py syn_free                  # accuracy vs ground truth
python tests/make_synthetic.py --out syn_tripod --frames 120 --tripod --fov 45 --k1 -0.03
python tests/run_e2e.py syn_tripod
python tests/test_blender.py syn_free/video.mp4 syn_free/solve/result.npz   # Blender scene build
python tests/test_blender_solve.py syn_free/video.mp4                       # full in-Blender flow
python tests/sim_long.py 2880                     # 2-minute 4K scalability test
python tests/sim_long.py 600 1.8                  # zoom shot (1.8x zoom) auto-detection + per-frame focal
python tests/make_synthetic.py --out syn_drone --frames 180 --drone --width 960 --height 540 --fov 70 --k1 -0.05
python tests/run_e2e.py syn_drone                 # drone: sky + physically rendered motion blur
python tests/test_zoom_ba.py                      # per-frame focal bundle adjustment
python tests/test_metadata.py                     # DJI SRT / Sony XML parsing
python tests/test_blender_zoom_gps.py syn_free/video.mp4 syn_free/solve/result.npz syn_free/gt.npz
```

## License

GPL-3.0-or-later (required for Blender add-ons). See `LICENSE`.
