"""Stand-alone solve process.  Blender launches this with its own Python
interpreter:  python worker.py job.json

The job file describes the footage and settings; progress is written to
progress.json (atomically) and the result to result.npz.  Running in a
separate process keeps Blender fully responsive and lets the solve use all
CPU cores and the GPU without fighting Blender for the GIL."""

import json
import os
import sys

# yield CPU instead of spin-waiting when other programs (Blender, renders) are busy
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
import time
import traceback


def _setup_paths(job):
    deps = job.get("deps_dir")
    if deps and os.path.isdir(deps):
        sys.path.insert(0, deps)
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)


class Reporter:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.path = os.path.join(out_dir, "progress.json")
        self.log_path = os.path.join(out_dir, "solve_log.txt")
        self.cancel_path = os.path.join(out_dir, "cancel")
        self.state = {"stage": "Starting", "progress": 0.0, "message": "", "done": False,
                      "error": None, "started": time.time(), "log": []}
        self._last = 0.0
        self._logf = open(self.log_path, "w", encoding="utf-8")

    def write(self, force=False):
        now = time.time()
        if not force and now - self._last < 0.2:
            return
        self._last = now
        self.state["elapsed"] = now - self.state["started"]
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f)
        for _ in range(20):
            try:
                os.replace(tmp, self.path)
                break
            except OSError:  # Windows: reader may hold the file for a moment
                time.sleep(0.02)

    def progress(self, frac, msg):
        self.state["progress"] = float(frac)
        self.state["message"] = msg
        self.write()

    def log(self, msg):
        line = "[%7.1fs] %s" % (time.time() - self.state["started"], msg)
        print(line, flush=True)
        self._logf.write(line + "\n")
        self._logf.flush()
        self.state["log"] = (self.state["log"] + [msg])[-12:]
        self.write()

    def should_stop(self):
        return os.path.exists(self.cancel_path)


def run(job_path):
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)
    _setup_paths(job)
    out_dir = job["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    rep = Reporter(out_dir)
    try:
        import numpy as np
        import cv2
        import torch

        from engine import ba, metadata, sfm, tracker, video

        threads = os.cpu_count() or 4
        cv2.setNumThreads(threads)
        try:
            torch.set_num_threads(threads)
        except Exception:
            pass
        p = job.get("params", {})
        device, dtype, dev_name = ba.pick_device(p.get("use_gpu", True))
        rep.log("Compute device: %s  |  OpenCV %s  |  PyTorch %s  |  %d CPU threads"
                % (dev_name, cv2.__version__, torch.__version__, threads))
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False

        # ---------------------------------------------------------- tracking
        src = video.FrameSource(job["footage"], first=job.get("first_frame", 0),
                                last=job.get("last_frame"), expected_size=job.get("expected_size"),
                                hw_accel=p.get("hw_decode", True), log=rep.log)
        W, H = src.width, src.height
        proxy_long = int(p.get("proxy_size", 1920))
        scale = min(1.0, proxy_long / float(max(W, H)))
        pw, ph = max(64, int(round(W * scale))), max(64, int(round(H * scale)))
        n_hint = max(1, src.end - src.first) if src.end < 10 ** 8 else max(1, src.count - src.first)
        rep.log("Footage: %dx%d, ~%d frames, tracking proxy %dx%d" % (W, H, n_hint, pw, ph))
        meta = {}
        if p.get("use_metadata", True):
            try:
                meta = metadata.read(job["footage"], W, H, src.fps, log=rep.log)
            except Exception as e:  # metadata is optional
                rep.log("Metadata read failed (ignored): %s" % e)
        if meta:
            rep.log("Metadata: " + ", ".join("%s=%s" % (k, (round(v, 2) if isinstance(v, float) else v))
                                             for k, v in meta.items() if k != "gps_enu")
                    + (", GPS track" if "gps_enu" in meta else ""))
        rep.state["stage"] = "Tracking"

        def tprog(i, n, msg):
            rep.progress(0.45 * min(1.0, i / float(max(n, 1))), msg)

        reader = video.ProxyReader(src, pw, ph)
        try:
            tr_params = {
                "max_features": int(p.get("max_features", 2000)),
                "window": int(p.get("window", 21)),
                "min_distance": float(p.get("min_distance", max(6.0, pw / 160.0))),
                "fb_threshold": float(p.get("fb_threshold", 0.7)),
                "relink": bool(p.get("relink", False)),
                "predict": bool(p.get("predict", True)),
            }
            tracks = tracker.track(iter(reader), n_hint, W, H, pw, ph, tr_params,
                                   progress=tprog, should_stop=rep.should_stop, log=rep.log)
        finally:
            reader.stop()
            src.close()
        tracks.fps = src.fps

        # ------------------------------------------------------------- solve
        rep.state["stage"] = "Solving"
        focal_px = None
        if p.get("focal_mode") == "KNOWN" and p.get("focal_mm", 0) > 0 and p.get("sensor_mm", 0) > 0:
            focal_px = p["focal_mm"] / p["sensor_mm"] * W
        sp = {
            "focal_px": focal_px,
            "refine_focal": bool(p.get("refine_focal", focal_px is None)),
            "motion": p.get("motion", "AUTO"),
            "distortion": p.get("distortion", "K1"),
            "kf_max_gap": int(p.get("kf_max_gap", 12)),
            "full_ba": bool(p.get("full_ba", True)),
            "max_obs_per_frame": int(p.get("max_obs_per_frame", 800 if device.type != "cpu" else 300)),
            "outlier_px": float(p.get("outlier_px", 2.5)),
            "lens_mode": p.get("lens_mode", "AUTO"),
            "zoom_smooth": float(p.get("zoom_smooth", 20.0)),
        }
        if focal_px is None and meta.get("focal_px_prior"):
            sp["focal_prior_px"] = float(meta["focal_px_prior"])
        if sp["lens_mode"] == "AUTO" and meta.get("lens") == "prime":
            sp["lens_mode"] = "FIXED"
            rep.log("Prime lens from metadata -> fixed focal length")

        def sprog(frac, msg):
            rep.progress(0.45 + 0.55 * frac, msg)

        solver = sfm.Solver(tracks, sp, progress=sprog, log=rep.log, should_stop=rep.should_stop,
                            device=device, dtype=dtype)
        res = solver.solve()
        res["fps"] = float(src.fps)
        if meta.get("sensor_mm"):
            res["meta_sensor_mm"] = float(meta["sensor_mm"])
        if "gps_enu" in meta:
            g = meta["gps_enu"]
            fi = np.asarray(res["frame_ids"])
            enu = np.full((len(fi), 3), np.nan)
            ok = fi < len(g)
            enu[ok] = g[fi[ok]]
            res["gps_enu"] = enu
        res["camera_name"] = str(meta.get("camera", ""))
        res["first_frame"] = int(job.get("first_frame", 0))
        out_path = os.path.join(out_dir, "result.npz")
        tmp = os.path.join(out_dir, "result_tmp.npz")
        np.savez(tmp, **{k: np.asarray(v) for k, v in res.items()})
        os.replace(tmp, out_path)
        n_solved = int(res["solved"].sum())
        rep.log("DONE in %.1fs: %d/%d frames solved, solve error %.3f px, focal %.1f px"
                % (time.time() - rep.state["started"], n_solved, len(res["solved"]), res["rms"], res["focal_px"]))
        rep.state.update({"done": True, "progress": 1.0, "stage": "Done", "message": "Solve finished",
                          "result": out_path, "rms": res["rms"], "solved": n_solved,
                          "frames": int(len(res["solved"]))})
        rep.write(force=True)
        return 0
    except KeyboardInterrupt:
        rep.state.update({"done": True, "error": "Cancelled", "stage": "Cancelled"})
        rep.write(force=True)
        return 2
    except Exception as e:
        tb = traceback.format_exc()
        rep.log(tb)
        msg = str(e) or e.__class__.__name__
        rep.state.update({"done": True, "error": msg, "stage": "Failed", "traceback": tb})
        rep.write(force=True)
        return 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
