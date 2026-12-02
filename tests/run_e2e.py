"""End-to-end test: run the worker on a synthetic video and compare to GT."""

import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "..", "turbotrack", "engine", "worker.py")


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (s0 ** 2).sum() / len(src)
    c = np.trace(np.diag(D) @ S) / var
    t = mu_d - c * R @ mu_s
    return c, R, t


def main(folder, extra=None):
    job = {
        "footage": os.path.join(folder, "video.mp4"),
        "out_dir": os.path.join(folder, "solve"),
        "params": {"proxy_size": 1280, "max_features": 1500},
    }
    if extra:
        job["params"].update(extra)
    os.makedirs(job["out_dir"], exist_ok=True)
    jp = os.path.join(folder, "job.json")
    json.dump(job, open(jp, "w"))
    t0 = time.time()
    r = subprocess.run([sys.executable, WORKER, jp])
    print("worker exit", r.returncode, "time %.1fs" % (time.time() - t0))
    prog = json.load(open(os.path.join(job["out_dir"], "progress.json")))
    if prog.get("error"):
        print("ERROR", prog["error"])
        return 1
    res = np.load(os.path.join(job["out_dir"], "result.npz"))
    gt = np.load(os.path.join(folder, "gt.npz"))
    solved = res["solved"]
    fids = res["frame_ids"]
    Rg, tg = gt["R"][fids], gt["t"][fids]
    Re, te = res["R"], res["t"]
    Cg = -np.einsum("nji,nj->ni", Rg, tg)
    Ce = -np.einsum("nji,nj->ni", Re, te)
    m = solved
    tripod = bool(res["tripod"])
    if tripod:
        c, Ra, ta = 1.0, None, None
        # rotation alignment only
        M = sum(Rg[i].T @ Re[i] for i in np.nonzero(m)[0])
        U, _, Vt = np.linalg.svd(M)
        Ra = U @ Vt
        pos_err = 0.0
    else:
        # rotation alignment from camera orientations, then scale/offset from centres
        M = sum(Rg[i].T @ Re[i] for i in np.nonzero(m)[0])
        U, _, Vt = np.linalg.svd(M)
        Ra = U @ Vt
        Cr = (Ra @ Ce[m].T).T
        A = Cr - Cr.mean(0)
        B = Cg[m] - Cg[m].mean(0)
        c = (A * B).sum() / (A * A).sum()
        Ca = c * A + Cg[m].mean(0)
        path = np.linalg.norm(np.diff(Cg[m], axis=0), axis=1).sum()
        pos_err = np.sqrt(((Ca - Cg[m]) ** 2).sum(1).mean()) / max(path, 1e-9) * 100
    rot_err = []
    for i in np.nonzero(m)[0]:
        # camera-to-world rotations compared after alignment
        Rcw_e = Ra @ Re[i].T
        Rcw_g = Rg[i].T
        d = Rcw_e.T @ Rcw_g
        rot_err.append(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))
    rot_err = np.array(rot_err)
    print("solved %d/%d frames | reproj rms %.3f px | focal %.1f (gt %.1f, %.2f%%) | k1 %.4f (gt %.4f)"
          % (m.sum(), len(m), res["rms"], res["focal_px"], gt["focal_px"],
             100 * abs(res["focal_px"] - gt["focal_px"]) / gt["focal_px"], res["k1"], gt["k1"]))
    print("camera position error: %.3f%% of path length | rotation error mean %.4f deg, max %.4f deg | tripod=%s | points %d"
          % (pos_err, rot_err.mean(), rot_err.max(), tripod, len(res["points"])))
    return 0


if __name__ == "__main__":
    extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else None
    sys.exit(main(sys.argv[1], extra))
