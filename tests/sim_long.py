"""Scalability test: simulate KLT-like tracks for a long 4K handheld shot and solve."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "turbotrack"))
import numpy as np
from engine import tracker, sfm, ba

def look_at(C, target):
    z = target - C; z /= np.linalg.norm(z)
    x = np.cross(z, [0, -1, 0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.stack([x, y, z]); return R, -R @ C

def simulate(n_frames=2880, W=3840, H=2160, n_pts=120000, seed=0, max_active=2000, zoom=1.0):
    rng = np.random.default_rng(seed)
    f = 0.9 * W; k1 = -0.04
    # zoom profile: hold, smooth zoom in the middle, hold
    sm = np.clip((np.arange(n_frames) / max(n_frames - 1, 1) - 0.3) / 0.4, 0, 1)
    f_frames = f * (1 + (zoom - 1) * (3 * sm ** 2 - 2 * sm ** 3))
    # scene: points spread over a large area (walk through a street)
    X = np.c_[rng.uniform(-15, 15, n_pts), rng.uniform(-3, 1.6, n_pts), rng.uniform(-5, 70, n_pts)]
    X[rng.random(n_pts) < 0.4, 1] = 1.6  # ground
    Rs, ts = [], []
    for i in range(n_frames):
        s = i / (n_frames - 1)
        C = np.array([3 * np.sin(2 * s), -0.2 + 0.05 * np.sin(40 * s), 45 * s]) + rng.normal(0, 0.003, 3)
        tgt = C + np.array([2 * np.sin(5 * s), 0.3, 10])
        R, t = look_at(C, tgt); Rs.append(R); ts.append(t)
    Rs, ts = np.array(Rs), np.array(ts)
    active = np.zeros(0, int); tid_of = {}; next_id = 0
    obs_t, obs_f, obs_xy = [], [], []; colors = []
    for i in range(n_frames):
        Pc = X @ Rs[i].T + ts[i]
        u = Pc[:, :2] / Pc[:, 2:3]; r2 = (u ** 2).sum(1, keepdims=True)
        p = f_frames[i] * u * (1 + k1 * r2) + [W / 2, H / 2]
        vis = (Pc[:, 2] > 0.5) & (p[:, 0] > 20) & (p[:, 0] < W - 20) & (p[:, 1] > 20) & (p[:, 1] < H - 20)
        # continue tracks: survive with prob 0.985 while visible
        active = active[vis[active] & (rng.random(len(active)) < 0.985)]
        need = max_active - len(active)
        if need > 0:
            cand = np.setdiff1d(np.nonzero(vis)[0], active)
            new = rng.choice(cand, min(need, len(cand)), replace=False)
            for j in new:
                tid_of[j] = next_id; next_id += 1; colors.append(rng.integers(0, 255, 3))
            active = np.concatenate([active, new])
        ids = np.array([tid_of[j] for j in active])
        order = np.argsort(ids); a = active[order]
        xy = p[a] + rng.normal(0, 0.6, (len(a), 2))
        out = rng.random(len(a)) < 0.03
        xy[out] += rng.uniform(-40, 40, (out.sum(), 2))
        obs_t.append(ids[order].astype(np.int32)); obs_f.append(np.full(len(a), i, np.int32)); obs_xy.append(xy)
        # tracks that die and re-appear get new ids (like KLT)
        dead = set(tid_of) - set(active.tolist())
        for j in list(dead): del tid_of[j]
    tr = tracker.Tracks(np.concatenate(obs_t), np.concatenate(obs_f), np.concatenate(obs_xy),
                        np.array(colors, np.uint8), np.arange(n_frames), W, H, 24.0)
    return tr, Rs, ts, f_frames, k1

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2880
    zoom = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    t0 = time.time()
    tr, Rg, tg, f_frames, k1 = simulate(n, zoom=zoom)
    f = f_frames[0]
    print("simulated %d frames, %d tracks, %d observations in %.0fs" % (n, tr.n_tracks, len(tr.tid), time.time() - t0))
    dev, dt, name = ba.pick_device(True)
    S = sfm.Solver(tr, {"full_ba": True, "max_obs_per_frame": 300, "kf_max_gap": 12}, log=print, device=dev, dtype=dt)
    t0 = time.time()
    res = S.solve()
    el = time.time() - t0
    m = res["solved"]
    Re, te = res["R"], res["t"]
    M = sum(Rg[i].T @ Re[i] for i in np.nonzero(m)[0]); U, _, Vt = np.linalg.svd(M); Ra = U @ Vt
    Cg = -np.einsum("nji,nj->ni", Rg, tg)[m]; Ce = -np.einsum("nji,nj->ni", Re, te)[m]
    A = (Ra @ Ce.T).T; A -= A.mean(0); B = Cg - Cg.mean(0); c = (A * B).sum() / (A * A).sum()
    path = np.linalg.norm(np.diff(Cg, axis=0), axis=1).sum()
    pe = np.sqrt(((c * A - B) ** 2).sum(1).mean()) / path * 100
    re = [np.degrees(np.arccos(np.clip((np.trace((Ra @ Re[i].T).T @ Rg[i].T) - 1) / 2, -1, 1))) for i in np.nonzero(m)[0]]
    print("SOLVE %.0fs on %s | solved %d/%d | rms %.3f px | focal %.1f (gt %.1f, %.2f%%) k1 %.4f (gt %.3f)"
          % (el, name, m.sum(), len(m), res["rms"], res["focal_px"], f, 100 * abs(res["focal_px"] - f) / f, res["k1"], k1))
    if res.get("zoom") or zoom != 1.0:
        fe = res["focal_frames"][m]; fg = f_frames[m]
        print("ZOOM detected=%s | per-frame focal error mean %.3f%% max %.3f%% (gt range %.0f-%.0f px)"
              % (res.get("zoom"), 100 * np.mean(abs(fe - fg) / fg), 100 * np.max(abs(fe - fg) / fg), fg.min(), fg.max()))
    print("position err %.3f%% of path | rotation err mean %.4f max %.4f deg" % (pe, np.mean(re), np.max(re)))
