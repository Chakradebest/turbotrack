"""Camera solver: keyframes -> robust two-view init -> incremental keyframe
reconstruction (PnP + triangulation + GPU bundle adjustment) -> registration
of every frame -> final joint bundle adjustment over all frames on the GPU."""

import copy
import math
import time

import cv2
import numpy as np

from . import ba


class SolveError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# geometry helpers (numpy)
# --------------------------------------------------------------------------

def undistort_norm(xy, intr):
    f, k1, k2, cx, cy = intr
    f = np.asarray(f, np.float64)
    n = np.empty_like(xy, dtype=np.float64)
    n[:, 0] = (xy[:, 0] - cx) / f
    n[:, 1] = (xy[:, 1] - cy) / f
    if k1 == 0 and k2 == 0:
        return n
    u = n.copy()
    for _ in range(8):
        r2 = (u * u).sum(1, keepdims=True)
        u = n / (1.0 + k1 * r2 + k2 * r2 * r2)
    return u


def project(R, t, X, intr):
    f, k1, k2, cx, cy = intr
    Pc = X @ R.T + t
    z = Pc[:, 2]
    zs = np.where(z > 1e-9, z, 1e-9)
    u = Pc[:, :2] / zs[:, None]
    r2 = (u * u).sum(1, keepdims=True)
    d = 1.0 + k1 * r2 + k2 * r2 * r2
    p = f * u * d + np.array([cx, cy])
    return p, z


def centers(R, t):
    return -np.einsum("...ji,...j->...i", R, t)


def triangulate_pairs(R1, t1, R2, t2, n1, n2):
    """Vectorised two-view DLT. R*/t* may be per-point (N,3,3)/(N,3)."""
    N = len(n1)
    P1 = np.concatenate([np.broadcast_to(R1, (N, 3, 3)), np.broadcast_to(t1, (N, 3))[..., None]], -1)
    P2 = np.concatenate([np.broadcast_to(R2, (N, 3, 3)), np.broadcast_to(t2, (N, 3))[..., None]], -1)
    A = np.stack([
        n1[:, 0:1] * P1[:, 2] - P1[:, 0],
        n1[:, 1:2] * P1[:, 2] - P1[:, 1],
        n2[:, 0:1] * P2[:, 2] - P2[:, 0],
        n2[:, 1:2] * P2[:, 2] - P2[:, 1],
    ], 1)
    _, _, Vt = np.linalg.svd(A)
    Xh = Vt[:, -1]
    w = Xh[:, 3]
    ok = np.abs(w) > 1e-12
    X = Xh[:, :3] / np.where(ok, w, 1.0)[:, None]
    return X, ok


def ray_angles(C1, C2, X):
    a = X - C1
    b = X - C2
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def orthonormalize(R):
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn


def slerp_pose(Ra, ta, Rb, tb, s):
    """Interpolate camera pose (rotation slerp, camera-centre lerp)."""
    Rrel = Rb @ Ra.T
    rv, _ = cv2.Rodrigues(Rrel)
    Rs, _ = cv2.Rodrigues(rv * s)
    R = Rs @ Ra
    C = (1 - s) * centers(Ra, ta) + s * centers(Rb, tb)
    return R, -R @ C


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------

class Solver:
    def __init__(self, tracks, params, progress=None, log=print, should_stop=None, device=None, dtype=None):
        self.tr = tracks
        self.p = params
        self.progress_cb = progress
        self.log = log
        self.should_stop = should_stop or (lambda: False)
        self.device, self.dtype = device, dtype
        W, H = tracks.width, tracks.height
        self.W, self.H = W, H
        self.s = max(W, H) / 1920.0  # pixel threshold scale (thresholds tuned at 1080p)
        self.thr = float(params.get("outlier_px", 2.5)) * self.s
        self.huber = float(params.get("huber_px", 1.0)) * self.s
        self.cx, self.cy = W / 2.0, H / 2.0
        dist = params.get("distortion", "K1")
        self.zoom = params.get("lens_mode", "AUTO") == "ZOOM"
        self.dist_free = (dist in ("K1", "K1K2"), dist == "K1K2")
        self.stage_base = 0.0
        self.stage_span = 1.0

    # ---------------------------------------------------------------- utils
    def progress(self, frac, msg):
        if self.progress_cb:
            self.progress_cb(self.stage_base + self.stage_span * max(0.0, min(1.0, frac)), msg)

    def stage(self, base, span):
        self.stage_base, self.stage_span = base, span

    def check_stop(self):
        if self.should_stop():
            raise KeyboardInterrupt("cancelled")

    def run_ba(self, R, t, X, ci, pi, xy, intr, **kw):
        return ba.bundle_adjust(R, t, X, ci, pi, xy, intr, device=self.device, dtype=self.dtype,
                                should_stop=self.should_stop, huber=self.huber, **kw)

    # ------------------------------------------------------------ keyframes
    def select_keyframes(self):
        tr = self.tr
        max_gap = int(self.p.get("kf_max_gap", 12))
        min_ratio = float(self.p.get("kf_min_ratio", 0.72))
        disp_thr = float(self.p.get("kf_disp", 0.035)) * max(self.W, self.H)
        kfs = [0]
        last = 0
        ids_l, xy_l = tr.frame(0)
        for f in range(1, tr.n_frames):
            ids_f, xy_f = tr.frame(f)
            common, ia, ib = np.intersect1d(ids_l, ids_f, assume_unique=True, return_indices=True)
            ratio = len(common) / max(len(ids_l), 1)
            disp = np.median(np.linalg.norm(xy_f[ib] - xy_l[ia], axis=1)) if len(common) else 1e9
            if f - last >= max_gap or ratio < min_ratio or disp > disp_thr or len(common) < 40:
                kfs.append(f)
                last = f
                ids_l, xy_l = ids_f, xy_f
        if kfs[-1] != tr.n_frames - 1:
            kfs.append(tr.n_frames - 1)
        self.kf_frames = np.array(kfs)
        nK = len(kfs)
        self.kf_ids = []
        self.kf_xy = []
        for f in kfs:
            ids, xy = tr.frame(f)
            self.kf_ids.append(ids.astype(np.int64))
            self.kf_xy.append(xy)
        self.kf_ok = [np.ones(len(i), bool) for i in self.kf_ids]
        self.log("Selected %d keyframes out of %d frames" % (nK, tr.n_frames))

    def common(self, a, b):
        c, ia, ib = np.intersect1d(self.kf_ids[a], self.kf_ids[b], assume_unique=True, return_indices=True)
        return c, ia, ib

    # ----------------------------------------------------- pair analysis
    def analyse_pair(self, a, b, intr):
        c, ia, ib = self.common(a, b)
        if len(c) < 40:
            return None
        n1 = undistort_norm(self.kf_xy[a][ia], intr)
        n2 = undistort_norm(self.kf_xy[b][ib], intr)
        thr = self.thr / intr[0]
        flow = np.median(np.linalg.norm(n1 - n2, axis=1))
        E, m = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=thr)
        if E is None or E.shape != (3, 3):
            return None
        Hm, hm = cv2.findHomography(n1, n2, cv2.RANSAC, thr)
        n_inl, R, tv, mp = cv2.recoverPose(E, n1, n2, np.eye(3), mask=m.copy())
        inl = mp.ravel() > 0
        h_inl = int(hm.sum()) if hm is not None else 0
        if inl.sum() < 30:
            return {"a": a, "b": b, "n": int(inl.sum()), "angle": 0.0, "hratio": 1.0, "flow": flow,
                    "R": R, "t": tv.ravel(), "ia": ia, "ib": ib, "inl": inl, "score": 0}
        X, ok = triangulate_pairs(np.eye(3), np.zeros(3), R, tv.ravel(), n1[inl], n2[inl])
        ang = ray_angles(np.zeros(3), centers(R, tv.ravel()), X)
        med_ang = float(np.median(ang[ok])) if ok.any() else 0.0
        hratio = h_inl / max(int(m.sum()), 1)
        score = inl.sum() * min(med_ang, 6.0) * (1.0 if hratio < 0.9 else 0.3)
        return {"a": a, "b": b, "n": int(inl.sum()), "angle": med_ang, "hratio": hratio, "flow": flow,
                "R": R, "t": tv.ravel(), "ia": ia, "ib": ib, "inl": inl, "score": float(score),
                "rot": rot_angle_deg(R)}

    def find_init_pairs(self, intr, max_pairs=4):
        nK = len(self.kf_frames)
        step = max(1, nK // 50)
        res = []
        for a in range(0, nK - 1, step):
            self.check_stop()
            for b in range(a + 1, min(a + 9, nK)):
                r = self.analyse_pair(a, b, intr)
                if r is None:
                    break
                res.append(r)
        res.sort(key=lambda r: -r["score"])
        return res

    # --------------------------------------------- incremental reconstruction
    def new_state(self, intr):
        nK = len(self.kf_frames)
        nT = self.tr.n_tracks
        return {
            "intr": np.array(intr, np.float64),
            "R": np.tile(np.eye(3), (nK, 1, 1)),
            "t": np.zeros((nK, 3)),
            "reg": np.zeros(nK, bool),
            "X": np.zeros((nT, 3)),
            "Xok": np.zeros(nT, bool),
            "bad": np.zeros(nT, bool),
            "order": [],
            "kf_ok": [m.copy() for m in self.kf_ok],
            "fcam": np.full(nK, float(intr[0])),
            "zoom": bool(self.zoom),
        }

    def ki(self, st, k):
        """Intrinsics of keyframe k (per-keyframe focal in zoom mode)."""
        if st.get("zoom"):
            i = np.array(st["intr"], np.float64)
            i[0] = st["fcam"][k]
            return i
        return st["intr"]

    def kf_obs(self, st, k, ids_mask=None):
        ids = self.kf_ids[k]
        sel = st["Xok"][ids] & st["kf_ok"][k]
        if ids_mask is not None:
            sel &= ids_mask[ids]
        return ids[sel], self.kf_xy[k][sel], sel

    def init_from_pair(self, st, pr):
        a, b = pr["a"], pr["b"]
        intr = st["intr"]
        st["fcam"][:] = intr[0]
        st["R"][a], st["t"][a] = np.eye(3), np.zeros(3)
        R, tv = pr["R"], pr["t"]
        st["R"][b], st["t"][b] = R, tv
        st["reg"][a] = st["reg"][b] = True
        st["order"] += [a, b]
        tids = self.kf_ids[a][pr["ia"]][pr["inl"]]
        n1 = undistort_norm(self.kf_xy[a][pr["ia"]][pr["inl"]], intr)
        n2 = undistort_norm(self.kf_xy[b][pr["ib"]][pr["inl"]], intr)
        X, ok = triangulate_pairs(np.eye(3), np.zeros(3), R, tv, n1, n2)
        _, z1 = project(np.eye(3), np.zeros(3), X, intr)
        _, z2 = project(R, tv, X, intr)
        ang = ray_angles(np.zeros(3), centers(R, tv), X)
        ok &= (z1 > 0) & (z2 > 0) & (ang > 0.5)
        st["X"][tids[ok]] = X[ok]
        st["Xok"][tids[ok]] = True
        if ok.sum() < 20:
            return False
        self.global_ba(st, intr_free=(False, False, False), iters=15)
        return int(st["Xok"].sum()) >= 20

    def _pnp(self, Xw, xy, intr, relaxed):
        n = undistort_norm(xy, intr)
        thr = self.thr * (2.0 if relaxed else 1.0) / intr[0]
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(Xw, n, np.eye(3), None, iterationsCount=300,
                                                 reprojectionError=thr, confidence=0.9999,
                                                 flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return None
        if not ok or inl is None or len(inl) < 8:
            return None
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(Xw[inl], n[inl], np.eye(3), None, rv, tv)
        R, _ = cv2.Rodrigues(rv)
        tv = tv.ravel()
        p, z = project(R, tv, Xw, intr)
        err = np.linalg.norm(p - xy, axis=1)
        good = (err < self.thr * (2.0 if relaxed else 1.0)) & (z > 0)
        e2 = np.minimum(err, self.thr * 2) ** 2
        return R, tv, good, float(e2.mean())

    def register_kf(self, st, k, relaxed=False):
        ids, xy, _ = self.kf_obs(st, k)
        if len(ids) < 8:
            return False
        Xw = st["X"][ids]
        regs0 = np.nonzero(st["reg"])[0]
        if st.get("zoom") and len(regs0):
            # zoom: focal of the nearest solved keyframe, then scan around it
            f0 = st["fcam"][regs0[np.argmin(np.abs(regs0 - k))]]
            best = None
            for m in (0.8, 0.88, 0.95, 1.0, 1.05, 1.13, 1.25):
                intr = self.ki(st, k).copy()
                intr[0] = f0 * m
                r = self._pnp(Xw, xy, intr, relaxed)
                if r is not None and (best is None or (r[2].sum(), -r[3]) > (best[0][2].sum(), -best[0][3])):
                    best = (r, intr[0])
            if best is None:
                return False
            (R, tv, good, _), fk = best
            st["fcam"][k] = fk
        else:
            r = self._pnp(Xw, xy, st["intr"], relaxed)
            if r is None:
                return False
            R, tv, good, _ = r
        need = 10 if relaxed else 15
        if good.sum() < need or good.mean() < (0.15 if relaxed else 0.25):
            return False
        # sanity: camera centre must be near its registered neighbours
        regs = np.nonzero(st["reg"])[0]
        if len(regs) >= 2:
            C = centers(st["R"][regs], st["t"][regs])
            span = np.linalg.norm(C.max(0) - C.min(0)) + 1e-9
            near = regs[np.argmin(np.abs(regs - k))]
            dist = np.linalg.norm(centers(R, tv) - centers(st["R"][near], st["t"][near]))
            gap = abs(int(near) - int(k))
            if dist > span * (0.5 + gap) and len(regs) > 4:
                return False
        st["R"][k], st["t"][k] = R, tv
        st["reg"][k] = True
        st["order"].append(k)
        # mark outlier observations of this keyframe
        full_ok = st["kf_ok"][k]
        sel_idx = np.nonzero(st["Xok"][self.kf_ids[k]] & full_ok)[0]
        full_ok[sel_idx[~good]] = False
        return True

    def triangulate_kf(self, st, k, min_angle=1.5):
        """Triangulate tracks seen in keyframe k using the most distant
        registered keyframe that also sees them."""
        ids = self.kf_ids[k]
        cand = ~st["Xok"][ids] & ~st["bad"][ids] & st["kf_ok"][k]
        if not cand.any():
            return 0
        tids = ids[cand]
        xy_k = self.kf_xy[k][cand]
        regs = np.nonzero(st["reg"])[0]
        regs = regs[regs != k]
        if len(regs) == 0:
            return 0
        kf_fr = self.kf_frames[regs]
        ts = self.tr.t_start[tids]
        te = self.tr.t_end[tids]
        # farthest registered keyframe inside the track's lifetime
        lo_idx = np.searchsorted(kf_fr, ts, side="left")
        hi_idx = np.searchsorted(kf_fr, te, side="right") - 1
        fk = self.kf_frames[k]
        other = np.full(len(tids), -1)
        has_lo = (lo_idx < len(regs))
        has_hi = (hi_idx >= 0)
        lo_k = np.where(has_lo, regs[np.minimum(lo_idx, len(regs) - 1)], -1)
        hi_k = np.where(has_hi, regs[np.maximum(hi_idx, 0)], -1)
        d_lo = np.where(lo_k >= 0, np.abs(self.kf_frames[np.maximum(lo_k, 0)] - fk), -1)
        d_hi = np.where(hi_k >= 0, np.abs(self.kf_frames[np.maximum(hi_k, 0)] - fk), -1)
        other = np.where(d_hi >= d_lo, hi_k, lo_k)
        valid_other = (other >= 0) & (other != k)
        added = 0
        for j in np.unique(other[valid_other]):
            sel = np.nonzero(other == j)[0]
            pos = np.searchsorted(self.kf_ids[j], tids[sel])
            pos = np.minimum(pos, len(self.kf_ids[j]) - 1)
            present = self.kf_ids[j][pos] == tids[sel]
            present &= st["kf_ok"][j][pos]
            sel, pos = sel[present], pos[present]
            if len(sel) == 0:
                continue
            ik, ij = self.ki(st, k), self.ki(st, j)
            n1 = undistort_norm(xy_k[sel], ik)
            n2 = undistort_norm(self.kf_xy[j][pos], ij)
            X, ok = triangulate_pairs(st["R"][k], st["t"][k], st["R"][j], st["t"][j], n1, n2)
            p1, z1 = project(st["R"][k], st["t"][k], X, ik)
            p2, z2 = project(st["R"][j], st["t"][j], X, ij)
            e1 = np.linalg.norm(p1 - xy_k[sel], axis=1)
            e2 = np.linalg.norm(p2 - self.kf_xy[j][pos], axis=1)
            ang = ray_angles(centers(st["R"][k], st["t"][k]), centers(st["R"][j], st["t"][j]), X)
            ok &= (z1 > 0) & (z2 > 0) & (e1 < self.thr) & (e2 < self.thr) & (ang >= min_angle)
            st["X"][tids[sel[ok]]] = X[ok]
            st["Xok"][tids[sel[ok]]] = True
            added += int(ok.sum())
        return added

    def gather(self, st, kf_list, pt_mask=None):
        ci, ti, xy = [], [], []
        for j, k in enumerate(kf_list):
            ids, x, _ = self.kf_obs(st, k, pt_mask)
            ci.append(np.full(len(ids), j))
            ti.append(ids)
            xy.append(x)
        ci = np.concatenate(ci) if ci else np.zeros(0, int)
        ti = np.concatenate(ti) if ti else np.zeros(0, int)
        xy = np.concatenate(xy) if xy else np.zeros((0, 2))
        uniq, inv, cnt = np.unique(ti, return_inverse=True, return_counts=True)
        keep = cnt[inv] >= 2
        ci, ti, xy = ci[keep], ti[keep], xy[keep]
        uniq, inv = np.unique(ti, return_inverse=True)
        return ci, inv, xy, uniq

    def global_ba(self, st, intr_free=(False, False, False), iters=20, fixed_first=True):
        regs = np.nonzero(st["reg"])[0]
        if len(regs) < 2:
            return None
        ci, pi, xy, uniq = self.gather(st, regs)
        if len(uniq) < 10:
            return None
        cam_fixed = np.zeros(len(regs), bool)
        ref = st["order"][0] if st["order"] else regs[0]
        cam_fixed[np.searchsorted(regs, ref)] = True
        zk = self._zoom_kw(st, regs)
        out = self.run_ba(st["R"][regs], st["t"][regs], st["X"][uniq], ci, pi, xy, st["intr"],
                          cam_fixed=cam_fixed, intr_free=intr_free, max_iters=iters,
                          fix_translation=st.get("tripod", False), **zk)
        if zk:
            st["fcam"][regs] = out["focal_cam"]
        st["R"][regs] = out["R"]
        st["t"][regs] = out["t"]
        st["X"][uniq] = out["X"]
        st["intr"] = out["intr"]
        self.filter_obs(st, regs, ci, pi, uniq, out["err"])
        return out

    def local_ba(self, st, window, iters=6):
        regs = np.nonzero(st["reg"])[0]
        window = [k for k in window if st["reg"][k]]
        if len(window) < 1 or len(regs) < 3:
            return
        pmask = np.zeros(self.tr.n_tracks, bool)
        for k in window:
            ids, _, _ = self.kf_obs(st, k)
            pmask[ids] = True
        if not pmask.any():
            return
        tsel = np.nonzero(pmask)[0]
        f0, f1 = self.tr.t_start[tsel].min(), self.tr.t_end[tsel].max()
        kfs = [k for k in regs if f0 <= self.kf_frames[k] <= f1]
        ci, pi, xy, uniq = self.gather(st, kfs, pmask)
        if len(uniq) < 10:
            return
        wset = set(window)
        cam_fixed = np.array([k not in wset for k in kfs])
        if not cam_fixed.any():
            cam_fixed[0] = True
        if st["order"][0] in wset:
            cam_fixed[kfs.index(st["order"][0])] = True
        kfs = np.array(kfs)
        zk = self._zoom_kw(st, kfs)
        out = self.run_ba(st["R"][kfs], st["t"][kfs], st["X"][uniq], ci, pi, xy, st["intr"],
                          cam_fixed=cam_fixed, max_iters=iters, fix_scale=False,
                          fix_translation=st.get("tripod", False), **zk)
        if zk:
            st["fcam"][kfs] = out["focal_cam"]
        st["R"][kfs] = out["R"]
        st["t"][kfs] = out["t"]
        st["X"][uniq] = out["X"]
        self.filter_obs(st, kfs, ci, pi, uniq, out["err"])

    def _zoom_kw(self, st, kfs):
        if not st.get("zoom"):
            return {}
        kfs = np.asarray(kfs)
        return {"cam_focal": st["fcam"][kfs], "cam_time": self.kf_frames[kfs].astype(float),
                "focal_smooth": float(self.p.get("zoom_smooth", 20.0))}

    def filter_obs(self, st, kfs, ci, pi, uniq, err):
        bad_obs = err > self.thr
        if bad_obs.any():
            kfs = np.asarray(kfs)
            for j in np.unique(ci[bad_obs]):
                k = kfs[j]
                tids = uniq[pi[bad_obs & (ci == j)]]
                pos = np.searchsorted(self.kf_ids[k], tids)
                st["kf_ok"][k][pos] = False
        # points that lost support
        good_cnt = np.bincount(pi[~bad_obs], minlength=len(uniq))
        drop = uniq[good_cnt < 2]
        st["Xok"][drop] = False
        st["bad"][drop] = True

    def reconstruct(self, st, pr, kf_limit=None, report=True):
        """Incrementally register keyframes starting from an initial pair."""
        if not self.init_from_pair(st, pr):
            return False
        nK = len(self.kf_frames)
        lo_lim, hi_lim = 0, nK - 1
        if kf_limit is not None:
            lo_lim = max(0, pr["a"] - kf_limit)
            hi_lim = min(nK - 1, pr["b"] + kf_limit)
        for k in range(pr["a"], pr["b"] + 1):
            self.triangulate_kf(st, k)
        blocked = {"lo": False, "hi": False}
        skip = set()
        last_global = 2
        intr_free_g = (self.p.get("refine_focal", True), self.dist_free[0], self.dist_free[1])
        total = hi_lim - lo_lim + 1
        while True:
            self.check_stop()
            regs = np.nonzero(st["reg"])[0]
            lo, hi = regs.min(), regs.max()
            cands = [k for k in range(lo, hi + 1) if not st["reg"][k] and k not in skip]
            if not blocked["lo"] and lo - 1 >= lo_lim:
                cands.append(lo - 1)
            if not blocked["hi"] and hi + 1 <= hi_lim:
                cands.append(hi + 1)
            if not cands:
                break
            # pick the candidate with most 2D-3D matches
            cnt = [int((st["Xok"][self.kf_ids[k]] & st["kf_ok"][k]).sum()) for k in cands]
            k = cands[int(np.argmax(cnt))]
            ok = self.register_kf(st, k)
            if not ok:
                # try again after triangulating with a lower angle threshold
                for kk in regs[np.argsort(np.abs(regs - k))[:3]]:
                    self.triangulate_kf(st, kk, min_angle=0.5)
                ok = self.register_kf(st, k, relaxed=True)
            if not ok:
                side = "lo" if k < lo else ("hi" if k > hi else None)
                if side:
                    blocked[side] = True
                    self.log("Could not register keyframe at frame %d, stopping on that side"
                             % int(self.tr.frame_ids[self.kf_frames[k]]))
                else:
                    skip.add(k)  # isolated interior failure -> frames get solved later
                continue
            self.triangulate_kf(st, k)
            n_reg = int(st["reg"].sum())
            window = st["order"][-6:]
            if n_reg >= last_global * 1.3 and n_reg >= 6:
                self.global_ba(st, intr_free=intr_free_g if n_reg >= 6 else (False, False, False), iters=12)
                last_global = n_reg
            else:
                self.local_ba(st, window)
            if report:
                self.progress(n_reg / total, "Solving keyframes %d/%d  (%d points)"
                              % (n_reg, total, int(st["Xok"].sum())))
        return True

    # ---------------------------------------------------------- tripod mode
    def reconstruct_tripod(self, st):
        st["tripod"] = True
        intr = st["intr"]
        nK = len(self.kf_frames)
        st["R"][0] = np.eye(3)
        st["reg"][0] = True
        st["order"] = [0]
        for k in range(1, nK):
            c, ia, ib = self.common(k - 1, k)
            if len(c) < 12 or not st["reg"][k - 1]:
                break
            b1 = undistort_norm(self.kf_xy[k - 1][ia], self.ki(st, k - 1))
            b2 = undistort_norm(self.kf_xy[k][ib], self.ki(st, k))
            Hm, hm = cv2.findHomography(b1, b2, cv2.RANSAC, self.thr / intr[0])
            if Hm is None:
                break
            inl = hm.ravel() > 0
            v1 = np.c_[b1[inl], np.ones(inl.sum())]
            v2 = np.c_[b2[inl], np.ones(inl.sum())]
            v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
            v2 /= np.linalg.norm(v2, axis=1, keepdims=True)
            Rrel = orthonormalize(v2.T @ v1)  # Kabsch: v2 = Rrel v1
            st["R"][k] = Rrel @ st["R"][k - 1]
            st["reg"][k] = True
            st["order"].append(k)
        depth = 50.0
        for k in np.nonzero(st["reg"])[0]:
            ids = self.kf_ids[k]
            new = ~st["Xok"][ids]
            if new.any():
                n = undistort_norm(self.kf_xy[k][new], self.ki(st, k))
                v = np.c_[n, np.ones(len(n))]
                v /= np.linalg.norm(v, axis=1, keepdims=True)
                st["X"][ids[new]] = (v @ st["R"][k]) * depth
                st["Xok"][ids[new]] = True
        st["t"][:] = 0
        for _ in range(2):
            self.global_ba(st, intr_free=(False, False, False), iters=15)
        return True

    def kf_stats(self, st):
        """Median error and inlier count over all keyframe observations
        of tracks seen in >= 2 registered keyframes (model independent set)."""
        regs = np.nonzero(st["reg"])[0]
        errs = []
        for k in regs:
            ids = self.kf_ids[k]
            ok = st["Xok"][ids]
            if not ok.any():
                continue
            p, z = project(st["R"][k], st["t"][k], st["X"][ids[ok]], self.ki(st, k))
            e = np.linalg.norm(p - self.kf_xy[k][ok], axis=1)
            e[z <= 0] = 1e9
            errs.append(e)
        if not errs:
            return 1e9, 0
        e = np.concatenate(errs)
        inl = e < self.thr
        return float(np.sqrt((e[inl] ** 2).mean())) if inl.any() else 1e9, int(inl.sum())

    def select_motion_model(self, st_free):
        """Compare the free-moving solution with a rotation-only (tripod)
        solution on the keyframes and keep the simpler model if it explains
        the footage as well (prevents fake parallax on nodal pans)."""
        rms_f, n_f = self.kf_stats(st_free)
        intr = list(st_free["intr"])
        if self.p.get("focal_px"):
            intr[0] = float(self.p["focal_px"])
        st_t = self.new_state(intr)
        try:
            self.reconstruct_tripod(st_t)
            free_f = not self.p.get("focal_px") or self.p.get("refine_focal", False)
            for _ in range(2):
                self.global_ba(st_t, intr_free=(free_f, self.dist_free[0], False), iters=25)
        except Exception as e:  # pragma: no cover
            self.log("Tripod model check failed: %s" % e)
            return st_free, False
        rms_t, n_t = self.kf_stats(st_t)
        cov_f = st_free["reg"].sum()
        cov_t = st_t["reg"].sum()
        self.log("Model check: free-move rms %.3fpx (%d obs, %d kf) vs tripod rms %.3fpx (%d obs, %d kf)"
                 % (rms_f, n_f, cov_f, rms_t, n_t, cov_t))
        if cov_t >= cov_f and n_t >= 0.85 * n_f and rms_t <= rms_f * 1.25 + 0.05 * self.s:
            self.log("Camera only rotates -> using tripod / nodal solve")
            return st_t, True
        return st_free, False

    def select_lens_model(self, st_fixed, pairs, tripod):
        """Fixed focal vs. zoom (focal changes during the shot).  Keeps zoom
        only if it explains the footage clearly better or solves more of it."""
        nK = len(self.kf_frames)
        rms_f, n_f = self.kf_stats(st_fixed)
        reg_f = int(st_fixed["reg"].sum())
        cands = []
        st_z = copy.deepcopy(st_fixed)
        st_z["zoom"] = True
        st_z["fcam"][:] = st_fixed["intr"][0]
        try:
            for _ in range(2):
                self.global_ba(st_z, intr_free=(False, self.dist_free[0], False), iters=25)
            cands.append(st_z)
        except Exception as e:  # pragma: no cover
            self.log("Zoom check failed: %s" % e)
        hint = False
        if cands:
            rz, _ = self.kf_stats(st_z)
            fr = st_z["fcam"][st_z["reg"]]
            hint = fr.max() / max(fr.min(), 1e-9) > 1.03 and rz < 0.95 * rms_f
        if pairs and (hint or reg_f < 0.9 * nK):
            # fresh solves with a zoom lens model from the start; several
            # starting focals (zoom and dolly look alike), lowest error wins
            self.zoom = True
            base = float(getattr(self, "focal_est", st_fixed["intr"][0]))
            best_fresh = None
            for m in (0.75, 1.0, 1.3):
                self.check_stop()
                try:
                    intr0 = np.array(st_fixed["intr"], np.float64)
                    intr0[0] = base * m
                    intr0[1:3] = 0.0
                    pr = self.analyse_pair(pairs[0]["a"], pairs[0]["b"], intr0) or pairs[0]
                    st2 = self.new_state(intr0)
                    if self.reconstruct(st2, pr, report=False):
                        for _ in range(2):
                            self.global_ba(st2, intr_free=(False, self.dist_free[0], False), iters=25)
                        r2, _ = self.kf_stats(st2)
                        key = (int(st2["reg"].sum()), -r2)
                        if best_fresh is None or key > best_fresh[0]:
                            best_fresh = (key, st2)
                except Exception as e:  # pragma: no cover
                    self.log("Zoom re-solve failed: %s" % e)
            if best_fresh is not None:
                cands.append(best_fresh[1])
            self.zoom = False
        best, best_key = st_fixed, None
        for c in cands:
            rms_z, n_z = self.kf_stats(c)
            reg_z = int(c["reg"].sum())
            fr = c["fcam"][c["reg"]]
            vary = fr.max() / max(fr.min(), 1e-9)
            self.log("Lens check: fixed rms %.3fpx (%d kf) vs zoom rms %.3fpx (%d kf), focal range x%.3f"
                     % (rms_f, reg_f, rms_z, reg_z, vary))
            better = (reg_z > reg_f + max(2, 0.05 * nK) and rms_z < 2 * rms_f + self.s) or \
                     (reg_z >= 0.98 * reg_f and vary > 1.04 and rms_z < 0.9 * rms_f and n_z >= 0.9 * n_f)
            if better and (best_key is None or (reg_z, -rms_z) > best_key):
                best, best_key = c, (reg_z, -rms_z)
        if best is not st_fixed:
            self.log("Focal length changes during the shot -> zoom solve")
            self.zoom = True
        return best

    # ---------------------------------------------------------- focal search
    def choose_focal(self):
        W = max(self.W, self.H)
        known = self.p.get("focal_px")
        base_intr = [W * 1.0, 0.0, 0.0, self.cx, self.cy]
        if known:
            base_intr[0] = float(known)
            return base_intr, None
        cands = [0.6, 1.0, 1.6, 2.6]
        prior = self.p.get("focal_prior_px")
        if prior:
            cands = [prior / W * m for m in (0.8, 1.0, 1.25)]
        pairs = self.find_init_pairs(base_intr)
        if not pairs or pairs[0]["score"] <= 0:
            return base_intr, pairs
        pr0 = pairs[0]
        best = None
        for i, m in enumerate(cands):
            self.check_stop()
            intr = [W * m, 0.0, 0.0, self.cx, self.cy]
            pr = self.analyse_pair(pr0["a"], pr0["b"], intr)
            if pr is None or pr["n"] < 30:
                continue
            st = self.new_state(intr)
            try:
                ok = self.reconstruct(st, pr, kf_limit=10, report=False)
            except (np.linalg.LinAlgError, cv2.error):
                ok = False
            if not ok:
                continue
            out = self.global_ba(st, intr_free=(True, self.dist_free[0], False), iters=25)
            if out is None:
                continue
            n_reg = int(st["reg"].sum())
            score = out["rms"] * (1.0 + 2.0 * max(0, 12 - n_reg) / 12.0)
            self.log("  focal candidate %.0fpx -> refined %.0fpx, rms %.3fpx, %d keyframes"
                     % (W * m, out["intr"][0], out["rms"], n_reg))
            if best is None or score < best[0]:
                best = (score, out["intr"][0])
            self.progress((i + 1) / len(cands), "Estimating focal length")
        if best is not None:
            base_intr[0] = float(best[1])
        self.log("Estimated focal length: %.1f px" % base_intr[0])
        return base_intr, None

    # ---------------------------------------------------- all-frame registration
    def register_all_frames(self, st):
        tr = self.tr
        intr = st["intr"]
        nF = tr.n_frames
        regs = np.nonzero(st["reg"])[0]
        kf_fr = self.kf_frames[regs]
        R_all = np.tile(np.eye(3), (nF, 1, 1))
        t_all = np.zeros((nF, 3))
        have = np.zeros(nF, bool)
        for k in regs:
            f = self.kf_frames[k]
            R_all[f], t_all[f] = st["R"][k], st["t"][k]
            have[f] = True
        # initial guesses by interpolation / extrapolation
        for f in range(nF):
            if have[f]:
                continue
            j = np.searchsorted(kf_fr, f)
            if 0 < j < len(kf_fr):
                ka, kb = regs[j - 1], regs[j]
                fa, fb = kf_fr[j - 1], kf_fr[j]
                s = (f - fa) / float(fb - fa)
                R_all[f], t_all[f] = slerp_pose(st["R"][ka], st["t"][ka], st["R"][kb], st["t"][kb], s)
            else:
                kk = regs[0] if j == 0 else regs[-1]
                R_all[f], t_all[f] = st["R"][kk], st["t"][kk]
        # per-frame focal: interpolate keyframe focals (zoom), else constant
        if st.get("zoom"):
            st["f_all"] = np.interp(np.arange(nF), kf_fr, st["fcam"][regs])
        else:
            st["f_all"] = np.full(nF, float(intr[0]))
        fz = st["f_all"] if st.get("zoom") else None
        Xok = st["Xok"]
        sel = Xok[tr.tid]
        ci, tid, xy = tr.fid[sel].astype(np.int64), tr.tid[sel].astype(np.int64), tr.xy[sel]
        # bound memory on very long shots: consistent subset of tracks
        cap = 2 * int(self.p.get("max_obs_per_frame", 800))
        per_frame = len(ci) / max(nF, 1)
        if per_frame > cap:
            keep = _track_subset(tid, cap / per_frame)
            ci, tid, xy = ci[keep], tid[keep], xy[keep]
        tripod = st.get("tripod", False)
        R_all, t_all, err = ba.refine_poses(R_all, t_all, st["X"][tid], ci, xy, intr, nF,
                                            fix_translation=tripod, huber=self.huber, iters=20,
                                            device=self.device, dtype=self.dtype, f_cam=fz)
        # second pass without outliers
        keep = err < self.thr * 1.5
        R_all, t_all, err2 = ba.refine_poses(R_all, t_all, st["X"][tid[keep]], ci[keep], xy[keep], intr, nF,
                                             fix_translation=tripod, huber=self.huber, iters=10,
                                             device=self.device, dtype=self.dtype, f_cam=fz)
        good = err2 < self.thr
        n_good = np.bincount(ci[keep][good], minlength=nF)
        n_all = np.bincount(ci, minlength=nF)
        solved = (n_good >= 8) & (n_good >= 0.2 * np.maximum(n_all, 1))
        solved[self.kf_frames[regs]] = True
        return R_all, t_all, solved

    def frame_obs_mask(self, st, R_all, t_all, solved, tid_ok):
        """Observations (all frames) of reconstructed points that are inliers."""
        tr = self.tr
        sel = tid_ok[tr.tid] & solved[tr.fid]
        idx = np.nonzero(sel)[0]
        p, z = project_batched(R_all, t_all, st["X"], tr.fid[idx], tr.tid[idx], st["intr"], st.get("f_all"))
        e = np.linalg.norm(p - tr.xy[idx], axis=1)
        good = (e < self.thr) & (z > 0)
        return idx[good]

    def triangulate_all(self, st, R_all, t_all, solved, min_len=6, min_angle=1.0):
        """Triangulate tracks that never had two keyframes, using all frames."""
        tr = self.tr
        cand = ~st["Xok"] & ~st["bad"]
        ts, te = tr.t_start, tr.t_end
        cand &= (te - ts + 1) >= min_len
        cand &= (ts >= 0) & (te < tr.n_frames)
        cand &= solved[np.clip(ts, 0, tr.n_frames - 1)] & solved[np.clip(te, 0, tr.n_frames - 1)]
        tids = np.nonzero(cand)[0]
        if len(tids) == 0:
            return 0
        # observation of each track at its first and last frame
        def obs_at(frames, tids_):
            out = np.zeros((len(tids_), 2))
            for f in np.unique(frames):
                s = frames == f
                ids_f, xy_f = tr.frame(f)
                pos = np.searchsorted(ids_f, tids_[s])
                out[s] = xy_f[pos]
            return out
        x1 = obs_at(ts[tids], tids)
        x2 = obs_at(te[tids], tids)
        intr = st["intr"]
        fa = st.get("f_all")
        i1, i2 = list(intr), list(intr)
        if fa is not None:
            i1[0], i2[0] = fa[ts[tids]], fa[te[tids]]
        n1 = undistort_norm(x1, i1)
        n2 = undistort_norm(x2, i2)
        R1, t1 = R_all[ts[tids]], t_all[ts[tids]]
        R2, t2 = R_all[te[tids]], t_all[te[tids]]
        X, ok = triangulate_pairs(R1, t1, R2, t2, n1, n2)
        ang = ray_angles(centers(R1, t1), centers(R2, t2), X)
        z1 = np.einsum("nij,nj->ni", R1, X)[:, 2] + t1[:, 2]
        z2 = np.einsum("nij,nj->ni", R2, X)[:, 2] + t2[:, 2]
        ok &= (ang >= min_angle) & (z1 > 0) & (z2 > 0)
        tids, X = tids[ok], X[ok]
        st["X"][tids] = X
        st["Xok"][tids] = True
        # validate against every observation of these tracks
        sel = np.isin(tr.tid, tids) & solved[tr.fid]
        idx = np.nonzero(sel)[0]
        p, z = project_batched(R_all, t_all, st["X"], tr.fid[idx], tr.tid[idx], intr, fa)
        e = np.linalg.norm(p - tr.xy[idx], axis=1)
        bad = (e > self.thr) | (z <= 0)
        nb = np.bincount(tr.tid[idx][bad], minlength=tr.n_tracks)
        na = np.bincount(tr.tid[idx], minlength=tr.n_tracks)
        reject = tids[nb[tids] > 0.2 * na[tids]]
        st["Xok"][reject] = False
        st["bad"][reject] = True
        return int(len(tids) - len(reject))

    def final_ba(self, st, R_all, t_all, solved, intr_free):
        tr = self.tr
        max_per = int(self.p.get("max_obs_per_frame", 800))
        idx = self.frame_obs_mask(st, R_all, t_all, solved, st["Xok"])
        # cap observations per frame by keeping a consistent random subset of
        # tracks (same tracks in every frame -> long constraint chains)
        fid = tr.fid[idx]
        tid = tr.tid[idx]
        per_frame = len(idx) / max(int(solved.sum()), 1)
        if per_frame > max_per:
            keep = _track_subset(tid, max_per / per_frame)
            idx, fid, tid = idx[keep], fid[keep], tid[keep]
        uniq, inv, cnt = np.unique(tid, return_inverse=True, return_counts=True)
        keep = cnt[inv] >= 2
        idx, fid, tid = idx[keep], fid[keep], tid[keep]
        uniq, inv = np.unique(tid, return_inverse=True)
        frames = np.nonzero(solved)[0]
        fmap = np.full(tr.n_frames, -1)
        fmap[frames] = np.arange(len(frames))
        ci = fmap[fid]
        cam_fixed = np.zeros(len(frames), bool)
        cam_fixed[0] = True
        self.log("Final bundle adjustment: %d frames, %d points, %d observations"
                 % (len(frames), len(uniq), len(idx)))
        zk = {}
        if st.get("zoom"):
            zk = {"cam_focal": st["f_all"][frames], "cam_time": frames.astype(float),
                  "focal_smooth": float(self.p.get("zoom_smooth", 20.0))}
        out = self.run_ba(R_all[frames], t_all[frames], st["X"][uniq], ci, inv, tr.xy[idx], st["intr"],
                          cam_fixed=cam_fixed, intr_free=intr_free, max_iters=int(self.p.get("final_iters", 20)),
                          fix_translation=st.get("tripod", False), **zk)
        if zk:
            st["f_all"][frames] = out["focal_cam"]
        else:
            st["f_all"][:] = out["intr"][0]
        R_all[frames] = out["R"]
        t_all[frames] = out["t"]
        st["X"][uniq] = out["X"]
        st["intr"] = out["intr"]
        self.log("  rms %.3f -> %.3f px in %.1fs (%d iterations)" % (out["rms0"], out["rms"], out["time"], out["iters"]))
        return out

    # ------------------------------------------------------------------ main
    def solve(self):
        t0 = time.time()
        self.stage(0.0, 0.05)
        self.select_keyframes()
        if len(self.kf_frames) < 2:
            raise SolveError("Footage too short to solve")
        motion = self.p.get("motion", "AUTO")

        self.stage(0.05, 0.15)
        self.progress(0, "Analysing camera motion")
        tripod = motion == "TRIPOD"
        intr = None
        pairs = None
        if not tripod:
            intr, pairs = self.choose_focal()
            self.focal_est = float(intr[0])
            pairs = self.find_init_pairs(intr)
            good_pairs = [p for p in pairs if p["n"] >= 40 and p["angle"] >= 1.0 and p["hratio"] < 0.95]
            if not good_pairs:
                good_pairs = [p for p in pairs if p["n"] >= 30 and p["angle"] >= 0.4]
            if not good_pairs:
                if motion == "FREE":
                    raise SolveError("Not enough parallax (camera translation) to solve a free-moving "
                                     "camera. Try Camera Motion = Tripod.")
                self.log("Very little parallax detected -> solving as tripod / nodal pan")
                tripod = True
            else:
                self.log("Initial pair: frames %d & %d (%d matches, %.1f deg parallax)"
                         % (self.tr.frame_ids[self.kf_frames[good_pairs[0]["a"]]],
                            self.tr.frame_ids[self.kf_frames[good_pairs[0]["b"]]],
                            good_pairs[0]["n"], good_pairs[0]["angle"]))

        self.stage(0.20, 0.45)
        if tripod:
            if intr is None:
                W = max(self.W, self.H)
                known = self.p.get("focal_px")
                intr = [float(known) if known else W * 1.0, 0.0, 0.0, self.cx, self.cy]
            st = self.new_state(intr)
            self.reconstruct_tripod(st)
            if not self.p.get("focal_px"):
                # focal is observable from rotation: refine it
                self.global_ba(st, intr_free=(True, self.dist_free[0], False), iters=30)
        else:
            st = None
            for pr in good_pairs[:4]:
                st = self.new_state(intr)
                if self.reconstruct(st, pr):
                    if st["reg"].sum() >= 0.5 * len(self.kf_frames) or pr is good_pairs[min(3, len(good_pairs) - 1)]:
                        break
                    self.log("Initial pair only reached %d keyframes, trying another" % st["reg"].sum())
            if st is None or st["reg"].sum() < 2:
                raise SolveError("Could not initialise the reconstruction")
        if not tripod and motion == "AUTO":
            st, tripod = self.select_motion_model(st)
        if (self.p.get("lens_mode", "AUTO") == "AUTO" and not self.p.get("focal_px")
                and not st.get("zoom")):
            st = self.select_lens_model(st, None if tripod else good_pairs, tripod)
        intr_free = (self.p.get("refine_focal", True) or not self.p.get("focal_px"),
                     self.dist_free[0], self.dist_free[1])
        if tripod:
            intr_free = (intr_free[0], intr_free[1], False)
        self.progress(1.0, "Global refinement of keyframes")
        for _ in range(2):
            self.global_ba(st, intr_free=intr_free, iters=25)
        n_reg = int(st["reg"].sum())
        self.log("Keyframes solved: %d/%d, %d points, focal %.1fpx, k1 %.4f, k2 %.4f"
                 % (n_reg, len(self.kf_frames), int(st["Xok"].sum()), st["intr"][0], st["intr"][1], st["intr"][2]))
        if st.get("zoom"):
            fr = st["fcam"][st["reg"]]
            self.log("Zoom lens: focal varies %.0f - %.0f px over the shot" % (fr.min(), fr.max()))

        self.stage(0.65, 0.10)
        self.progress(0, "Registering every frame")
        R_all, t_all, solved = self.register_all_frames(st)
        if not tripod:
            added = self.triangulate_all(st, R_all, t_all, solved)
            self.log("Added %d points from in-between frames" % added)

        self.stage(0.75, 0.22)
        if self.p.get("full_ba", True):
            self.progress(0, "Final bundle adjustment (all frames)")
            for rep in range(2):
                self.check_stop()
                self.final_ba(st, R_all, t_all, solved, intr_free)
                self.progress(0.5 * (rep + 1), "Final bundle adjustment (all frames)")
        # re-check per frame quality after the final adjustment
        idx = self.frame_obs_mask(st, R_all, t_all, solved, st["Xok"])
        n_good = np.bincount(self.tr.fid[idx], minlength=self.tr.n_frames)
        solved &= n_good >= 6
        self.st = st
        self.stage(0.97, 0.03)
        return self.package(st, R_all, t_all, solved, tripod, time.time() - t0)

    def package(self, st, R_all, t_all, solved, tripod, elapsed):
        tr = self.tr
        intr = st["intr"]
        # final statistics
        idx = self.frame_obs_mask(st, R_all, t_all, solved, st["Xok"])
        p, _ = project_batched(R_all, t_all, st["X"], tr.fid[idx], tr.tid[idx], intr, st.get("f_all"))
        e = np.linalg.norm(p - tr.xy[idx], axis=1)
        rms = float(np.sqrt((e ** 2).mean())) if len(e) else float("nan")
        frame_err = np.zeros(tr.n_frames)
        if len(e):
            s = np.bincount(tr.fid[idx], weights=e ** 2, minlength=tr.n_frames)
            c = np.bincount(tr.fid[idx], minlength=tr.n_frames)
            frame_err = np.sqrt(s / np.maximum(c, 1))
        n_obs = np.bincount(tr.tid[idx], minlength=tr.n_tracks)
        pts_ok = st["Xok"] & (n_obs >= 2)
        X = st["X"][pts_ok]
        cols = tr.colors[pts_ok]
        nobs = n_obs[pts_ok]
        # normalise scale: median point depth == 5 units (free move)
        Cs = centers(R_all[solved], t_all[solved])
        if len(X) and solved.any():
            if tripod:
                scale = 1.0
            else:
                d = np.linalg.norm(X - Cs.mean(0), axis=1)
                med = np.median(d)
                scale = 5.0 / med if med > 1e-12 else 1.0
                keep = d < med * 50
                X, cols, nobs = X[keep], cols[keep], nobs[keep]
            X = X * scale
            t_all = t_all * scale
        return {
            "R": R_all, "t": t_all, "solved": solved, "frame_ids": tr.frame_ids,
            "focal_px": float(np.median(st["f_all"][solved])) if solved.any() else float(intr[0]),
            "focal_frames": st["f_all"], "zoom": bool(st.get("zoom")),
            "k1": float(intr[1]), "k2": float(intr[2]),
            "width": tr.width, "height": tr.height,
            "points": X, "colors": cols, "point_obs": nobs,
            "rms": rms, "frame_err": frame_err, "tripod": bool(tripod),
            "n_keyframes": int(st["reg"].sum()), "elapsed": float(elapsed),
        }


def _track_subset(tid, ratio):
    """Deterministic pseudo-random subset of tracks (same tracks in every frame)."""
    h = (tid.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(1000003)
    return h < np.uint64(int(min(1.0, ratio) * 1000003))


def project_batched(R_all, t_all, X_all, fid, tid, intr, f_all=None):
    f, k1, k2, cx, cy = intr
    if f_all is not None:
        f = np.asarray(f_all)[fid][:, None]
    R = R_all[fid]
    Pc = np.einsum("nij,nj->ni", R, X_all[tid]) + t_all[fid]
    z = Pc[:, 2]
    u = Pc[:, :2] / np.where(z > 1e-9, z, 1e-9)[:, None]
    r2 = (u * u).sum(1, keepdims=True)
    p = f * u * (1 + k1 * r2 + k2 * r2 * r2) + np.array([cx, cy])
    return p, z
