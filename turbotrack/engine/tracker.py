"""Sequential feature tracking built for real-world footage.

Video is sequential, so instead of extracting descriptors in every frame and
matching all frame pairs (COLMAP/GLOMAP, O(N^2)) features are followed from
frame to frame with pyramidal Lucas-Kanade.  On top of plain KLT this tracker
adds the things that break on drone / handheld footage:

* Motion prediction - every track is predicted with its own velocity plus the
  frame's global motion measured by phase correlation.  Phase correlation
  works on low frequencies, which survive heavy motion blur, so fast yaws and
  blurred frames still get a good starting point for LK.
* Blur awareness - frame sharpness is measured continuously.  On blurred
  frames tracking tolerances widen and no new features are seeded (corners
  found in blur are unreliable); seeding waits for the next sharp frame.
* Track re-linking - tracks lost in blur or occlusion keep a binary
  descriptor and a predicted position.  When features are seeded again they
  are matched against recently lost tracks and continue under the old
  identity, so geometry stays connected across blurry stretches.
* Texture awareness (sky) - grid cells without real texture (sky, haze,
  water, blank walls) are detected with an absolute corner-strength test and
  put to sleep; their feature budget moves to textured cells.
"""

import math
import time

import cv2
import numpy as np


class Tracks:
    """All 2D observations, sorted by frame (and by track id inside a frame)."""

    def __init__(self, tid, fid, xy, colors, frame_ids, width, height, fps, blur=None):
        self.tid = tid  # (No,) int32  track id per observation
        self.fid = fid  # (No,) int32  local frame number (0..n_frames-1)
        self.xy = xy  # (No,2) float64 full resolution pixel coords (pixel-edge convention)
        self.colors = colors  # (Nt,3) uint8 RGB
        self.frame_ids = frame_ids  # (n_frames,) source frame index of each local frame
        self.n_frames = len(frame_ids)
        self.n_tracks = len(colors)
        self.width = width
        self.height = height
        self.fps = fps
        self.blur = blur if blur is not None else np.ones(self.n_frames)  # relative sharpness
        self.ptr = np.searchsorted(fid, np.arange(self.n_frames + 1))
        self.t_start = np.full(self.n_tracks, 1 << 30, np.int64)
        self.t_end = np.full(self.n_tracks, -1, np.int64)
        np.minimum.at(self.t_start, tid, fid)
        np.maximum.at(self.t_end, tid, fid)

    def frame(self, f):
        a, b = self.ptr[f], self.ptr[f + 1]
        return self.tid[a:b], self.xy[a:b]


def _hamming(a, b):
    """Pairwise Hamming distances between uint8 descriptor sets."""
    x = np.bitwise_xor(a[:, None, :], b[None, :, :])
    return np.unpackbits(x, axis=2).sum(2)


class _Lost:
    """Recently lost tracks that may be re-linked."""

    def __init__(self, max_age):
        self.max_age = max_age
        self.ids = np.zeros(0, np.int64)
        self.pos = np.zeros((0, 2), np.float32)
        self.desc = np.zeros((0, 32), np.uint8)
        self.age = np.zeros(0, np.int32)

    def add(self, ids, pos, desc):
        if len(ids) == 0:
            return
        self.ids = np.concatenate([self.ids, ids])
        self.pos = np.concatenate([self.pos, pos.astype(np.float32)])
        self.desc = np.concatenate([self.desc, desc])
        self.age = np.concatenate([self.age, np.zeros(len(ids), np.int32)])

    def step(self, shift):
        self.pos += np.asarray(shift, np.float32)
        self.age += 1
        keep = self.age <= self.max_age
        self.ids, self.pos, self.desc, self.age = self.ids[keep], self.pos[keep], self.desc[keep], self.age[keep]

    def remove(self, mask):
        keep = ~mask
        self.ids, self.pos, self.desc, self.age = self.ids[keep], self.pos[keep], self.desc[keep], self.age[keep]


def _describe(orb, gray, pts):
    """ORB descriptors (upright) at points. Returns (valid_mask, desc)."""
    if len(pts) == 0:
        return np.zeros(0, bool), np.zeros((0, 32), np.uint8)
    kps = [cv2.KeyPoint(float(x), float(y), 31, 0) for x, y in pts]
    for i, k in enumerate(kps):
        k.class_id = i
    kps2, desc = orb.compute(gray, kps)
    valid = np.zeros(len(pts), bool)
    out = np.zeros((len(pts), 32), np.uint8)
    if desc is not None and len(kps2):
        idx = np.array([k.class_id for k in kps2])
        valid[idx] = True
        out[idx] = desc
    return valid, out


def track(source_iter, n_frames_hint, width, height, proxy_w, proxy_h, params,
          progress=None, should_stop=None, log=print):
    """Run the tracker over an iterator of (index, gray, bgr) proxy frames."""
    max_feat = int(params.get("max_features", 2000))
    win = int(params.get("window", 21))
    levels = int(params.get("levels", 5 if max(proxy_w, proxy_h) > 1400 else 4))
    fb_thr0 = float(params.get("fb_threshold", 0.7))
    min_dist = float(params.get("min_distance", max(6.0, proxy_w / 160.0)))
    quality = float(params.get("quality", 0.005))
    relink = bool(params.get("relink", False))
    predict = bool(params.get("predict", True))
    border = win // 2 + 2

    gx = max(4, int(round(math.sqrt(max_feat / 40.0 * proxy_w / proxy_h))))
    gy = max(3, int(round(gx * proxy_h / proxy_w)))
    ncell = gx * gy
    base_per_cell = max(4, int(math.ceil(max_feat / ncell)))
    cw = proxy_w / gx
    ch = proxy_h / gy
    sx = width / float(proxy_w)
    sy = height / float(proxy_h)
    relink_radius = max(12.0, 0.04 * max(proxy_w, proxy_h))

    lk_flags = cv2.OPTFLOW_USE_INITIAL_FLOW
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01)
    subpix_crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.03)
    orb = cv2.ORB_create(edgeThreshold=15, patchSize=31)

    # small images for global motion (phase correlation) and sharpness
    gscale = min(1.0, 320.0 / max(proxy_w, proxy_h))
    gsize = (max(32, int(proxy_w * gscale)), max(32, int(proxy_h * gscale)))
    hann = cv2.createHanningWindow((gsize[0], gsize[1]), cv2.CV_32F)

    obs_t, obs_f, obs_xy = [], [], []
    colors = []
    frame_ids = []
    blur_hist = []
    sharp_list = []
    next_id = 0
    pts = np.zeros((0, 2), np.float32)
    vel = np.zeros((0, 2), np.float32)
    ids = np.zeros(0, np.int64)
    prev_gray = None
    prev_small = None
    lost = _Lost(int(params.get("relink_frames", 45)))
    cell_sleep = np.zeros(ncell, np.int64)  # frame index until which a cell is "dead"
    eig_ref = None  # running reference of corner strength in textured areas
    n_relinked = 0
    t0 = time.time()
    last_report = 0.0

    for local, (idx, gray, bgr) in enumerate(source_iter):
        if should_stop is not None and should_stop():
            raise KeyboardInterrupt("cancelled")
        frame_ids.append(idx)
        small = cv2.resize(gray, gsize, interpolation=cv2.INTER_AREA).astype(np.float32)
        sharp = float(cv2.Laplacian(small, cv2.CV_32F).var())
        blur_hist.append(sharp)
        ref_sharp = float(np.median(blur_hist[-60:]))
        rel_sharp = sharp / max(ref_sharp, 1e-6)
        blurry = rel_sharp < 0.55
        sharp_list.append(min(rel_sharp, 2.0))

        # ------------------------------------------------ global motion
        shift = np.zeros(2, np.float32)
        if prev_small is not None:
            (dx, dy), resp = cv2.phaseCorrelate(prev_small, small, hann)
            if resp > 0.03 and predict:
                shift = np.array([dx / gscale, dy / gscale], np.float32)
        lost.step(shift)

        # ------------------------------------------------ track
        if prev_gray is not None and len(pts):
            if not predict:
                pred = pts.copy()
            elif len(vel):
                med_v = np.median(vel, axis=0)
                pred = pts + (vel - med_v) * 0.6 + shift
            else:
                pred = pts + shift
            fb_thr = fb_thr0 * (2.5 if (blurry and predict) else 1.0)
            p0 = pts.reshape(-1, 1, 2)
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, pred.reshape(-1, 1, 2).copy(),
                                                  winSize=(win, win), maxLevel=levels, criteria=crit,
                                                  flags=lk_flags)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, p0.copy(),
                                                   winSize=(win, win), maxLevel=levels, criteria=crit,
                                                   flags=lk_flags)
            p1 = p1.reshape(-1, 2)
            fb = np.linalg.norm(p0r.reshape(-1, 2) - pts, axis=1)
            good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thr)
            good &= (p1[:, 0] >= border) & (p1[:, 0] < proxy_w - border)
            good &= (p1[:, 1] >= border) & (p1[:, 1] < proxy_h - border)
            # remember lost tracks (descriptor from the last frame they were good)
            if relink and (~good).any():
                lp = pts[~good]
                inb = ((lp[:, 0] > border) & (lp[:, 0] < proxy_w - border) &
                       (lp[:, 1] > border) & (lp[:, 1] < proxy_h - border))
                if inb.any():
                    ok_d, desc = _describe(orb, prev_gray, lp[inb])
                    lid = ids[~good][inb][ok_d]
                    lost.add(lid, lp[inb][ok_d] + shift, desc[ok_d])
            newpts = p1[good].astype(np.float32)
            vel = (newpts - pts[good]).astype(np.float32)
            pts = newpts
            ids = ids[good]

        # ------------------------------------------------ replenish (sharp frames only)
        cell = (np.minimum((pts[:, 0] / cw).astype(int), gx - 1) +
                gx * np.minimum((pts[:, 1] / ch).astype(int), gy - 1)) if len(pts) else np.zeros(0, int)
        counts = np.bincount(cell, minlength=ncell)
        alive_cells = max(1, int((cell_sleep <= local).sum()))
        per_cell = min(base_per_cell * 3, int(math.ceil(max_feat / alive_cells)))
        need_cells = np.nonzero((counts < per_cell * 0.6) & (cell_sleep <= local))[0]
        if len(need_cells) and (not blurry or len(pts) < 0.25 * max_feat):
            mask = np.full(gray.shape, 255, np.uint8)
            mask[:border, :] = 0
            mask[-border:, :] = 0
            mask[:, :border] = 0
            mask[:, -border:] = 0
            r = int(max(1, round(min_dist)))
            for x, y in pts:
                cv2.circle(mask, (int(x), int(y)), r, 0, -1)
            new = []
            for c in need_cells:
                cx0, cy0 = int((c % gx) * cw), int((c // gx) * ch)
                cx1, cy1 = int(min(proxy_w, cx0 + cw + 1)), int(min(proxy_h, cy0 + ch + 1))
                want = per_cell - counts[c]
                roi_m = mask[cy0:cy1, cx0:cx1]
                if want <= 0 or not roi_m.any():
                    continue
                roi = gray[cy0:cy1, cx0:cx1]
                corners = cv2.goodFeaturesToTrack(roi, maxCorners=int(want), qualityLevel=quality,
                                                  minDistance=min_dist, mask=roi_m, blockSize=7)
                if corners is None:
                    cell_sleep[c] = local + 15
                    continue
                corners = corners.reshape(-1, 2)
                # absolute texture test: reject weak "corners" (sky, haze, noise)
                eig = cv2.cornerMinEigenVal(roi, 7, 3)
                ev = eig[corners[:, 1].astype(int).clip(0, roi.shape[0] - 1),
                         corners[:, 0].astype(int).clip(0, roi.shape[1] - 1)]
                if eig_ref is None:
                    eig_ref = float(np.percentile(ev, 75)) if len(ev) else None
                strong = ev >= (0.04 * eig_ref if eig_ref else 0)
                if eig_ref is not None and len(ev):
                    top = float(np.percentile(ev, 75))
                    if top > eig_ref * 0.2:
                        eig_ref = 0.98 * eig_ref + 0.02 * top
                corners = corners[strong]
                if len(corners) < max(1, 0.15 * want):
                    cell_sleep[c] = local + 15  # textureless cell (sky...) -> sleep
                if len(corners) == 0:
                    continue
                corners[:, 0] += cx0
                corners[:, 1] += cy0
                new.append(corners)
            if new:
                new = np.concatenate(new).astype(np.float32)
                cv2.cornerSubPix(gray, new.reshape(-1, 1, 2), (5, 5), (-1, -1), subpix_crit)
                new = new.reshape(-1, 2)
                ok = ((new[:, 0] >= border) & (new[:, 0] < proxy_w - border) &
                      (new[:, 1] >= border) & (new[:, 1] < proxy_h - border))
                new = new[ok]
                nid = np.full(len(new), -1, np.int64)
                # ------------------------------------ re-link lost tracks
                if relink and len(new) and len(lost.ids):
                    ok_d, dnew = _describe(orb, gray, new)
                    cand = np.nonzero(ok_d)[0]
                    if len(cand):
                        dist = np.linalg.norm(new[cand][:, None, :] - lost.pos[None, :, :], axis=2)
                        near = dist < relink_radius
                        if near.any():
                            hd = _hamming(dnew[cand], lost.desc).astype(np.float32)
                            hd[~near] = 999
                            best = hd.argmin(1)
                            bval = hd[np.arange(len(cand)), best]
                            hd2 = hd.copy()
                            hd2[np.arange(len(cand)), best] = 999
                            second = hd2.min(1)
                            back = hd.argmin(0)  # mutual check
                            okm = (bval < 48) & (bval < 0.8 * second) & (back[best] == np.arange(len(cand)))
                            used = np.zeros(len(lost.ids), bool)
                            for i_c in np.nonzero(okm)[0]:
                                j = best[i_c]
                                if used[j]:
                                    continue
                                used[j] = True
                                nid[cand[i_c]] = lost.ids[j]
                            n_relinked += int(used.sum())
                            lost.remove(used)
                fresh = nid < 0
                nid[fresh] = np.arange(next_id, next_id + int(fresh.sum()))
                next_id += int(fresh.sum())
                xi = np.clip(new[fresh, 0].astype(int), 0, proxy_w - 1)
                yi = np.clip(new[fresh, 1].astype(int), 0, proxy_h - 1)
                colors.append(bgr[yi, xi][:, ::-1])
                pts = np.concatenate([pts, new])
                vel = np.concatenate([vel, np.zeros((len(new), 2), np.float32)])
                ids = np.concatenate([ids, nid])
        # keep observations of a frame sorted by track id
        if len(ids) > 1 and np.any(np.diff(ids) < 0):
            o = np.argsort(ids, kind="stable")
            ids, pts, vel = ids[o], pts[o], vel[o]
        if len(pts):
            obs_t.append(ids.astype(np.int32))
            obs_f.append(np.full(len(ids), local, np.int32))
            xy = np.empty((len(pts), 2), np.float64)
            xy[:, 0] = (pts[:, 0] + 0.5) * sx
            xy[:, 1] = (pts[:, 1] + 0.5) * sy
            obs_xy.append(xy)
        prev_gray = gray
        prev_small = small
        now = time.time()
        if progress is not None and now - last_report > 0.25:
            last_report = now
            fps = (local + 1) / max(now - t0, 1e-6)
            progress(local + 1, n_frames_hint, "Tracking frame %d/%d  (%.0f fps, %d features%s)"
                     % (local + 1, n_frames_hint, fps, len(pts), ", motion blur" if blurry else ""))

    if not frame_ids:
        raise RuntimeError("No frames could be read from the footage")
    tid = np.concatenate(obs_t) if obs_t else np.zeros(0, np.int32)
    fid = np.concatenate(obs_f) if obs_f else np.zeros(0, np.int32)
    xy = np.concatenate(obs_xy) if obs_xy else np.zeros((0, 2))
    cols = np.concatenate(colors) if colors else np.zeros((0, 3), np.uint8)
    sharp_arr = np.array(sharp_list)
    n_blur = int((sharp_arr < 0.55).sum())
    log("Tracked %d frames in %.1fs (%.0f fps), %d tracks, %d observations, %d tracks re-linked, "
        "%d blurred frames" % (len(frame_ids), time.time() - t0,
                               len(frame_ids) / max(time.time() - t0, 1e-6),
                               len(cols), len(tid), n_relinked, n_blur))
    return Tracks(tid, fid, xy, cols, np.array(frame_ids), width, height, 0.0, blur=sharp_arr)
