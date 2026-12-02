"""Render a synthetic test video with exact ground-truth camera.

A small textured "room" (floor, walls, boxes) is ray-cast in numpy; the
camera follows a handheld-like path; one box moves independently (moving
object outlier); a radial lens distortion is applied.  Writes video.mp4 and
gt.npz (R, t world->camera OpenCV convention, focal_px, k1)."""

import argparse
import os

import cv2
import numpy as np


def make_texture(rng, size=512):
    tex = np.zeros((size, size, 3), np.float32)
    for s in [3, 9, 27, 81]:
        n = rng.random((size // s + 2, size // s + 2, 3)).astype(np.float32)
        tex += cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC) * (s ** 0.5)
    tex /= tex.max()
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        p = rng.integers(0, size, 2)
        r = int(rng.integers(4, 30))
        if rng.random() < 0.5:
            cv2.circle(tex, tuple(int(v) for v in p), r, [v / 255 for v in c], -1)
        else:
            cv2.rectangle(tex, tuple(int(v) for v in p), tuple(int(v) for v in p + r), [v / 255 for v in c], -1)
    return (np.clip(tex, 0, 1) * 255).astype(np.uint8)


class Rect:
    def __init__(self, center, u, v, hu, hv, tex, tex_scale=120.0):
        self.c = np.array(center, float)
        self.u = np.array(u, float) / np.linalg.norm(u)
        self.v = np.array(v, float) / np.linalg.norm(v)
        self.n = np.cross(self.u, self.v)
        self.hu, self.hv, self.tex = hu, hv, tex
        self.ts = tex_scale


def box(center, size, tex, ts=120.0):
    cx, cy, cz = center
    s = size / 2
    return [
        Rect((cx, cy, cz - s), (1, 0, 0), (0, 1, 0), s, s, tex, ts),
        Rect((cx, cy, cz + s), (1, 0, 0), (0, 1, 0), s, s, tex, ts),
        Rect((cx - s, cy, cz), (0, 0, 1), (0, 1, 0), s, s, tex, ts),
        Rect((cx + s, cy, cz), (0, 0, 1), (0, 1, 0), s, s, tex, ts),
        Rect((cx, cy - s, cz), (1, 0, 0), (0, 0, 1), s, s, tex, ts),
    ]


def render(rects, R, t, rays_cam, H, W):
    C = -R.T @ t
    d = rays_cam @ R  # world ray directions (R^T * ray)
    depth = np.full(H * W, np.inf, np.float32)
    # sky: smooth gradient by elevation (featureless)
    el = np.clip(-d[:, 1] / np.linalg.norm(d, axis=1), -1, 1)
    sky = np.stack([200 - 60 * el, 170 - 50 * el, 140 - 70 * el], 1)
    out = np.clip(sky, 0, 255).astype(np.uint8)
    for r in rects:
        denom = d @ r.n
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = ((r.c - C) @ r.n) / denom
        P = C + lam[:, None] * d
        q = P - r.c
        a = q @ r.u
        b = q @ r.v
        hit = (lam > 0.05) & (np.abs(a) < r.hu) & (np.abs(b) < r.hv) & (lam < depth)
        if not hit.any():
            continue
        ts = r.tex.shape[0]
        su = ((a[hit] / r.hu + 1) * 0.5 * (ts - 1)) * (2.0 * r.hu / 2.0 % 1 + 1)
        sv = ((b[hit] / r.hv + 1) * 0.5 * (ts - 1))
        su = (a[hit] * r.ts) % (ts - 1)
        sv = (b[hit] * r.ts) % (ts - 1)
        out[hit] = r.tex[sv.astype(int), su.astype(int)]
        depth[hit] = lam[hit]
    return out.reshape(H, W, 3)


def look_at(C, target):
    z = target - C
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, -1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--tripod", action="store_true")
    ap.add_argument("--fov", type=float, default=60.0)
    ap.add_argument("--k1", type=float, default=-0.06)
    ap.add_argument("--drone", action="store_true", help="outdoor drone shot: sky, fast yaw, motion blur")
    ap.add_argument("--blur_sub", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(3)
    os.makedirs(a.out, exist_ok=True)
    W, H = a.width, a.height
    f = W / 2 / np.tan(np.radians(a.fov) / 2)
    texs = [make_texture(rng) for _ in range(6)]
    # y is down (OpenCV world): floor at y = +1.6
    rects = [
        Rect((0, 1.6, 6), (1, 0, 0), (0, 0, 1), 12, 12, texs[0]),       # floor
        Rect((0, -1, 14), (1, 0, 0), (0, 1, 0), 12, 4, texs[1]),       # back wall
        Rect((-7, -1, 6), (0, 0, 1), (0, 1, 0), 12, 4, texs[2]),       # left wall
        Rect((7, -1, 6), (0, 0, 1), (0, 1, 0), 12, 4, texs[3]),        # right wall
    ]
    rects += box((-2, 1.0, 7), 1.2, texs[4]) + box((2.5, 0.8, 9), 1.6, texs[5]) + box((0.5, 1.2, 5), 0.8, texs[2])
    if a.drone:
        rects = [Rect((0, 0, 60), (1, 0, 0), (0, 0, 1), 150, 150, texs[0], 6.0)]
        for _ in range(14):
            sz = rng.uniform(4, 10)
            rects += box((rng.uniform(-60, 60), -sz / 2, rng.uniform(20, 110)), sz, texs[int(rng.integers(1, 6))], 6.0)
    # distorted pixel grid -> undistorted rays
    xs, ys = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    nd = np.stack([(xs - W / 2) / f, (ys - H / 2) / f], -1).reshape(-1, 2)
    u = nd.copy()
    for _ in range(10):
        r2 = (u ** 2).sum(1, keepdims=True)
        u = nd / (1 + a.k1 * r2)
    rays = np.c_[u, np.ones(len(u))]
    Rs, ts = [], []
    vw = cv2.VideoWriter(os.path.join(a.out, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 24, (W, H))
    def pose(s):
        if a.drone:
            C = np.array([-10 + 20 * s, -12.0 + 2 * np.sin(3 * s), 15 * s])
            phi = 0.9 * np.sin(5 * s)
            target = C + np.array([30 * np.sin(phi), 7.0, 30 * np.cos(phi)])
            R, tv = look_at(C, target)
            return R, -R @ C
        return None

    for i in range(a.frames):
        s = i / max(a.frames - 1, 1)
        if a.drone:
            # shutter open fraction: heavy blur in the middle third
            shutter = 0.95 if a.frames / 3 < i < 2 * a.frames / 3 else 0.25
            acc = np.zeros((H, W, 3), np.float32)
            for j in range(a.blur_sub):
                ds = shutter * (j / (a.blur_sub - 1) - 0.5) / max(a.frames - 1, 1)
                Rj, tj = pose(s + ds)
                acc += render(rects, Rj, tj, rays, H, W)
            img = (acc / a.blur_sub).astype(np.uint8)
            R, tv = pose(s)
            noise = rng.normal(0, 2.0, img.shape)
            vw.write(np.clip(img + noise, 0, 255).astype(np.uint8))
            Rs.append(R)
            ts.append(tv)
            continue
        if a.tripod:
            C = np.array([0.0, -0.2, 0.0])
            target = np.array([-4 + 8 * s, 0.3 * np.sin(6 * s), 10])
        else:
            C = np.array([-2.5 + 5 * s, -0.3 + 0.15 * np.sin(9 * s), 0.5 * s + 0.05 * np.sin(23 * s)])
            target = np.array([0.6 * np.sin(4 * s), 0.6, 8.0])
        R, tv = look_at(C, target)
        roll = 0.03 * np.sin(13 * s)
        Rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
        R = Rz @ R
        tv = -R @ C
        moving = box((-1.0 + 3 * s, 0.9, 4.0 + np.sin(5 * s)), 0.7, texs[1])
        img = render(rects + moving, R, tv, rays, H, W)
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        noise = rng.normal(0, 2.0, img.shape)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        vw.write(img)
        Rs.append(R)
        ts.append(tv)
    vw.release()
    np.savez(os.path.join(a.out, "gt.npz"), R=np.array(Rs), t=np.array(ts), focal_px=f, k1=a.k1, width=W, height=H)
    print("wrote", a.out, "focal", f)


if __name__ == "__main__":
    main()
