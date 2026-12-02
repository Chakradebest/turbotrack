"""GPU bundle adjustment (PyTorch).

Levenberg-Marquardt with an *implicit* Schur complement solved by
preconditioned conjugate gradients.  Every operation is a batched per
observation tensor op or a scatter-add, so it runs well on CUDA (and on CPU
as a fallback).  Memory is linear in the number of observations, which lets
us optimise every frame of a long 4K shot jointly instead of only keyframes.

Camera model (OpenCV convention, world -> camera):
    Pc = R @ X + t
    u, v = Pc.x / Pc.z, Pc.y / Pc.z
    d = 1 + k1 r^2 + k2 r^4
    px = f * u * d + cx,   py = f * v * d + cy
This is identical to Blender's "Polynomial" lens distortion model (k3 = 0).
"""

import math
import time

import numpy as np
import torch

_DEBUG = False
_dbg = {}
STATS = {"calls": 0, "lm": 0, "tries": 0, "pcg": 0}


# --------------------------------------------------------------------------
# device helpers
# --------------------------------------------------------------------------

def pick_device(prefer_gpu=True):
    """Return (device, dtype, human readable name)."""
    if prefer_gpu:
        try:
            if torch.cuda.is_available():
                idx = torch.cuda.current_device()
                dev = torch.device("cuda", idx)
                # verify kernels exist for this GPU architecture
                x = torch.ones(16, device=dev, dtype=torch.float64)
                float((x @ x) + torch.linalg.inv(torch.eye(3, device=dev, dtype=torch.float64)).sum())
                return dev, torch.float64, torch.cuda.get_device_name(idx) + " (CUDA)"
        except Exception as e:
            print("CUDA unavailable for this GPU, falling back to CPU:", e)
        try:
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                # Apple GPUs have no float64 support
                return torch.device("mps"), torch.float32, "Apple Metal (MPS)"
        except Exception:
            pass
    return torch.device("cpu"), torch.float64, "CPU"


def _t(a, device, dtype):
    return torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=dtype)


def _ti(a, device):
    return torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.long)


def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        [
            torch.stack([z, -v[..., 2], v[..., 1]], -1),
            torch.stack([v[..., 2], z, -v[..., 0]], -1),
            torch.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


def so3_exp(w):
    """Batched Rodrigues: (N,3) axis-angle -> (N,3,3)."""
    th = torch.linalg.norm(w, dim=-1)[..., None, None]
    small = th < 1e-8
    ths = torch.where(small, torch.ones_like(th), th)
    th2 = th * th
    A = torch.where(small, 1.0 - th2 / 6.0, torch.sin(ths) / ths)
    B = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(ths)) / (ths * ths))
    K = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(K)
    return eye + A * K + B * (K @ K)


def _project(Ro, to, Xo, xy, f, k1, k2, cx, cy, need_jac):
    """Residuals (and Jacobians) for per-observation gathered tensors."""
    RX = (Ro @ Xo.unsqueeze(-1)).squeeze(-1)
    Pc = RX + to
    z = Pc[:, 2]
    valid = z > 1e-9
    iz = 1.0 / torch.where(valid, z, torch.ones_like(z))
    u = Pc[:, 0] * iz
    v = Pc[:, 1] * iz
    r2 = u * u + v * v
    d = 1.0 + k1 * r2 + k2 * r2 * r2
    px = f * u * d + cx
    py = f * v * d + cy
    res = torch.stack([px - xy[:, 0], py - xy[:, 1]], -1)
    if not need_jac:
        return res, valid, None, None, None
    Dp = k1 + 2.0 * k2 * r2
    a11 = f * (d + 2.0 * u * u * Dp)
    a12 = f * (2.0 * u * v * Dp)
    a22 = f * (d + 2.0 * v * v * Dp)
    zero = torch.zeros_like(u)
    A = torch.stack([torch.stack([a11, a12], -1), torch.stack([a12, a22], -1)], -2)
    Bm = torch.stack(
        [torch.stack([iz, zero, -u * iz], -1), torch.stack([zero, iz, -v * iz], -1)], -2
    )
    JP = A @ Bm  # d pixel / d Pc   (N,2,3)
    Jc = torch.cat([JP @ (-skew(RX)), JP], -1)  # left perturbation rotation, translation
    Jx = JP @ Ro
    r4 = r2 * r2
    Ji = torch.stack(
        [
            torch.stack([u * d, f * u * r2, f * u * r4], -1),
            torch.stack([v * d, f * v * r2, f * v * r4], -1),
        ],
        -2,
    )
    vm = valid.to(res.dtype)[:, None, None]
    return res, valid, Jc * vm, Jx * vm, Ji * vm


def _robust(res, valid, huber):
    e = torch.linalg.norm(res, dim=-1)
    w = torch.where(e <= huber, torch.ones_like(e), huber / e.clamp(min=1e-12))
    cost = torch.where(e <= huber, e * e, 2.0 * huber * e - huber * huber)
    penalty = torch.full_like(cost, 100.0 * huber * huber)
    cost = torch.where(valid, cost, penalty)
    w = torch.where(valid, w, torch.zeros_like(w))
    return e, w, cost


def _bmv(M, v):
    return (M @ v.unsqueeze(-1)).squeeze(-1)


def _bmtv(M, v):
    # batched M^T @ v
    return (v.unsqueeze(-2) @ M).squeeze(-2)


def _safe_inv(M):
    n = M.shape[-1]
    eye = torch.eye(n, dtype=M.dtype, device=M.device)
    scale = torch.diagonal(M, dim1=-2, dim2=-1).abs().mean(-1).clamp(min=1e-30)[..., None, None]
    return torch.linalg.inv(M + eye * scale * 1e-10)


# --------------------------------------------------------------------------
# full bundle adjustment
# --------------------------------------------------------------------------

def bundle_adjust(
    R, t, X, cam_idx, pt_idx, xy, intr,
    cam_fixed=None,
    fix_translation=False,
    intr_free=(False, False, False),
    fix_scale=True,
    huber=2.0,
    max_iters=25,
    pcg_iters=60,
    pcg_tol=1e-4,
    device=None,
    dtype=None,
    should_stop=None,
    cam_focal=None,
    cam_time=None,
    focal_smooth=20.0,
):
    """Jointly refine camera poses, 3D points and (optionally) f, k1, k2.

    Zoom mode: pass cam_focal (Nc,) to give every camera its own focal length
    (refined jointly).  A second-difference prior along cam_time keeps the
    zoom smooth (constant zoom speed is free, jitter is penalised).

    R (Nc,3,3) t (Nc,3) X (Np,3)  numpy float
    cam_idx, pt_idx (No,) int      observation -> camera / point
    xy (No,2) observed pixel coords
    intr = [f, k1, k2, cx, cy]
    Returns dict with refined R, t, X, intr and per-observation errors.
    """
    if device is None:
        device, dtype, _ = pick_device(True)
    STATS["calls"] += 1
    Nc = R.shape[0]
    Np = X.shape[0]
    No = len(cam_idx)
    Rt = _t(R, device, dtype)
    tt = _t(t, device, dtype)
    Xt = _t(X, device, dtype)
    ci = _ti(cam_idx, device)
    pi = _ti(pt_idx, device)
    xyt = _t(xy, device, dtype)
    f, k1, k2, cx, cy = [float(a) for a in intr]
    zoom = cam_focal is not None
    if zoom:
        intr_free = (False, intr_free[1], intr_free[2])
        fcam = _t(cam_focal, device, dtype)
    intr_sel = [i for i in range(3) if intr_free[i]]
    ni = len(intr_sel)
    cols = [0, 1, 2] + ([] if fix_translation else [3, 4, 5]) + ([6] if zoom else [])
    dc = len(cols)
    cols_t = _ti(np.array(cols), device)

    if cam_fixed is None:
        cam_fixed = np.zeros(Nc, bool)
    cam_fixed = np.asarray(cam_fixed, bool)
    cfree = np.full(Nc, -1, np.int64)
    cfree[~cam_fixed] = np.arange(int((~cam_fixed).sum()))
    Ncf = int((~cam_fixed).sum())
    oc_full = _ti(cfree, device)[ci]
    mc = (oc_full >= 0).to(dtype)
    oc = oc_full.clamp(min=0)
    nY = Ncf * dc + ni

    # per free-camera parameter mask; used to remove the scale gauge freedom
    pmask = torch.ones(max(Ncf, 1), dc, dtype=dtype, device=device)
    if fix_scale and not fix_translation and Ncf > 0 and cam_fixed.any():
        # pin the largest translation component of the free camera that is
        # farthest from the fixed reference -> removes scale ambiguity
        Cfix = -(R[cam_fixed][0].T @ t[cam_fixed][0])
        free_ids_np = np.nonzero(~cam_fixed)[0]
        C = -np.einsum("nji,nj->ni", R[free_ids_np], t[free_ids_np])
        dist = np.linalg.norm(C - Cfix, axis=1)
        j = int(np.argmax(dist))
        if dist[j] > 1e-9:
            comp = int(np.argmax(np.abs(t[free_ids_np[j]] - t[cam_fixed][0])))
            pmask[j, 3 + comp] = 0.0

    def evaluate(Rt_, tt_, Xt_, f_, k1_, k2_, need_jac, fcam_=None):
        fo = fcam_[ci] if fcam_ is not None else f_
        out = _project(Rt_[ci], tt_[ci], Xt_[pi], xyt, fo, k1_, k2_, cx, cy, need_jac)
        if need_jac:
            res_, valid_, Jc_, Jx_, Ji_ = out
            Jc_ = torch.cat([Jc_, Ji_[..., 0:1]], -1)[..., cols_t]
            return res_, valid_, Jc_, Jx_, Ji_
        return out

    # --- smoothness prior on per-camera focal (second differences in time)
    prior = None
    if zoom and Nc >= 3 and focal_smooth > 0:
        order = np.argsort(np.asarray(cam_time if cam_time is not None else np.arange(Nc), float))
        tm = np.asarray(cam_time if cam_time is not None else np.arange(Nc), float)[order]
        a_, b_, c_ = order[:-2], order[1:-1], order[2:]
        ta, tb, tc = tm[:-2], tm[1:-1], tm[2:]
        span = np.maximum(tc - ta, 1e-9)
        coef = np.stack([-(tc - tb) / span, np.ones_like(span), -(tb - ta) / span], 1)
        obs_per_cam = No / max(Nc, 1)
        W = focal_smooth * math.sqrt(max(obs_per_cam, 1.0)) / max(float(np.median(cam_focal)), 1e-9)
        idx3 = np.stack([a_, b_, c_], 1)
        prior = {
            "idx": _ti(idx3, device),                       # camera ids
            "fidx": _ti(cfree[idx3], device),               # free ids (-1 fixed)
            "coef": _t(coef * W, device, dtype),
        }
        prior["mask"] = (prior["fidx"] >= 0).to(dtype)
        prior["fidx_c"] = prior["fidx"].clamp(min=0)

    def prior_res(fc_):
        if prior is None:
            return None
        return (prior["coef"] * fc_[prior["idx"]]).sum(1)

    def prior_cost(fc_):
        r = prior_res(fc_)
        return 0.0 if r is None else float((r * r).sum())

    res, valid, Jc, Jx, Ji = evaluate(Rt, tt, Xt, f, k1, k2, True, fcam if zoom else None)
    e, w, cost_o = _robust(res, valid, huber)
    cost = float(cost_o.sum()) + (prior_cost(fcam) if zoom else 0.0)
    initial_rms = float(torch.sqrt((e[valid] ** 2).mean())) if bool(valid.any()) else float("nan")
    lam = 1e-4
    it = 0
    t0 = time.time()
    n_accept = 0
    for it in range(max_iters):
        if should_stop is not None and should_stop():
            break
        STATS["lm"] += 1
        Jc = Jc * mc[:, None, None] * pmask[oc][:, None, :]
        Jis = Ji[..., intr_sel] if ni else None
        wJc = Jc * w[:, None, None]
        wJx = Jx * w[:, None, None]
        Hcc = torch.zeros(Ncf, dc, dc, dtype=dtype, device=device)
        Hcc.index_add_(0, oc, wJc.transpose(1, 2) @ Jc)
        bc = torch.zeros(Ncf, dc, dtype=dtype, device=device)
        bc.index_add_(0, oc, -_bmtv(wJc, res))
        Hpp = torch.zeros(Np, 3, 3, dtype=dtype, device=device)
        Hpp.index_add_(0, pi, wJx.transpose(1, 2) @ Jx)
        bp = torch.zeros(Np, 3, dtype=dtype, device=device)
        bp.index_add_(0, pi, -_bmtv(wJx, res))
        Hcp_o = wJc.transpose(1, 2) @ Jx  # (No,dc,3)
        if ni:
            wJi = Jis * w[:, None, None]
            Hci = torch.zeros(Ncf, dc, ni, dtype=dtype, device=device)
            Hci.index_add_(0, oc, wJc.transpose(1, 2) @ Jis)
            Hii = (wJi.transpose(1, 2) @ Jis).sum(0)
            bi = -_bmtv(wJi, res).sum(0)
            Hip_o = wJi.transpose(1, 2) @ Jx  # (No,ni,3)
        if prior is not None:
            pr = prior_res(fcam)
            pj = prior["coef"] * prior["mask"]                      # d r / d f (free only)
            bfoc = torch.zeros(Ncf, dtype=dtype, device=device)
            bfoc.index_add_(0, prior["fidx_c"].reshape(-1), -(pj * pr[:, None]).reshape(-1))
            bc[:, -1] += bfoc
            pdiag = torch.zeros(Ncf, dtype=dtype, device=device)
            pdiag.index_add_(0, prior["fidx_c"].reshape(-1), (pj * pj).reshape(-1))

            def prior_mv(phi):
                tv = (pj * phi[prior["fidx_c"]]).sum(1)
                out = torch.zeros_like(phi)
                out.index_add_(0, prior["fidx_c"].reshape(-1), (pj * tv[:, None]).reshape(-1))
                return out
        diag_c = torch.diagonal(Hcc, dim1=-2, dim2=-1)
        diag_p = torch.diagonal(Hpp, dim1=-2, dim2=-1)
        floor_c = diag_c.clamp(min=1e-12) * 1e-9 + 1e-12 if Ncf else None
        floor_p = diag_p.clamp(min=1e-12) * 1e-9 + 1e-12
        if ni:
            diag_i = torch.diagonal(Hii)
            floor_i = diag_i.clamp(min=1e-12) * 1e-9 + 1e-12

        accepted = False
        for _try in range(10):
            # --- damped blocks
            eye3 = torch.eye(3, dtype=dtype, device=device)
            Hpp_d = Hpp + torch.diag_embed(lam * diag_p + floor_p) + eye3 * 0
            Hpp_inv = _safe_inv(Hpp_d)
            if Ncf:
                Hcc_d = Hcc + torch.diag_embed(lam * diag_c + floor_c)
            if ni:
                Hii_d = Hii + torch.diag(lam * diag_i + floor_i)

            if nY > 0:
                # reduced rhs
                tp = _bmv(Hpp_inv, bp)
                tpo = tp[pi]
                rc = bc.clone()
                rc.index_add_(0, oc, -_bmv(Hcp_o, tpo))
                if ni:
                    ri = bi - _bmv(Hip_o, tpo).sum(0)
                    rhs = torch.cat([rc.reshape(-1), ri])
                else:
                    rhs = rc.reshape(-1)

                def S_mv(vec):
                    vc = vec[: Ncf * dc].reshape(Ncf, dc)
                    out_c = _bmv(Hcc_d, vc)
                    if prior is not None:
                        out_c = out_c.clone()
                        out_c[:, -1] += prior_mv(vc[:, -1])
                    contrib = _bmtv(Hcp_o, vc[oc])
                    if ni:
                        vi = vec[Ncf * dc:]
                        out_c = out_c + _bmv(Hci, vi.expand(Ncf, ni))
                        out_i = Hii_d @ vi + (Hci.transpose(1, 2) @ vc.unsqueeze(-1)).squeeze(-1).sum(0)
                        contrib = contrib + _bmtv(Hip_o, vi.expand(No, ni))
                    wp = torch.zeros(Np, 3, dtype=dtype, device=device)
                    wp.index_add_(0, pi, contrib)
                    qo = _bmv(Hpp_inv, wp)[pi]
                    out_c = out_c.index_add(0, oc, -_bmv(Hcp_o, qo))
                    if ni:
                        out_i = out_i - _bmv(Hip_o, qo).sum(0)
                        return torch.cat([out_c.reshape(-1), out_i])
                    return out_c.reshape(-1)

                # block-Jacobi preconditioner on the Schur complement
                Mc = Hcc_d.clone()
                if prior is not None:
                    Mc[:, -1, -1] += pdiag
                Mc.index_add_(0, oc, -(Hcp_o @ Hpp_inv[pi] @ Hcp_o.transpose(1, 2)))
                Mc_inv = _safe_inv(Mc)
                if ni:
                    Gp = torch.zeros(Np, ni, 3, dtype=dtype, device=device)
                    Gp.index_add_(0, pi, Hip_o)
                    Mi = Hii_d - (Gp @ Hpp_inv @ Gp.transpose(1, 2)).sum(0)
                    Mi_inv = _safe_inv(Mi)

                def precond(vec):
                    vc = vec[: Ncf * dc].reshape(Ncf, dc)
                    oc_ = _bmv(Mc_inv, vc).reshape(-1)
                    if ni:
                        return torch.cat([oc_, Mi_inv @ vec[Ncf * dc:]])
                    return oc_

                x = torch.zeros_like(rhs)
                r = rhs.clone()
                zv = precond(r)
                p = zv.clone()
                rz = torch.dot(r, zv)
                bnorm = torch.linalg.norm(rhs).clamp(min=1e-30)
                _k = 0
                for _k in range(pcg_iters):
                    Ap = S_mv(p)
                    pAp = torch.dot(p, Ap)
                    if float(pAp) <= 0:
                        if _DEBUG: print("   pcg: non-positive curvature at", _k)
                        break
                    alpha = rz / pAp
                    x = x + alpha * p
                    r = r - alpha * Ap
                    if float(torch.linalg.norm(r) / bnorm) < pcg_tol:
                        break
                    zv = precond(r)
                    rz_new = torch.dot(r, zv)
                    p = zv + (rz_new / rz) * p
                    rz = rz_new
                if _DEBUG:
                    print("   pcg iters", _k + 1, "relres %.2e" % float(torch.linalg.norm(r) / bnorm))
                    if _DEBUG == 2:
                        _dbg["S_mv"] = S_mv; _dbg["rhs"] = rhs; _dbg["x"] = x; _dbg["n"] = nY
                STATS["pcg"] += _k + 1
                dcam = x[: Ncf * dc].reshape(Ncf, dc)
                di = x[Ncf * dc:] if ni else None
                back = bp.clone()
                bo = _bmtv(Hcp_o, dcam[oc])
                if ni:
                    bo = bo + _bmtv(Hip_o, di.expand(No, ni))
                back.index_add_(0, pi, -bo)
                dX = _bmv(Hpp_inv, back)
            else:
                dcam = None
                di = None
                dX = _bmv(Hpp_inv, bp)

            STATS["tries"] += 1
            # --- apply candidate update
            Rn, tn = Rt, tt
            fcn = fcam if zoom else None
            if Ncf:
                full = torch.zeros(Nc, 7, dtype=dtype, device=device)
                free_ids = _ti(np.nonzero(~cam_fixed)[0], device)
                full[free_ids[:, None], cols_t[None, :]] = dcam
                Rn = so3_exp(full[:, :3]) @ Rt
                tn = tt + full[:, 3:6]
                if zoom:
                    fcn = fcam + full[:, 6]
                    if bool((fcn <= 1e-3 * fcam).any()):
                        lam *= 10.0
                        continue
            Xn = Xt + dX
            fn, k1n, k2n = f, k1, k2
            if ni:
                vals = [f, k1, k2]
                for j, s in enumerate(intr_sel):
                    vals[s] = vals[s] + float(di[j])
                fn, k1n, k2n = vals
                if fn <= 1e-3 or abs(k1n) > 2.0 or abs(k2n) > 2.0:
                    lam *= 10.0
                    continue
            res_n, valid_n, _, _, _ = evaluate(Rn, tn, Xn, fn, k1n, k2n, False, fcn)
            _, _, cost_on = _robust(res_n, valid_n, huber)
            cost_n = float(cost_on.sum()) + (prior_cost(fcn) if zoom else 0.0)
            if _DEBUG:
                print("it", it, "try", _try, "lam %.2e"%lam, "cost %.6e -> %.6e"%(cost, cost_n), "pcg", (_k+1) if nY>0 else 0, "f %.1f"%fn)
            if math.isfinite(cost_n) and cost_n < cost:
                rel = (cost - cost_n) / max(cost, 1e-30)
                Rt, tt, Xt, f, k1, k2 = Rn, tn, Xn, fn, k1n, k2n
                if zoom:
                    fcam = fcn
                cost = cost_n
                lam = max(lam / 3.0, 1e-9)
                accepted = True
                n_accept += 1
                break
            lam *= 4.0
            if lam > 1e8:
                break
        if not accepted:
            break
        res, valid, Jc, Jx, Ji = evaluate(Rt, tt, Xt, f, k1, k2, True, fcam if zoom else None)
        e, w, cost_o = _robust(res, valid, huber)
        if rel < 1e-7:
            break

    res, valid, _, _, _ = evaluate(Rt, tt, Xt, f, k1, k2, False, fcam if zoom else None)
    e = torch.linalg.norm(res, dim=-1)
    e = torch.where(valid, e, torch.full_like(e, 1e9))
    ev = e[valid]
    final_rms = float(torch.sqrt((ev ** 2).mean())) if ev.numel() else float("nan")
    return {
        "R": Rt.cpu().numpy(),
        "t": tt.cpu().numpy(),
        "X": Xt.cpu().numpy(),
        "intr": np.array([f, k1, k2, cx, cy]),
        "focal_cam": fcam.cpu().numpy() if zoom else None,
        "err": e.cpu().numpy(),
        "rms0": initial_rms,
        "rms": final_rms,
        "iters": it + 1,
        "accepted": n_accept,
        "time": time.time() - t0,
    }


# --------------------------------------------------------------------------
# motion-only (pose) refinement, every camera independent -> fully batched
# --------------------------------------------------------------------------

def refine_poses(
    R, t, Xo, cam_idx, xy, intr, n_cams,
    fix_translation=False, huber=2.0, iters=15, device=None, dtype=None, f_cam=None,
):
    """Refine many camera poses at once against fixed 3D points.
    f_cam (n_cams,) optionally gives every camera its own (fixed) focal.

    Xo (No,3) are the 3D points per observation, cam_idx maps obs->camera.
    Each camera has its own LM damping so they converge independently.
    """
    if device is None:
        device, dtype, _ = pick_device(True)
    Rt = _t(R, device, dtype)
    tt = _t(t, device, dtype)
    Xt = _t(Xo, device, dtype)
    ci = _ti(cam_idx, device)
    xyt = _t(xy, device, dtype)
    f, k1, k2, cx, cy = [float(a) for a in intr]
    if f_cam is not None:
        f = _t(f_cam, device, dtype)[ci]
    dc = 3 if fix_translation else 6
    Nc = n_cams
    lam = torch.full((Nc,), 1e-3, dtype=dtype, device=device)

    def cam_cost(Rt_, tt_):
        res, valid, _, _, _ = _project(Rt_[ci], tt_[ci], Xt, xyt, f, k1, k2, cx, cy, False)
        _, _, c = _robust(res, valid, huber)
        out = torch.zeros(Nc, dtype=dtype, device=device)
        out.index_add_(0, ci, c)
        return out

    for _ in range(iters):
        res, valid, Jc, _, _ = _project(Rt[ci], tt[ci], Xt, xyt, f, k1, k2, cx, cy, True)
        e, w, c = _robust(res, valid, huber)
        cost = torch.zeros(Nc, dtype=dtype, device=device).index_add_(0, ci, c)
        Jc = Jc[..., :dc]
        wJ = Jc * w[:, None, None]
        H = torch.zeros(Nc, dc, dc, dtype=dtype, device=device).index_add_(0, ci, wJ.transpose(1, 2) @ Jc)
        b = torch.zeros(Nc, dc, dtype=dtype, device=device).index_add_(0, ci, -_bmtv(wJ, res))
        dg = torch.diagonal(H, dim1=-2, dim2=-1)
        improved_any = False
        for _try in range(4):
            Hd = H + torch.diag_embed(lam[:, None] * dg + 1e-9 * (dg.mean(-1, keepdim=True) + 1e-12))
            delta = _bmv(_safe_inv(Hd), b)
            full = torch.zeros(Nc, 6, dtype=dtype, device=device)
            full[:, :dc] = delta
            Rn = so3_exp(full[:, :3]) @ Rt
            tn = tt + full[:, 3:]
            cn = cam_cost(Rn, tn)
            better = cn < cost
            if bool(better.any()):
                improved_any = True
            bm = better[:, None, None].to(dtype)
            Rt = bm * Rn + (1 - bm) * Rt
            tt = better[:, None].to(dtype) * tn + (1 - better[:, None].to(dtype)) * tt
            cost = torch.where(better, cn, cost)
            lam = torch.where(better, (lam / 3.0).clamp(min=1e-9), lam * 5.0)
            if bool(better.all()):
                break
        if not improved_any:
            break
    res, valid, _, _, _ = _project(Rt[ci], tt[ci], Xt, xyt, f, k1, k2, cx, cy, False)
    e = torch.linalg.norm(res, dim=-1)
    e = torch.where(valid, e, torch.full_like(e, 1e9))
    return Rt.cpu().numpy(), tt.cpu().numpy(), e.cpu().numpy()
