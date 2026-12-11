"""Fuse per-frame camera rotation estimates with a gyro fixed to the object, or (--mount fa) a gyro on the
forearm that sees only part of the turn.

  .venv-sim/bin/python track/fuse.py --scan sim/out/demo_scan \
      --camera_pred track/out/demo_scan/vggt_object_white/pred.json

Writes two pred.json files next to the camera one (same format, scored the same way by score.py):
  fused[...]      robust rotation averaging of camera + gyro, with a per-frame failure flag
  gyro_obj[...]   gyro only (mount rotation from the hand-eye step, bias from rest samples)
With --mount fa: fused_forearm_partial[...] (folder fused_fa__<camera tag>) and gyro_fa_scaled[...].

Steps
1. Gyro increments between frame times: rates linearly interpolated, midpoint rule, exponential map.
   Bias: mean of the rest samples (if the recording has any), then refined jointly in step 3 under a
   Gaussian prior and a hard bound.
2. Mount rotation Y (gyro frame -> camera frame at frame 0), from the data: for every frame pair (i, j)
   the camera says A_ij = Z_i^T Z_j and the gyro says B_ij = G_0i^T G_0j, with A_ij = Y B_ij Y^T
   (rotation-only hand-eye, AX = XB). Solved inside RANSAC over pairs, then refit on the inliers.
   If every gyro increment turns about one axis, Y is only fixed up to a twist about that axis; this is
   detected and the twist is set to zero (see README for why that does not change the prediction).
3. Robust rotation averaging, IRLS on SO(3). Unknowns: X_k (object rotation since frame 0, camera frame,
   X_0 = I is the gauge), gyro bias b, and a small correction to Y. Measurements: camera X_k ~ Z_k
   (Cauchy loss), gyro X_{k+1} ~ X_k Y Delta_k(b) Y^T (Cauchy loss with a tighter scale), priors on b and Y.
4. Failure detector: per frame, the angle between the camera estimate Z_k and the gyro-only prediction
   Y G_0k(b) Y^T (final Y and b); flagged when above --flag_deg. The whole scan is flagged when any frame
   is, or when the hand-eye solution is unsupported (fewer than 3 frames) or ambiguous (a clearly different
   mount rotation explains as many frame pairs); then the gyro cannot be aligned to the camera with any
   confidence, and the gyro-only and fused outputs are not reliable either.

Forearm gyro (--mount fa, partial prior). A watch on the wrist turns with the forearm; the rest of the
object's turn happens in the wrist joint, so its rotation informs the object's but does not equal it.
Model: object increment ~ forearm increment with its rotation vector divided by the share f of the turn the
forearm sees. Step 2 fits f together with Y (each RANSAC hypothesis, then least squares on the inlier pairs,
i.e. on frames where camera and gyro agree under the model), step 3 uses the scaled increments with f held
fixed and a looser weight: sigma = rel x each scaled increment's own angle (at least 0.25 deg), Cauchy scale
3 sigma, where rel is how much the share differs between the two halves of the scan (f refit on the inlier
pairs inside each half; rel = |f_first - f_second| / f, at least 0.05, 0.2 when a half has no inlier pair).
A steady share gives a tight prior; a drifting share loosens it so the camera carries the angle. Step 4
compares each camera frame with the fused estimate instead of the gyro chain from frame 0, which drifts
whenever the share changes.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


# ----------------------------------------------------------------------------- gyro bias at rest
def rest_bias(t, w, win=10, k_noise=2.0, bias_max_dps=5.0, noise_dps=None, min_samples=10):
    """Mean rate over samples where the gyro is at rest. A window of `win` samples is at rest when the norm
    of its per-axis std is below k_noise * floor and its mean rate is below bias_max_dps. The floor is
    sqrt(3) * noise_dps if given, else the 5th percentile of window std norms (self-calibrating: the
    quietest windows are the rest windows when there are any; moving windows fail the mean-rate test).
    Returns (bias or None, rest mask, floor rad/s)."""
    n = len(t)
    if n < win:
        return None, np.zeros(n, bool), None
    seg = np.lib.stride_tricks.sliding_window_view(w, win, axis=0)  # (n-win+1, 3, win)
    sd, mu = np.linalg.norm(seg.std(-1), axis=1), seg.mean(-1)
    floor = np.sqrt(3) * np.radians(noise_dps) if noise_dps else max(np.percentile(sd, 5), 1e-6)
    ok = (sd < k_noise * floor) & (np.linalg.norm(mu, axis=1) < np.radians(bias_max_dps))
    rest = np.zeros(n, bool)
    for i in np.nonzero(ok)[0]:
        rest[i:i + win] = True
    if rest.sum() < min_samples:
        return None, rest, floor
    return w[rest].mean(0), rest, floor


def scaled_increments(t, w, ft, b, share=1.0):
    """Gyro increments between frames; for a forearm gyro (share < 1) each increment's rotation vector is
    divided by the share, the partial-prior guess of the object's own increment."""
    D = C.gyro_increments(t, w, ft, b)
    return D if share == 1.0 else C.exp(C.log(D) / share)


def bias_jacobians(t, w, ft, b, eps=1e-5, share=1.0):
    """J_k with Delta_k(b + d) ~= Delta_k(b) exp(J_k d), by finite differences."""
    D0 = scaled_increments(t, w, ft, b, share)
    J = np.zeros((len(D0), 3, 3))
    for m in range(3):
        db = np.zeros(3)
        db[m] = eps
        Dm = scaled_increments(t, w, ft, b + db, share)
        J[:, :, m] = C.log(np.swapaxes(D0, 1, 2) @ Dm) / eps
    return D0, J


# ----------------------------------------------------------------------------- hand-eye (rotation only)
def kabsch(a, b, wts=None):
    """Rotation Y minimising sum w ||a_i - Y b_i||^2."""
    wts = np.ones(len(a)) if wts is None else wts
    H = (b * wts[:, None]).T @ a
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def principal_axis(v, wts=None):
    wts = np.ones(len(v)) if wts is None else wts
    S = (v * wts[:, None]).T @ v
    ev, E = np.linalg.eigh(S)
    return E[:, -1], ev[::-1]


def fit_mount(a, b, degenerate):
    if not degenerate:
        return kabsch(a, b)
    n_g, _ = principal_axis(b)
    n_c, _ = principal_axis(a)
    if np.sum((a @ n_c) * (b @ n_g)) < 0:
        n_c = -n_c
    return C.rot_between(n_g, n_c)


def pair_residual_deg(A, B, Y):
    return C.angle_deg(np.swapaxes(A, 1, 2) @ (Y @ B @ Y.T))


def fit_share(a, b, Y):
    """Share f of the object's turn that a forearm gyro sees, from Y b ~ f a over frame pairs (a: camera,
    b: gyro rotation vectors). The camera carries the noise, so a is regressed on Y b: 1/f = sum a.Yb / sum |Yb|^2."""
    yb = b @ Y.T
    num = float(np.sum(a * yb))
    return float(np.sum(yb * yb) / num) if num > 0 else np.nan


def hand_eye_ransac(Z, G, valid, thresh_deg=8.0, min_angle_deg=3.0, max_angle_deg=160.0,
                    degenerate_ratio=0.05, n_hyp=2000, min_axis_sep_deg=15.0, seed=0, fit_share_=False,
                    share_bounds=(0.05, 1.5), n_hyp_single=300):
    """Z[k]: camera R_rel (anchored at frame 0); G[k]: gyro body rotation since frame 0.
    Returns dict with Y, degenerate, inlier pairs, diagnostics. fit_share_=True (forearm gyro): the model is
    A_ij = Y exp(b_ij / f) Y^T with the share f fitted with Y in every hypothesis and refit on inlier pairs."""
    N = len(Z)
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N) if valid[i] and valid[j]]
    A = np.array([Z[i].T @ Z[j] for i, j in pairs])
    B = np.array([G[i].T @ G[j] for i, j in pairs])
    a, b = C.log(A), C.log(B)
    gang = np.degrees(np.linalg.norm(b, axis=1))
    use = (gang >= min_angle_deg) & (gang <= max_angle_deg)
    if use.sum() < 1:
        raise RuntimeError("hand-eye: no frame pair with a usable gyro rotation angle")
    idx = np.nonzero(use)[0]
    _, ev = principal_axis(b[idx])
    ratio = float(np.sqrt(max(ev[1], 0) / ev[0]))
    degenerate = ratio < degenerate_ratio
    rng = np.random.default_rng(seed)
    if degenerate:  # one pair per hypothesis; long clips: a random subset (8-frame scans have <= 28 pairs)
        hyps = [(p,) for p in (idx if len(idx) <= n_hyp_single else rng.choice(idx, n_hyp_single, replace=False))]
    else:
        bu = b[idx] / np.linalg.norm(b[idx], axis=1, keepdims=True)
        cand = [(idx[p], idx[q]) for p in range(len(idx)) for q in range(p + 1, len(idx))
                if np.degrees(np.arccos(np.clip(abs(bu[p] @ bu[q]), -1, 1))) > min_axis_sep_deg]
        if not cand:
            degenerate = True
            hyps = [(p,) for p in idx]
        else:
            hyps = cand if len(cand) <= n_hyp else [cand[i] for i in rng.choice(len(cand), n_hyp, replace=False)]
    Bs = lambda f, sel: B[sel] if f == 1.0 else C.exp(b[sel] / f)  # gyro pair rotation, object scale
    best, scored = None, []
    for h in hyps:
        h = list(h)
        Y = fit_mount(a[h], b[h], degenerate)
        f = fit_share(a[h], b[h], Y) if fit_share_ else 1.0
        if not share_bounds[0] <= f <= share_bounds[1]:
            continue
        res = pair_residual_deg(A[idx], Bs(f, idx), Y)
        inl = res < thresh_deg
        key = (int(inl.sum()), -float(np.sum(np.minimum(res, thresh_deg))))
        scored.append((key[0], Y))
        if best is None or key > best[0]:
            best = (key, Y, f)
    if best is None:
        raise RuntimeError("hand-eye: no hypothesis gave a share inside the bounds")
    Y, f = best[1], best[2]
    for _ in range(3):  # refit on inliers, re-select
        res = pair_residual_deg(A[idx], Bs(f, idx), Y)
        inl = idx[res < thresh_deg]
        if fit_share_:  # linear fits only on pairs whose object angle stays below max_angle (no wrap-around)
            inl = inl[np.degrees(np.linalg.norm(b[inl], axis=1)) / f <= max_angle_deg]
        if len(inl) == 0:
            break
        Y = fit_mount(a[inl], b[inl], degenerate)
        if fit_share_:
            f_new = fit_share(a[inl], b[inl], Y)
            f = f_new if share_bounds[0] <= f_new <= share_bounds[1] else f
    res_all = pair_residual_deg(A, Bs(f, slice(None)), Y)
    inlier = (res_all < thresh_deg) & use
    halves = None
    if fit_share_:  # share refit on the inlier pairs inside each half of the scan: does it drift?
        h, ok = N // 2, inlier & (np.degrees(np.linalg.norm(b, axis=1)) / f <= max_angle_deg)
        sel = [np.array([ok[p] and (j < h if first else i >= h) for p, (i, j) in enumerate(pairs)], bool)
               for first in (True, False)]
        halves = [float(fit_share(a[m], b[m], Y)) if m.any() else None for m in sel]
    per_frame = []
    for k in range(N):
        mine = [p for p, (i, j) in enumerate(pairs) if (i == k or j == k) and use[p]]
        per_frame.append(float(np.mean(inlier[mine])) if mine else None)
    n_g, _ = principal_axis(b[idx])
    inlier_frames = sorted({f for p in np.nonzero(inlier)[0] for f in pairs[p]})
    # ambiguity: a clearly different mount rotation (turn axis mapped > 30 deg away when one-axis, else
    # > 30 deg apart) explaining as many pairs. Example: at a 90-degree turn, a 180-degree symmetric flip
    # looks exactly like the same turn the other way round.
    differ = (lambda Yh: np.degrees(np.arccos(np.clip((Yh @ n_g) @ (Y @ n_g), -1, 1))) > 30) if degenerate \
        else (lambda Yh: float(C.angle_between_deg(Yh, Y)) > 30)
    rival = max([c for c, Yh in scored if differ(Yh)], default=0)
    ambiguous = rival >= int(inlier.sum())
    return {"Y": Y, "share": float(f), "share_halves": halves, "degenerate": bool(degenerate), "axis_ratio": ratio,
            "free_axis_gyro": n_g.tolist() if degenerate else None,
            "free_axis_cam": (Y @ n_g).tolist() if degenerate else None,
            "n_pairs_used": int(use.sum()), "n_inlier_pairs": int(inlier.sum()),
            "inlier_frames": inlier_frames, "rival_inlier_pairs": int(rival), "ambiguous": bool(ambiguous),
            # one consistent pair (two frames) cannot tell a good calibration from a coincidence
            "reliable": len(inlier_frames) >= 3 and not ambiguous,
            "pair_inlier_share_per_frame": per_frame, "n_hypotheses": len(hyps)}


# ----------------------------------------------------------------------------- robust rotation averaging
def cauchy_w(r, c):
    return 1.0 / (1.0 + (r / c) ** 2)


def fuse_irls(Z, cam_w, valid, t, w, ft, Y0, b0, *, sigma_cam_deg=2.0, c_cam_deg=3.0, sigma_gyro_deg=0.25,
              c_gyro_deg=2.0, sigma_bias_dps=0.5, bias_max_dps=5.0, refine_mount=True, sigma_mount_deg=10.0,
              max_iter=100, tol=1e-10, share=1.0, sigma_gyro_rel=None):
    """IRLS / Gauss-Newton on SO(3)^N x R^3 (x SO(3) for the mount). Returns dict. share < 1: forearm
    gyro, the gyro term uses the increments divided by the share (partial prior)."""
    N = len(ft)
    sc, cc = np.radians(sigma_cam_deg), np.radians(c_cam_deg)
    sg, cg = np.radians(sigma_gyro_deg), np.radians(c_gyro_deg)
    sb, bmax = np.radians(sigma_bias_dps), np.radians(bias_max_dps)
    sy = np.radians(sigma_mount_deg)
    b, Y = b0.copy(), Y0.copy()
    D, Jb = bias_jacobians(t, w, ft, b, share=share)
    X = np.einsum("ij,njk,lk->nil", Y, C.chain(D), Y)  # gyro-chain initialisation
    nx = 3 * (N - 1)
    nb = nx + 3
    nvar = nb + (3 if refine_mount else 0)
    it = 0
    for it in range(1, max_iter + 1):
        H = np.zeros((nvar, nvar))
        g = np.zeros(nvar)

        def add(blocks, r, wt):
            # blocks: list of (col offset, J 3x3)
            for oi, Ji in blocks:
                g[oi:oi + 3] += wt * Ji.T @ r
                for oj, Jj in blocks:
                    H[oi:oi + 3, oj:oj + 3] += wt * Ji.T @ Jj

        wc_k = np.zeros(N)
        for k in range(1, N):
            if not valid[k]:
                continue
            r = C.log(Z[k].T @ X[k])
            wc_k[k] = cam_w[k] / sc**2 * cauchy_w(np.linalg.norm(r), cc)
            add([(3 * (k - 1), C.jr_inv(r))], r, wc_k[k])
        wg_k = np.zeros(N - 1)
        sg_k = np.full(N - 1, sg)  # per interval; with sigma_gyro_rel: at least that share of the increment
        if sigma_gyro_rel:
            sg_k = np.maximum(sg, sigma_gyro_rel * np.linalg.norm(C.log(D), axis=1))
        for k in range(N - 1):
            Dc = Y @ D[k] @ Y.T
            M = X[k].T @ X[k + 1]
            E = Dc.T @ M
            r = C.log(E)
            Ji = C.jr_inv(r)
            wg_k[k] = 1 / sg_k[k]**2 * cauchy_w(np.linalg.norm(r), cg * sg_k[k] / sg)
            blocks = [(3 * k, Ji)]  # column of X_{k+1} is 3*k (X_1 sits at 0)
            if k >= 1:
                blocks.append((3 * (k - 1), -Ji @ M.T))
            blocks.append((nx, -Ji @ E.T @ Y @ Jb[k]))
            if refine_mount:
                blocks.append((nb, -Ji @ E.T @ Y @ (D[k].T - np.eye(3))))
            add(blocks, r, wg_k[k])
        add([(nx, np.eye(3))], b - b0, 1 / sb**2)
        if refine_mount:
            rY = C.log(Y0.T @ Y)
            add([(nb, C.jr_inv(rY))], rY, 1 / sy**2)
        H += 1e-12 * np.eye(nvar)
        dx = -np.linalg.solve(H, g)
        for k in range(1, N):
            X[k] = X[k] @ C.exp(dx[3 * (k - 1):3 * k])
        b = b + dx[nx:nx + 3]
        nrm = np.linalg.norm(b)
        if nrm > bmax:
            b *= bmax / nrm
        if refine_mount:
            Y = Y @ C.exp(dx[nb:nb + 3])
        D, Jb = bias_jacobians(t, w, ft, b, share=share)
        if np.abs(dx).max() < tol:
            break
    res_cam = np.array([float(C.angle_between_deg(Z[k], X[k])) if valid[k] else np.nan for k in range(N)])
    return {"X": X, "bias": b, "Y": Y, "iterations": it, "cam_weight": wc_k * sc**2,
            "gyro_weight": wg_k * sg_k**2, "cam_residual_deg": res_cam,
            "bias_at_bound": bool(np.linalg.norm(b) >= bmax * (1 - 1e-9))}


def gyro_prediction(t, w, ft, Y, b, share=1.0):
    G = C.chain(scaled_increments(t, w, ft, b, share))
    return np.einsum("ij,njk,lk->nil", Y, G, Y)


# ----------------------------------------------------------------------------- driver
FOREARM_IRLS_DEFAULTS = {"sigma_gyro_deg": 0.25, "c_gyro_deg": 0.75}  # floor; Cauchy scale = 3 sigma
FOREARM_REL_MIN, FOREARM_REL_UNKNOWN = 0.05, 0.2


def run_fusion(scan_dir, camera_pred, *, mount="obj", out_dir=None, flag_deg=5.0, use_confidence=True,
               gyro_noise_dps=None, oracle_gyro=False, seed=0, write=True, share=None, gyro=None,
               gyro_source=None, **kw):
    """mount 'obj': the gyro turns with the object. mount 'fa': forearm gyro, partial prior: its increments
    divided by the share f of the turn it sees stand in for the object's increments, with a looser weight;
    f is fitted in the hand-eye step on pairs consistent with the camera unless `share` fixes it.
    gyro=(t, w) replaces gyro.csv (synthetic tests; say what it is in gyro_source)."""
    doc = C.read_pred(camera_pred)
    scan_id = doc["scan_id"]
    ft = C.read_frame_times(scan_dir)
    t, w = gyro if gyro is not None else C.read_gyro(scan_dir, mount)
    partial = mount == "fa"
    Zraw, conf = C.pred_rotations(doc)
    N = len(ft)
    if len(Zraw) != N:
        raise ValueError("camera pred and frame_times.csv disagree on frame count")
    valid = ~np.isnan(Zraw).reshape(N, -1).any(1)
    if not valid[0]:
        raise ValueError("camera estimate missing at frame 0; cannot anchor")
    Z = np.array([Zraw[k] @ Zraw[0].T if valid[k] else np.eye(3) for k in range(N)])
    if use_confidence and np.isfinite(conf[valid]).all() and valid.sum() > 1:
        cam_w = np.clip(conf / np.median(conf[valid]), 0.1, 10.0)
        cam_w[~valid] = 0
    else:
        cam_w = valid.astype(float)

    he_keys = ("thresh_deg", "min_angle_deg", "max_angle_deg", "degenerate_ratio", "n_hyp")
    he_kw = {k[3:]: v for k, v in kw.items() if k.startswith("he_") and k[3:] in he_keys}
    fu_kw = {k: v for k, v in kw.items() if not k.startswith("he_") and v is not None}
    bmax = fu_kw.get("bias_max_dps", 5.0)
    b_rest, rest_mask, floor = rest_bias(t, w, bias_max_dps=bmax, noise_dps=gyro_noise_dps)
    b0 = b_rest if b_rest is not None else np.zeros(3)
    if fu_kw.get("sigma_bias_dps") is None:  # auto: 3 standard errors of the rest mean, else a loose prior
        fu_kw["sigma_bias_dps"] = (2.0 if b_rest is None else
                                   max(0.05, 3 * np.degrees(floor / np.sqrt(3)) / np.sqrt(rest_mask.sum())))
    G0 = C.chain(C.gyro_increments(t, w, ft, b0))
    fit_sh = partial and share is None
    he = hand_eye_ransac(Z, G0, valid, seed=seed, fit_share_=fit_sh, **he_kw)
    f = he["share"] if fit_sh else (1.0 if share is None else float(share))
    if partial:  # looser gyro term: sigma = rel x the scaled increment's own angle (floor 0.25 deg), with rel the
        # relative gap between the shares fitted on the two halves of the scan (at least 5%; 20% if unknown)
        fh = he.get("share_halves") or [None, None]
        rel = (max(FOREARM_REL_MIN, abs(fh[0] - fh[1]) / f) if None not in fh and np.isfinite(fh).all()
               else FOREARM_REL_UNKNOWN)
        fu_kw = {**FOREARM_IRLS_DEFAULTS, "sigma_gyro_rel": rel, **fu_kw}
    fu = fuse_irls(Z, cam_w, valid, t, w, ft, he["Y"], b0, share=f, **fu_kw)
    P = gyro_prediction(t, w, ft, fu["Y"], fu["bias"], f)
    disagree = np.array([float(C.angle_between_deg(Z[k], P[k])) if valid[k] else np.nan for k in range(N)])
    if partial:  # a forearm chain from frame 0 drifts whenever the share changes: compare with the fused estimate
        disagree = np.array(fu["cam_residual_deg"], float)
    flags = disagree > flag_deg
    P_gyro_only = gyro_prediction(t, w, ft, he["Y"], b0, f)

    cam_tag = os.path.basename(os.path.dirname(os.path.abspath(camera_pred)))
    out_dir = out_dir or os.path.dirname(os.path.dirname(os.path.abspath(camera_pred)))
    cam_ref = {"method": doc["method"], "settings_hash": doc["settings_hash"],
               "pred_file": C.portable_path(camera_pred)}
    fset = {"camera": cam_ref, "gyro_mount": mount, "flag_deg": flag_deg, "use_confidence": use_confidence,
            "seed": seed, "hand_eye": he_kw, "irls": {k: v for k, v in fu_kw.items()},
            "gyro_noise_dps": gyro_noise_dps}
    if partial or share is not None:
        fset["share"] = "fitted in hand-eye" if fit_sh else f
    if gyro_source:
        fset["gyro_source"] = gyro_source
    deg = lambda v: np.degrees(v).tolist()
    meta = {"mount_Y_handeye": he["Y"], "mount_Y_fused": fu["Y"], "hand_eye": {k: v for k, v in he.items() if k != "Y"},
            "bias_rest_dps": None if b_rest is None else deg(b_rest), "n_rest_samples": int(rest_mask.sum()),
            "bias_fused_dps": deg(fu["bias"]), "bias_at_bound": fu["bias_at_bound"],
            "iterations": fu["iterations"], "gyro_weight": fu["gyro_weight"],
            "n_flagged": int(np.nansum(flags)), "handeye_reliable": he["reliable"],
            "scan_flagged": bool(np.nansum(flags) > 0 or not he["reliable"])}
    if partial or share is not None:
        meta.update(share_used=f, share_source="fitted on hand-eye inlier pairs" if fit_sh else "given",
                    share_halves=he.get("share_halves"), gyro_sigma_rel=fu_kw.get("sigma_gyro_rel"))
    extras = []
    for k in range(N):
        extras.append({"disagreement_deg": None if np.isnan(disagree[k]) else float(disagree[k]),
                       "flag": bool(flags[k]) if valid[k] else None,
                       "scan_flag": meta["scan_flagged"], "handeye_reliable": he["reliable"],
                       "cam_weight": float(fu["cam_weight"][k]),
                       "cam_residual_to_fused_deg": None if np.isnan(fu["cam_residual_deg"][k])
                       else float(fu["cam_residual_deg"][k]),
                       "handeye_pair_inlier_share": he["pair_inlier_share_per_frame"][k]})
        if partial or share is not None:
            extras[-1]["share_used"] = f
    out = {"fused": None, "gyro": None, "gyro_oracle": None, "flags": flags, "disagreement_deg": disagree,
           "meta": meta}
    fused_method = f"fused[{doc['method']}]"
    gyro_method = f"gyro_{mount}[mount from hand-eye on {doc['method']}]"
    fused_dir = "fused"
    if partial:
        fused_method = f"fused_forearm_partial[{doc['method']}]"
        gyro_method = f"gyro_fa_scaled[mount and share from hand-eye on {doc['method']}]"
        fused_dir = "fused_fa"
    if write:
        out["fused"] = C.write_pred(os.path.join(out_dir, f"{fused_dir}__{cam_tag}", "pred.json"), scan_dir=scan_dir,
                                    scan_id=scan_id, method=fused_method, settings=fset, R_rel_cam=list(fu["X"]),
                                    extras=extras, meta=meta)
        gset = {"camera_for_mount": cam_ref, "gyro_mount": mount, "bias": "rest samples" if b_rest is not None
                else "none (no rest samples)", "hand_eye": he_kw, "seed": seed, "gyro_noise_dps": gyro_noise_dps}
        gset.update({k: fset[k] for k in ("share", "gyro_source") if k in fset})
        out["gyro"] = C.write_pred(os.path.join(out_dir, f"gyro_{mount}__{cam_tag}", "pred.json"),
                                   scan_dir=scan_dir, scan_id=scan_id, method=gyro_method, settings=gset,
                                   R_rel_cam=list(P_gyro_only),
                                   meta={"mount_Y": he["Y"], "bias_rest_dps": meta["bias_rest_dps"], "share": f})
        if oracle_gyro:  # uses ground truth: mount orientation at frame 0 from gt.json
            gt = C.load_gt(scan_dir)
            key = "T_cam_obj" if mount == "obj" else "T_cam_forearm"
            Yt = np.array(gt["frames"][0][key])[:3, :3]
            f_true = 1.0 - gt["config"]["wrist_share"] if partial else 1.0  # the sim's share is constant
            Po = gyro_prediction(t, w, ft, Yt, b0, f_true)
            oset = {"gyro_mount": mount, "mount": "gt.json frames[0]." + key, "bias": gset["bias"],
                    "gyro_noise_dps": gyro_noise_dps}
            if partial:
                oset["share"] = "1 - gt.json config.wrist_share"
            out["gyro_oracle"] = C.write_pred(
                os.path.join(out_dir, f"gyro_{mount}_oracle_mount", "pred.json"), scan_dir=scan_dir,
                scan_id=scan_id, method=f"gyro_{mount}[oracle mount{' and share' if partial else ''} from gt.json]",
                settings=oset, R_rel_cam=list(Po))
    out.update({"X": fu["X"], "P_gyro_only": P_gyro_only, "hand_eye": he, "irls": fu})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", required=True)
    p.add_argument("--camera_pred", required=True, help="pred.json of the camera-only method")
    p.add_argument("--mount", default="obj", choices=["obj", "fa"], help="gyro columns to use")
    p.add_argument("--out_dir", default=None, help="default: the scan's output folder (parent of the camera "
                                                   "method's folder)")
    p.add_argument("--flag_deg", type=float, default=5.0, help="failure-detector threshold (deg)")
    p.add_argument("--no_confidence", action="store_true", help="ignore per-frame camera confidence")
    p.add_argument("--gyro_noise_dps", type=float, default=None,
                   help="gyro white-noise std per sample for rest detection (default: self-calibrated)")
    p.add_argument("--sigma_cam_deg", type=float, default=2.0)
    p.add_argument("--c_cam_deg", type=float, default=3.0, help="Cauchy scale, camera term")
    p.add_argument("--sigma_gyro_deg", type=float, default=None,
                   help="per frame interval (default 0.25; 1.0 for the forearm gyro)")
    p.add_argument("--c_gyro_deg", type=float, default=None,
                   help="Cauchy scale, gyro term (default 2.0; 3.0 for the forearm gyro)")
    p.add_argument("--share", type=float, default=None,
                   help="forearm gyro: share of the turn it sees (default: fitted in the hand-eye step)")
    p.add_argument("--sigma_bias_dps", type=float, default=None,
                   help="bias prior std around the rest estimate (default: 3 standard errors of the rest mean, "
                        "min 0.05; 2.0 when there are no rest samples)")
    p.add_argument("--bias_max_dps", type=float, default=5.0, help="hard bound on |bias|")
    p.add_argument("--no_refine_mount", action="store_true")
    p.add_argument("--sigma_mount_deg", type=float, default=10.0)
    p.add_argument("--he_thresh_deg", type=float, default=8.0, help="RANSAC inlier threshold (pair residual)")
    p.add_argument("--he_degenerate_ratio", type=float, default=0.05)
    p.add_argument("--oracle_gyro", action="store_true",
                   help="also write a gyro-only pred using the TRUE mount orientation from gt.json")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    out = run_fusion(a.scan, a.camera_pred, mount=a.mount, out_dir=a.out_dir, flag_deg=a.flag_deg,
                     use_confidence=not a.no_confidence, gyro_noise_dps=a.gyro_noise_dps,
                     oracle_gyro=a.oracle_gyro, seed=a.seed, share=a.share,
                     sigma_cam_deg=a.sigma_cam_deg, c_cam_deg=a.c_cam_deg, sigma_gyro_deg=a.sigma_gyro_deg,
                     c_gyro_deg=a.c_gyro_deg, sigma_bias_dps=a.sigma_bias_dps, bias_max_dps=a.bias_max_dps,
                     refine_mount=not a.no_refine_mount, sigma_mount_deg=a.sigma_mount_deg,
                     he_thresh_deg=a.he_thresh_deg, he_degenerate_ratio=a.he_degenerate_ratio)
    m = out["meta"]
    print(f"[fuse] hand-eye: degenerate={m['hand_eye']['degenerate']} (axis ratio {m['hand_eye']['axis_ratio']:.4f}), "
          f"inlier pairs {m['hand_eye']['n_inlier_pairs']}/{m['hand_eye']['n_pairs_used']}")
    print(f"[fuse] bias rest {m['bias_rest_dps']} dps ({m['n_rest_samples']} samples) -> fused {m['bias_fused_dps']} dps; "
          f"IRLS iterations {m['iterations']}")
    if "share_used" in m:
        print(f"[fuse] share of the turn seen by the gyro: {m['share_used']:.4f} ({m['share_source']})")
    print(f"[fuse] disagreement deg: {np.round(out['disagreement_deg'], 2).tolist()}  flagged {m['n_flagged']}; "
          f"hand-eye reliable {m['handeye_reliable']}; scan flagged {m['scan_flagged']}")
    for k in ("fused", "gyro", "gyro_oracle"):
        if out[k]:
            print(f"[fuse] wrote {out[k]}")
    return out


if __name__ == "__main__":
    main()
