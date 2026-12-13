"""Baseline E0b (ledger, added 2026-12-13 06:06 ET; lit/tick_017_object_prompt.md section 3, step 0): VGGT's own
training-free object readout on HOT3D dev. Runs inside the pilot's eval_stock job (evaluate.py --what ...,trackhead).

Per dev track (the 83 of track/results_g0b/roll_removed/_plan/angles.json), stock VGGT-1B on the full raw frames,
prepared exactly as E0's raw mode (track/run_vggt.prepare_scan, mode raw, VGGT "crop" preprocess, 518 px, 50 frames):
  1. 64 query points drawn without replacement (seed = crc32 of the track id) from the frame-0 ground-truth object mask
     at model-input resolution (pixel-index convention, as run_vggt.query_points).
  2. One aggregator pass; camera and depth heads, then the track head on the query points (in chunks of --chunk
     points if asked; same nesting of autocast as VGGT.forward). The point head is not run.
  3. Each tracked point is lifted into its own frame's camera coordinates with VGGT's depth (bilinear at the tracked
     pixel) and VGGT's predicted intrinsics: X = d K^-1 [x, y, 1] (VGGT's own unprojection convention).
  4. Frame k vs frame 0: points with vis > 0.2 and conf > 0.2 in frame k and a valid depth in both frames, RANSAC Kabsch
     (3-point samples, 200 draws, inlier if |R X0 + t - Xk| < 0.1 x the median distance of the frame-0 points from their
     median), refit on the inliers. R maps frame-0 camera coordinates to frame k: p_k = R p_0 + t, i.e. R_rel_cam
     (track/common.py). Fewer than 3 usable points or inliers -> identity (the no-rotation answer), flagged in extras.
pred.json (track-pred/1, R_rel_cam) + tracks.npz per track under <out>/hot3d_trackhead/<track>/; scored by
evaluate.summarise with the stored crop cameras V (as the crop runs) so the roll columns are in the same re-aimed camera.
"""
import json
import os
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "track")]
import common as C  # noqa: E402

N_QUERY, VIS_THR, CONF_THR = 64, 0.2, 0.2
ITERS, INLIER_FRAC, MIN_PTS = 200, 0.1, 3
SCANS = os.path.join(ROOT, "data", "hot3d_scans")
PLAN = os.path.join(ROOT, "track", "results_g0b", "roll_removed", "_plan", "angles.json")
WEIGHTS = os.path.join(ROOT, "weights", "VGGT-1B")
# ledger numbers on HOT3D dev (median rotation error, deg), shown beside this mode in the summary
REFERENCE = {"stock_raw_518": 36.2, "stock_crop_518": 27.1, "stock_crop_336": 23.2, "no_rotation": 34.6,
             "source": "research/loop/LEDGER.md (E0, SIZE 2026-12-12 01:41 ET, tick_017 section 3)"}


def sample_queries(lab0, track_id, n=N_QUERY):
    """n object pixels of the frame-0 label map (2 = object), seeded by the track id; (n, 2) as (x, y) indices."""
    ys, xs = np.nonzero(np.asarray(lab0) == 2)
    if len(xs) == 0:
        return None
    rng = np.random.default_rng(zlib.crc32(track_id.encode()))
    sel = np.sort(rng.choice(len(xs), min(n, len(xs)), replace=False))
    return np.stack([xs[sel], ys[sel]], 1).astype(np.float64)


def bilinear(img, xy):
    """img (H, W) at float pixel-index positions xy (n, 2); returns values and a mask of points inside the image."""
    H, W = img.shape
    x, y = xy[:, 0], xy[:, 1]
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x <= W - 1) & (y <= H - 1)
    x0 = np.clip(np.floor(np.where(ok, x, 0)).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(np.where(ok, y, 0)).astype(int), 0, H - 2)
    fx, fy = np.where(ok, x, 0) - x0, np.where(ok, y, 0) - y0
    v = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy
         + img[y0 + 1, x0 + 1] * fx * fy)
    return v, ok


def lift(xy, depth, K):
    """Camera-frame 3D points X = d K^-1 [x, y, 1] at pixel-index positions xy (n, 2); valid = inside, depth > 0."""
    d, ok = bilinear(np.asarray(depth, np.float64), np.asarray(xy, np.float64))
    ok &= np.isfinite(d) & (d > 0)
    ray = np.linalg.solve(np.asarray(K, np.float64), np.concatenate([xy, np.ones((len(xy), 1))], 1).T).T
    return ray * d[:, None], ok


def kabsch(P, Q):
    """Rotation R and translation t minimising sum |R P_i + t - Q_i|^2 (P, Q: (n, 3)); det R = +1."""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    return R, mq - R @ mp


def ransac_kabsch(P, Q, thr, rng, iters=ITERS):
    """RANSAC over 3-point Kabsch fits, then a refit on the largest inlier set. Returns R, t, inlier mask."""
    n = len(P)
    best = np.zeros(n, bool)
    for _ in range(iters):
        s = rng.choice(n, 3, replace=False)
        R, t = kabsch(P[s], Q[s])
        inl = np.linalg.norm(P @ R.T + t - Q, axis=1) < thr
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < MIN_PTS:
        return None, None, best
    R, t = kabsch(P[best], Q[best])
    inl = np.linalg.norm(P @ R.T + t - Q, axis=1) < thr  # one re-scoring with the refit
    if inl.sum() >= best.sum():
        best = inl
        R, t = kabsch(P[best], Q[best])
    return R, t, best


def rotations_from_tracks(query, track, vis, conf, depth, K, seed=0):
    """query (N, 2); track (S, N, 2), vis / conf (S, N), depth (S, H, W), K (S, 3, 3), all at model-input pixels.
    Returns R_rel_cam (S, 3, 3) with frame 0 = identity, and per-frame info dicts."""
    S = len(track)
    X0, ok0 = lift(query, depth[0], K[0])
    pts0 = X0[ok0]
    scale = float(np.median(np.linalg.norm(pts0 - np.median(pts0, 0), axis=1))) if len(pts0) else float("nan")
    rng = np.random.default_rng(seed)
    Rs, info = [np.eye(3)], [{"n_valid": int(ok0.sum()), "n_inliers": int(ok0.sum()), "fallback": False}]
    for k in range(1, S):
        Xk, okk = lift(track[k], depth[k], K[k])
        use = ok0 & okk & (vis[k] > VIS_THR) & (conf[k] > CONF_THR)
        R = None
        n_in = 0
        if use.sum() >= MIN_PTS and np.isfinite(scale) and scale > 0:
            R, _, inl = ransac_kabsch(X0[use], Xk[use], INLIER_FRAC * scale, rng)
            n_in = int(inl.sum())
        info.append({"n_valid": int(use.sum()), "n_inliers": n_in, "fallback": R is None})
        Rs.append(np.eye(3) if R is None else C.nearest_rotation(R))
    return np.array(Rs), info


# ----------------------------------------------------------------------------- GPU side (runtime only)
def forward(vm, paths, query, chunk):
    """One aggregator pass, camera + depth heads, track head per query chunk (VGGT.forward's autocast nesting)."""
    torch = vm.torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    images = vm.load(paths, mode="crop").to(vm.device)[None]
    m = vm.model
    q = torch.from_numpy(query.astype(np.float32)).to(vm.device)[None]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tr, vi, co = [], [], []
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=vm.dtype):
            tok, psi = m.aggregator(images)
            with torch.autocast(device_type="cuda", enabled=False):
                pose_enc = m.camera_head(tok)[-1]
                depth, _ = m.depth_head(tok, images=images, patch_start_idx=psi)
            for s in range(0, q.shape[1], chunk):
                tl, v, c = m.track_head(tok, images=images, patch_start_idx=psi, query_points=q[:, s:s + chunk])
                tr.append(tl[-1]); vi.append(v); co.append(c)
    torch.cuda.synchronize()
    ex, intr = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
    f = lambda x: x.detach().float().cpu().numpy()[0]  # noqa: E731
    return {"extrinsic": f(ex), "intrinsic": f(intr), "depth": f(depth)[..., 0], "track": f(torch.cat(tr, 2)),
            "vis": f(torch.cat(vi, 2)), "conf": f(torch.cat(co, 2)), "images": images[0].float().cpu().numpy(),
            "model_wall_s": time.perf_counter() - t0, "peak_gpu_mem_mib": torch.cuda.max_memory_allocated() / 2**20}


def run_track(vm, tid, out, chunk=N_QUERY):
    import inputs as I
    import run_vggt as RV
    from PIL import Image
    scan = os.path.join(SCANS, tid)
    gt = C.load_gt(scan)
    t_start = time.perf_counter()
    geo = RV.prepare_scan(scan, gt, "raw", "white", "crop", 518, 0.8, "scan", I.SimMaskSegmenter(scan, gt["frames"]))
    query = sample_queries(geo["labels_model"][0], tid)
    if query is None:
        raise RuntimeError(f"{tid}: empty frame-0 mask")
    with tempfile.TemporaryDirectory(prefix="trackhead_") as td:
        paths = [os.path.join(td, f"{k:03d}.png") for k in range(len(geo["image"]))]
        for p, im in zip(paths, geo["image"]):
            Image.fromarray(im).save(p, compress_level=0)
        o = forward(vm, paths, query, chunk)
    check = float(np.abs(o.pop("images") - np.stack(geo["model_arrays"])).max())  # our replica vs VGGT's loader
    R_rel, info = rotations_from_tracks(query, o["track"], o["vis"], o["conf"], o["depth"], o["intrinsic"],
                                        seed=zlib.crc32(tid.encode()))
    d = os.path.join(out, "hot3d_trackhead", tid)
    os.makedirs(d, exist_ok=True)
    settings = {"model": vm.weights, "input_mode": "raw", "preprocess": "crop", "readout": "trackhead_kabsch",
                "n_query": int(len(query)), "query_seed": "crc32(track id)", "vis_thr": VIS_THR, "conf_thr": CONF_THR,
                "ransac_iters": ITERS, "inlier_frac_of_object_radius": INLIER_FRAC, "chunk": chunk}
    meta = {"model_input_hw": list(geo["model_hw"]), "preprocess_replica_max_abs_diff": check,
            "timing": {"model_wall_s": o["model_wall_s"], "peak_gpu_mem_mib": o["peak_gpu_mem_mib"],
                       "total_s": time.perf_counter() - t_start}, "model_info": vm.info}
    pred = os.path.join(d, "pred.json")
    C.write_pred(pred, scan_dir=scan, scan_id=tid, method="vggt_trackhead_kabsch", settings=settings,
                 R_rel_cam=list(R_rel), extras=info, meta=meta)
    np.savez_compressed(os.path.join(d, "tracks.npz"), query_xy=query, track=o["track"].astype(np.float32),
                        vis=o["vis"].astype(np.float16), conf=o["conf"].astype(np.float16),
                        intrinsic=o["intrinsic"], extrinsic=o["extrinsic"])
    return pred, info, meta["timing"]


def eval_trackhead(out, chunk=N_QUERY, tracks=None):
    """All dev tracks (resumable: a track with pred.json is not rerun), then evaluate.summarise -> summary dict."""
    import evaluate as EV
    import run_vggt as RV
    plan = json.load(open(PLAN))
    tids = tracks or plan["tracks"]
    vm = None
    for t in tids:
        if not os.path.exists(os.path.join(out, "hot3d_trackhead", t, "pred.json")):
            vm = vm or RV.VGGTModel(WEIGHTS, "cuda", "auto")
            _, info, tm = run_track(vm, t, out, chunk)
            print(f"[trackhead] {t}: inliers median {np.median([i['n_inliers'] for i in info[1:]]):.0f}, fallback "
                  f"{sum(i['fallback'] for i in info)}, {tm['model_wall_s']:.1f} s, peak {tm['peak_gpu_mem_mib']:.0f} MiB",
                  flush=True)
    items, inl, fb = [], [], 0
    for t in tids:
        pred = os.path.join(out, "hot3d_trackhead", t, "pred.json")
        scan = os.path.join(SCANS, t)
        ex = [f.get("extra") or {} for f in json.load(open(pred))["frames"]][1:]
        inl += [e.get("n_inliers", 0) for e in ex]
        fb += sum(bool(e.get("fallback")) for e in ex)
        items.append((pred, scan, np.array(plan["plan"][t]["V_stored"]), C.load_gt(scan)["source"].get("sequence_id")))
    s = EV.summarise(items, os.path.join(out, "hot3d_trackhead_per_frame.jsonl"))
    s.update({"mode": "trackhead", "inliers_median": float(np.median(inl)) if inl else None,
              "fallback_frames": int(fb), "reference_median_deg": REFERENCE})
    return s
