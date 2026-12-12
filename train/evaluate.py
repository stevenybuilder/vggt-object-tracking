"""R1-pilot evaluation. Writes our pred.json format (track-pred/1, R_rel_cam) so track/score.py runs unchanged.

  python train/evaluate.py --model stock --what val,hot3d,tum --out train/runs/stock/eval    (add val_holes: positive control)
  python train/evaluate.py --model A --ckpt train/runs/arm_a/ckpt/step_001000.pt --what val,hot3d,tum --out train/runs/arm_a/eval
  python train/evaluate.py --model B --ckpt train/runs/arm_b_small/ckpt/step_001000.pt --what val,hot3d,tum --out train/runs/arm_b_small/eval   (same for arm_b_full)
  python train/evaluate.py --stop_rules --stock train/runs/stock/eval --run train/runs/arm_a   (CPU, Mac or runtime)

val    the 100 validation clips (sim/out/pilot_v1/val), all 50 crops, no augmentation; gt.json written beside pred.json.
val_holes  positive control for the occlusion augmentation (tick 013): the same clips with white capsule holes at total
       hidden share 0.3-0.6 (data.occlusion_holes, capsules only), fixed seed, so every model sees the same holes.
       The augmentation-on run must beat the off run here, or it was not active. gt.json "hand_coverage" = the realised
       share. CPU or GPU; no other inputs.
hot3d  the 83 HOT3D dev tracks at 336 x 336, inputs made exactly as tools/colab/res_driver.py (it is imported and its
       run_call used; only the model weights differ). Runtime only (needs data/hot3d_scans + the stored V).
tum    regression on whole frames: TUM RGB-D fr3 walking sequences. Licence (dataset page, read 2026-12-12): "Unless
       stated otherwise, all data in the TUM RGB-D benchmark is licensed under a Creative Commons 4.0 Attribution
       License (CC BY 4.0)". First 90 frames at stride 3 = 30 frames per sequence (our choice), VGGT's own crop loader
       (518 wide). Metrics: median relative-rotation error vs frame 0 (our gauge) and ATE RMSE after a similarity
       alignment of camera centres. Ground truth (file_formats page): lines "timestamp tx ty tz qx qy qz qw", position
       and orientation of the colour camera's optical centre in the motion-capture world, "#" comments; each image
       is matched to the nearest ground-truth time stamp (refused if more than 0.02 s away).
       Fetch on the runtime; sizes from HEAD requests 2026-12-12 (the cvg URL redirects to webshare.cvg.cit.tum.de):
       walking_xyz 527.6 MB, walking_static 474.1 MB, walking_halfsphere 639.6 MB, walking_rpy 533.6 MB = 2.17 GB.
         mkdir -p data/tum && cd data/tum && for s in walking_xyz walking_static walking_halfsphere walking_rpy; do
           curl -sL -o $s.tgz https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_$s.tgz && tar xzf $s.tgz && rm $s.tgz; done
Metrics per set (as track/results_hot3d/_scripts/score_res_gate.py): median error, share over 30 deg, ratio of the
median error to the no-rotation median, roll ratio (predicted / needed in-plane rotation in the re-aimed camera on
frames with > 15 deg turn and > 10 deg needed roll). Frames 1..49.
"""
import argparse
import glob
import json
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "track"), os.path.join(ROOT, "track", "results_hot3d", "_scripts"),
                os.path.join(ROOT, "tools", "colab")]
import common as C  # noqa: E402
import score as S  # noqa: E402
from score_res_gate import ang, roll, stats  # noqa: E402

TUM_SEQS = ["walking_xyz", "walking_static", "walking_halfsphere", "walking_rpy"]
STOCK_HOT3D_336 = {"median": 23.2, "over30": 41.0, "ratio": 0.67, "roll_ratio": 0.28}  # ledger SIZE line
HOLES_SEED = 20261212  # val_holes: one fixed set of holes per clip (seeded by the clip id) for every model
HOLES = {"on": True, "h_range": [0.3, 0.6], "h_clamp": [0.3, 0.6], "p_blob": 0.0}  # over data.OCC_DEFAULTS


# ----------------------------------------------------------------------------- model
def apply_trained(m, arm, ckpt):
    """Put a run's trained parameters into a stock model (CameraVGGT or full VGGT; same parameter names)."""
    import torch
    import model as M
    if arm == "stock":
        return m
    st = torch.load(ckpt, map_location="cpu")
    run_cfg = json.load(open(os.path.join(os.path.dirname(os.path.dirname(ckpt)), "config.json")))
    if arm == "A":
        L = run_cfg["lora"]
        M.inject_lora(m.aggregator, L["rank"], L["alpha"], tuple(L["targets"]))
    if arm == "B" and run_cfg.get("head_lora"):
        L = run_cfg["head_lora"]
        M.inject_lora(m.camera_head, L["rank"], L["alpha"], tuple(L["targets"]), blocks="trunk")
    res = m.load_state_dict(st["trainable"], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:3]
    dev = next(m.parameters()).device
    return m.to(dev).eval()


def predict_R_rel(m, ims, V, device):
    """ims float32 (S,H,W,3) in [0,1] -> R_rel_cam (S,3,3) via run_vggt's own conversion, plus raw pose_enc."""
    import torch
    import run_vggt as RV
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    x = torch.from_numpy(ims).permute(0, 3, 1, 2)[None].to(device)
    with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                         enabled=x.device.type == "cuda"):
        pose = m(x)[-1].float()
    ext, _ = pose_encoding_to_extri_intri(pose, x.shape[-2:], build_intrinsics=False)
    ext = ext[0].cpu().numpy().astype(np.float64)
    return RV.extrinsics_to_R_rel_cam(ext, V), pose[0].cpu().numpy(), ext


def write_pred(path, scan_dir, R_rel, method, extra=None):
    doc = {"format": C.PRED_FORMAT, "quantity": C.QUANTITY, "scan_id": os.path.basename(scan_dir), "scan_dir": scan_dir,
           "method": method, "settings": extra or {},
           "settings_hash": C.settings_hash(extra or {}), "n_frames": len(R_rel),
           "frames": [{"index": k, "R_rel_cam": R.tolist()} for k, R in enumerate(R_rel)]}
    json.dump(doc, open(path, "w"))


# ----------------------------------------------------------------------------- metrics
def collect(items):
    """items: (pred.json, scan_dir, V (S,3,3), group) -> per-frame rows as score_res_gate.py (frames 1..49)."""
    rows = []
    for pred, scan, V, g in items:
        ln = S.score_pred(pred, scan)
        F = C.load_gt(scan)["frames"]
        Rn = np.array([f["R_rel_cam"] for f in json.load(open(pred))["frames"]], float)
        R0 = np.array(F[0]["T_cam_obj"])[:3, :3]
        for k in range(1, len(F)):
            Rt = np.array(F[k]["T_cam_obj"])[:3, :3] @ R0.T
            rows.append({"track": os.path.basename(scan), "frame": k, "group": g, "err": ln[k]["err_deg"],
                         "turn": ang(Rt), "need": roll(V[k] @ Rt @ V[0].T),
                         "give": roll(V[k] @ (Rn[k] @ Rn[0].T) @ V[0].T)})
    return rows


def summarise(items, per_frame_path):
    rows = collect(items)
    with open(per_frame_path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    e, turn, need, give = (np.array([r[k] for r in rows], float) for k in ("err", "turn", "need", "give"))
    med, over, ratio, rr = stats(e, turn, need, give)
    return {"tracks": len(items), "frames": len(rows), "median": float(med), "over30": float(over),
            "ratio": float(ratio), "roll_ratio": float(rr), "per_frame": os.path.basename(per_frame_path)}


def paired(stock_rows, model_rows, n_boot=2000, seed=0):
    """Fine-tuned minus stock on the same frames: median error, share over 30 deg (points), roll ratio; 95% intervals
    from resampling groups (recordings for HOT3D, objects for the validation clips) with replacement."""
    ms = {(r["track"], r["frame"]): r for r in model_rows}
    keys = [(r["track"], r["frame"]) for r in stock_rows if (r["track"], r["frame"]) in ms]
    st = {(r["track"], r["frame"]): r for r in stock_rows}
    A = {k: np.array([st[x][k] for x in keys], float) for k in ("err", "turn", "need", "give")}
    B = np.array([ms[x]["err"] for x in keys], float)
    Bg = np.array([ms[x]["give"] for x in keys], float)
    grp = np.array([st[x]["group"] for x in keys])

    def d(ii):
        m = (A["turn"][ii] > 15) & (np.abs(A["need"][ii]) > 10)
        rr = lambda g: np.median(g[ii][m] / A["need"][ii][m]) if m.any() else np.nan  # noqa: E731
        return np.array([np.median(B[ii]) - np.median(A["err"][ii]),
                         100 * (np.mean(B[ii] > 30) - np.mean(A["err"][ii] > 30)), rr(Bg) - rr(A["give"])])
    point = d(np.arange(len(keys)))
    gs = sorted(set(grp))
    idx = {g: np.where(grp == g)[0] for g in gs}
    rng = np.random.default_rng(seed)
    boot = np.array([d(np.concatenate([idx[g] for g in rng.choice(gs, len(gs))])) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0)
    names = ("median_err_diff_deg", "over30_diff_points", "roll_ratio_diff")
    return {n: {"point": float(point[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, n in enumerate(names)} | \
        {"frames": len(keys), "groups": len(gs)}


# ----------------------------------------------------------------------------- sets
def val_holes(clip):
    """val_holes inputs: all 50 crops with white capsule holes (h ~ U(0.3, 0.6) per clip, +-0.05 drift clamped to
    0.3-0.6), float32 [0,1], and the realised total hidden share per frame."""
    import data as D
    idx = np.arange(clip.n)
    ims = np.stack([clip.crop(k) for k in idx]).astype(np.float32) / 255.0
    occ = D.occ_inputs(clip, idx, (HOLES_SEED, zlib.crc32(clip.id.encode())), 1.0)
    masks = np.stack([clip.mask(k) for k in idx])
    holes, info = D.occlusion_holes(occ, masks, clip.K, {**D.OCC_DEFAULTS, **HOLES})
    for i in range(clip.n if holes is not None else 0):
        ims[i][D.hole_white(holes[i], masks[i] & ~holes[i])] = 1.0
    return ims, info["hidden_realised"]


def eval_val(m, out, device, data_root, holes=False):
    import data as D
    import model as M  # noqa: F401  (puts the VGGT repo on sys.path)
    items, sub, cover = [], "val_holes" if holes else "val", []
    for d in D.list_clips(data_root, "val"):
        clip = D.Clip(d)
        od = os.path.join(out, sub, clip.id)
        os.makedirs(od, exist_ok=True)
        if holes:
            ims, hc = val_holes(clip)
            cover += hc[1:]
        else:
            ims, hc = np.stack([clip.crop(k) for k in range(clip.n)]).astype(np.float32) / 255.0, clip.hidden
        Rg = clip.T[:, :3, :3] @ clip.T[0, :3, :3].T
        json.dump({"frames": [{"index": k, "R_rel_cam": Rg[k].tolist(), "T_cam_obj": clip.T[k].tolist(),
                               "t_s": clip.t_s[k], "turn_deg": float(C.angle_deg(Rg[k])),
                               "hand_coverage": hc[k]} for k in range(clip.n)],
                   "source": {"sequence_id": clip.id}},
                  open(os.path.join(od, "gt.json"), "w"))
        R, _, _ = predict_R_rel(m, ims, clip.V, device)
        write_pred(os.path.join(od, "pred.json"), od, R, "vggt_pilot",
                   {"val_holes": dict(HOLES, seed=HOLES_SEED)} if holes else None)
        grp = json.load(open(os.path.join(d, "clip.json"))).get("object", clip.id)  # 5 val clips per object
        items.append((os.path.join(od, "pred.json"), od, clip.V, grp))
    s = summarise(items, os.path.join(out, f"{sub}_per_frame.jsonl"))
    if holes:
        c = np.array([np.nan if x is None else x for x in cover], float)
        s.update(hidden_share_median=float(np.nanmedian(c)), share_frames_hidden_0p3_to_0p6=float(
            np.nanmean((c >= 0.3 - 1e-3) & (c <= 0.6 + 1e-3))))  # erased pixel counts are floored
    return s


def eval_hot3d(vm_arm, ckpt, out):
    import res_driver as RD  # chdirs to the project root, sets offline HF (runtime only)
    import g0b_driver as GD
    import run_vggt as RV
    RD.install_patches()
    RD.OUT = os.path.join(out, "hot3d_336")
    vm = RV.VGGTModel(GD.WEIGHTS, "cuda", "auto")
    vm.model = apply_trained(vm.model, vm_arm, ckpt)
    lm = RD.LockedModel(vm)
    tids = json.load(open(RD.PLAN))["tracks"]
    for t in tids:
        if not RD.done("336x336", t):
            RD.run_call(lm, t, "336x336")
    items = []
    for t in tids:
        fd = os.path.join(RD.OUT, "336x336", t)
        V = np.load(os.path.join(fd, "raw_outputs_slim.npz"))["V_virtual_from_orig"]
        scan = os.path.join(ROOT, "data", "hot3d_scans", t)
        items.append((os.path.join(fd, "pred.json"), scan, V, C.load_gt(scan)["source"].get("sequence_id")))
    return summarise(items, os.path.join(out, "hot3d_per_frame.jsonl"))


def _quat_to_R(q):  # x y z w
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def eval_tum(m, device, tum_root, n=90, stride=3):
    import torch  # noqa: F401
    from vggt.utils.load_fn import load_and_preprocess_images
    rows = {}
    for s in TUM_SEQS:
        d = os.path.join(tum_root, f"rgbd_dataset_freiburg3_{s}")
        rgb = [l.split() for l in open(os.path.join(d, "rgb.txt")) if not l.startswith("#")]
        gt = np.array([[float(x) for x in l.split()] for l in open(os.path.join(d, "groundtruth.txt"))
                       if not l.startswith("#")])
        pick = rgb[:n:stride]
        Rcw, cen = [], []
        for ts, _ in pick:
            j = int(np.argmin(np.abs(gt[:, 0] - float(ts))))
            assert abs(gt[j, 0] - float(ts)) <= 0.02, f"{s}: no ground truth within 0.02 s of image {ts}"
            Rwc = _quat_to_R(gt[j, 4:8])
            Rcw.append(Rwc.T), cen.append(gt[j, 1:4])
        Rcw, cen = np.array(Rcw), np.array(cen)
        x = load_and_preprocess_images([os.path.join(d, p) for _, p in pick], mode="crop")
        ims = x.permute(0, 2, 3, 1).numpy()
        V = np.repeat(np.eye(3)[None], len(pick), 0)
        R, _, ext = predict_R_rel(m, ims, V, device)
        Rg = Rcw @ Rcw[0].T
        err = [C.angle_between_deg(R[k], Rg[k]) for k in range(1, len(R))]
        pc = -np.einsum("nji,nj->ni", ext[:, :3, :3], ext[:, :3, 3])  # predicted camera centres
        rows[s] = {"rot_median_deg": float(np.median(err)), "ate_m": float(_ate(pc, cen))}
    rows["mean"] = {k: float(np.mean([rows[s][k] for s in TUM_SEQS])) for k in ("rot_median_deg", "ate_m")}
    return rows


def _ate(P, G):
    """RMSE of camera centres after a similarity (Umeyama) alignment of P onto G."""
    mp, mg = P.mean(0), G.mean(0)
    X, Y = P - mp, G - mg
    U, D, Vt = np.linalg.svd(Y.T @ X / len(P))
    Sg = np.eye(3)
    Sg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ Sg @ Vt
    s = np.trace(np.diag(D) @ Sg) / X.var(0).sum()
    return np.sqrt(np.mean(np.sum((s * X @ R.T - Y) ** 2, 1)))


# ----------------------------------------------------------------------------- stop rules
def stop_rules(stock_dir, run_dir):
    st = json.load(open(os.path.join(stock_dir, "summary.json")))
    md = json.load(open(os.path.join(run_dir, "eval", "summary.json")))
    meas = os.path.join(run_dir + "_measure", "measure.json")
    rows = []

    def row(name, stock, model, ok, rule):
        rows.append((name, stock, model, "PASS" if ok else "FAIL", rule))
    if "val" in st and "val" in md:
        row("sim val median error", st["val"]["median"], md["val"]["median"], md["val"]["median"] <= 0.7 * st["val"]["median"],
            ">= 30% lower than stock on the same crops")
    fits = os.path.exists(meas) and json.load(open(meas))["frames_per_update"] >= 24
    row(">= 12 frames per clip fit in memory", "-", json.load(open(meas))["peak_gpu_mib"] if fits else "no measure.json",
        fits, "measure run of 2 clips x 12 frames completed")
    pf = lambda dd, n: [json.loads(l) for l in open(os.path.join(dd, n))]  # noqa: E731
    P = None
    if "hot3d" in st and "hot3d" in md:
        a, b = st["hot3d"], md["hot3d"]
        P = paired(pf(stock_dir, a["per_frame"]), pf(os.path.join(run_dir, "eval"), b["per_frame"]))
        json.dump(P, open(os.path.join(run_dir, "eval", "hot3d_paired.json"), "w"), indent=1)
        dm, do = P["median_err_diff_deg"], P["over30_diff_points"]
        iv = lambda x, u="": f"{x['point']:+.2f}{u} [{x['lo']:+.2f}, {x['hi']:+.2f}]"  # noqa: E731
        row("(i) HOT3D dev 336, model minus stock: median error (deg) / share > 30 deg (points)",
            f"{a['median']:.1f} / {a['over30']:.1f}%", f"{b['median']:.1f} / {b['over30']:.1f}%; diff {iv(dm)} / {iv(do)}",
            not (dm["lo"] > 0 or do["lo"] > 0),
            f"FAIL only if a 95% interval (resampling {P['groups']} recordings) lies entirely above 0")
    if "tum" in st and "tum" in md:
        a, b = st["tum"]["mean"], md["tum"]["mean"]
        row("(ii) TUM dynamic rot median / ATE", f"{a['rot_median_deg']:.2f} / {a['ate_m']:.4f}",
            f"{b['rot_median_deg']:.2f} / {b['ate_m']:.4f}",
            b["rot_median_deg"] <= 1.1 * a["rot_median_deg"] and b["ate_m"] <= 1.1 * a["ate_m"], "neither rises > 10%")
    if "hot3d" in st and "hot3d" in md:
        r = P["roll_ratio_diff"]
        row("(iii) HOT3D dev roll ratio", f"{st['hot3d']['roll_ratio']:.2f}",
            f"{md['hot3d']['roll_ratio']:.2f}; change {r['point']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]",
            md["hot3d"]["roll_ratio"] >= 0.6, ">= 0.6 (ledger stock at 336: 0.28)")
    lines = ["| rule | stock | model | result | threshold |", "|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(run_dir, "eval", "stop_rules.md"), "w").write(txt + "\n")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["stock", "A", "B"])
    ap.add_argument("--ckpt")
    ap.add_argument("--what", default="val,hot3d,tum")
    ap.add_argument("--out")
    ap.add_argument("--data_root", default=os.path.join(ROOT, "sim", "out", "pilot_v1"))
    ap.add_argument("--tum_root", default=os.path.join(ROOT, "data", "tum"))
    ap.add_argument("--stop_rules", action="store_true")
    ap.add_argument("--stock")
    ap.add_argument("--run")
    a = ap.parse_args(argv)
    if a.stop_rules:
        return stop_rules(a.stock, a.run)
    import torch
    import model as M
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    sp = os.path.join(a.out, "summary.json")
    summ = json.load(open(sp)) if os.path.exists(sp) else {}
    what = a.what.split(",")
    if "val" in what or "val_holes" in what or "tum" in what:
        m = apply_trained(M.load_stock(device), a.model, a.ckpt)
        if "val" in what:
            summ["val"] = eval_val(m, a.out, device, a.data_root)
        if "val_holes" in what:
            summ["val_holes"] = eval_val(m, a.out, device, a.data_root, holes=True)
        if "tum" in what:
            summ["tum"] = eval_tum(m, device, a.tum_root)
        json.dump(summ, open(sp, "w"), indent=1)
        del m
        torch.cuda.empty_cache()
    if "hot3d" in what:
        summ["hot3d"] = eval_hot3d(a.model, a.ckpt, a.out)
        if a.model == "stock":
            summ["hot3d_ledger_reference"] = STOCK_HOT3D_336
    json.dump(summ, open(sp, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
