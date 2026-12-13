"""R1-pilot evaluation. Writes our pred.json format (track-pred/1, R_rel_cam) so track/score.py runs unchanged.

  python train/evaluate.py --model stock --what val,hot3d,tum --out train/runs/stock/eval    (add val_holes: positive control)
  python train/evaluate.py --model A --ckpt train/runs/arm_a/ckpt/step_001000.pt --what val,hot3d,tum --out train/runs/arm_a/eval
  python train/evaluate.py --model B --ckpt train/runs/arm_b_small/ckpt/step_001000.pt --what val,hot3d,tum --out train/runs/arm_b_small/eval   (same for arm_b_full)
  python train/evaluate.py --stop_rules --stock train/runs/stock/eval --run train/runs/arm_a   (CPU, Mac or runtime)
  python train/evaluate.py --stored_stock     (CPU, Mac: the roll rule's numbers for stock VGGT's stored 336 px predictions)

val    the 100 validation clips (sim/out/pilot_v1/val), all 50 crops, no augmentation; gt.json written beside pred.json.
val_holes  positive control for the occlusion augmentation (tick 013): the same clips with white capsule holes at total
       hidden share 0.3-0.6 (data.occlusion_holes, capsules only), fixed seed, so every model sees the same holes.
       The augmentation-on run must beat the off run here, or it was not active. gt.json "hand_coverage" = the realised
       share. CPU or GPU; no other inputs.
hot3d  the 83 HOT3D dev tracks at 336 x 336, inputs made exactly as tools/colab/res_driver.py (it is imported and its
       run_call used; only the model weights differ). Runtime only (needs data/hot3d_scans + the stored V).
trackhead  baseline E0b (train/trackhead.py): stock VGGT on the 83 dev tracks' raw 518 px frames, 64 frame-0 mask points
       through VGGT's track head, lifted with its depth + intrinsics, RANSAC Kabsch vs frame 0; summary "hot3d_trackhead".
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
Roll rule (ledger R1-pilot, CHANGED 2026-12-12 17:17 ET; lit/tick_014_roll_reading.md) replaces old rule (iii) "roll ratio
>= 0.6". Roll = twist of the swing-twist split E = Swing * Rz(twist) about the crop's viewing axis, on
E = V[k] R_rel V[0]^T (as lit/tick_014_diag/recal.py). Roll frames: turn > 15 deg and |needed roll| > 10 deg. On HOT3D
dev 336 px, paired with stock over the 15 recordings (2,000 resamples, seed 0): (a) median roll error on roll frames
<= 13.0 deg with the paired 95% interval of the change below 0; (b) same-sign rate >= 0.80; (c) roll ratio in 0.45-1.1;
(d) median |given roll| on frames needing < 5 deg <= 3.6 deg; (e) median error below stock's post-hoc x1.5 rescale
(swing kept, twist x 1.5). Reported beside them: object-balanced roll ratio, per-object table, in-depth over-turn
(given vs needed swing angle on frames turning > 15 deg). Stock's numbers come from the same functions on stock's rows.
Large-turn readout (ledger R1-pilot, CHANGED 2026-12-12 18:12 ET; lit/tick_015_large_turns.md). Per bin of the true turn
from frame 0 (0-15, 15-30, 30-60, 60-90, > 90 deg): median error, share over 30 deg, mean error, median predicted / true
turn (predicted turn = angle of R_rel_cam[k] R_rel_cam[0]^T). HOT3D dev: model minus stock median per bin, paired over the
15 recordings with the roll rule's resampler (2,000 resamples, seed 0). Pre-registered sub-claim, SECONDARY (printed
under the stop-rule table, never part of the go/no-go): the > 90 median falls with the paired 95% interval below 0, AND
its ratio >= 0.6, AND the 0-15 and 15-30 medians each worsen <= 1.5 deg. Drop signal "no large-turn reading": the > 90
median falls while its ratio stays <= 0.45. Sim precondition (written by the stock eval, sim_precondition.md): the same
table, unpaired, on the val renders, plus the clips' median path / max turn (path = sum of frame-to-frame turns, max turn
= largest turn from frame 0) and share of frames > 90 deg; stock's > 90 median on the renders < 20 deg = "sim carries no
large-turn failure", >= 60 deg = "sim carries it".
  python train/evaluate.py --clip_motion     (CPU: path / max turn of the pilot clips under --data_root)
"""
import argparse
import glob
import json
import os
import sys
import warnings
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
ROLL_RULE = {"roll_err_max": 13.0, "same_sign_min": 0.80, "ratio_band": (0.45, 1.1), "guard_max": 3.6, "rescale": 1.5,
             "obj_min_roll_frames": 20}  # ledger R1-pilot, CHANGED 2026-12-12 17:17 ET
STORED = os.path.join(ROOT, "track", "results_hot3d")  # stock VGGT's stored HOT3D-dev runs
TURN_BINS = (("0-15", 0, 15), ("15-30", 15, 30), ("30-60", 30, 60), ("60-90", 60, 90), ("> 90", 90, 180.01))  # [lo, hi)
LARGE_TURN = {"ratio_min": 0.6, "small_worsen_max": 1.5, "drop_ratio_max": 0.45, "sim_none_below": 20.0,
              "sim_carries_from": 60.0}  # ledger R1-pilot, CHANGED 2026-12-12 18:12 ET
HOT3D_DEV_MOTION = {"tracks": 83, "path_over_max_median": 3.37, "over90_share": 13.0}  # --stored_stock; tested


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


# ----------------------------------------------------------------------------- roll (swing-twist) geometry
def rz(d):
    a = np.radians(d)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap(d):
    return (np.asarray(d, float) + 180) % 360 - 180


def swing(E):
    """E = swing(E) @ rz(roll(E)): roll() is the twist about the crop's viewing axis, the swing has none."""
    return E @ rz(roll(E)).T


def swap_twist(E, t):
    """E with its twist replaced by t (deg), swing kept."""
    return swing(E) @ rz(t)


def frame_row(Et, Ev, turn, err=None, **kw):
    """One frame from the true (Et) and predicted (Ev) rotation since frame 0 in the re-aimed camera,
    E = V[k] R_rel V[0]^T. err defaults to their angle (equals track/score.py's err_deg)."""
    return dict(kw, err=ang(Ev @ Et.T) if err is None else err, turn=turn, need=roll(Et), give=roll(Ev),
                swing_need=ang(swing(Et)), swing_give=ang(swing(Ev)), Et=Et.tolist(), Ev=Ev.tolist())


def swapped(rows, twist):
    """Rows with each prediction's twist set to twist(row) (deg; None keeps it), swing kept; errors recomputed."""
    out = []
    for r in rows:
        Et, Ev = np.array(r["Et"]), np.array(r["Ev"])
        t = twist(r)
        out.append(frame_row(Et, Ev if t is None else swap_twist(Ev, t), r["turn"],
                             **{k: r[k] for k in ("track", "frame", "group", "obj") if k in r}))
    return out


def rescaled(rows, c):
    """Post-hoc roll rescale: predicted swing kept, predicted twist x c."""
    return swapped(rows, lambda r: c * r["give"])


# ----------------------------------------------------------------------------- metrics
def collect(items):
    """items: (pred.json, scan_dir, V (S,3,3), group) -> per-frame rows (frames 1..49): err from track/score.py, turn,
    needed / given roll and swing, the two rotations in the re-aimed camera, pturn = predicted turn from frame 0 (angle
    of R_rel_cam[k] R_rel_cam[0]^T); obj = HOT3D object (track name after "_obj"), else the group."""
    rows = []
    for pred, scan, V, g in items:
        ln = S.score_pred(pred, scan)
        F = C.load_gt(scan)["frames"]
        Rn = np.array([f["R_rel_cam"] for f in json.load(open(pred))["frames"]], float)
        R0 = np.array(F[0]["T_cam_obj"])[:3, :3]
        t = os.path.basename(scan)
        obj = t.split("_obj", 1)[1] if "_obj" in t else g
        for k in range(1, len(F)):
            Rt = np.array(F[k]["T_cam_obj"])[:3, :3] @ R0.T
            rows.append(frame_row(V[k] @ Rt @ V[0].T, V[k] @ (Rn[k] @ Rn[0].T) @ V[0].T, ang(Rt), ln[k]["err_deg"],
                                  track=t, frame=k, group=g, obj=obj, pturn=ang(Rn[k] @ Rn[0].T)))
    return rows


def _med(x):
    return float(np.median(x)) if len(x) else float("nan")


def roll_arrays(rows):
    a = {k: np.array([r[k] for r in rows], float) for k in ("err", "turn", "need", "give", "swing_need", "swing_give")}
    a["roll_err"] = np.abs(wrap(a["give"] - a["need"]))
    a["roll"] = (a["turn"] > 15) & (np.abs(a["need"]) > 10)  # roll frames
    a["low"] = np.abs(a["need"]) < 5  # guard frames
    return a


def roll_stats(a, ii=None):
    """The roll rule's quantities (a: roll_arrays) on frames ii (default all)."""
    if ii is not None:
        a = {k: v[ii] for k, v in a.items()}
    m, lo, t15 = a["roll"], a["low"], a["turn"] > 15
    return {"frames": int(len(a["err"])), "roll_frames": int(m.sum()), "low_roll_frames": int(lo.sum()),
            "median_err": _med(a["err"]), "over30": float(100 * np.mean(a["err"] > 30)) if len(a["err"]) else np.nan,
            "roll_err": _med(a["roll_err"][m]),
            "same_sign": float(np.mean(np.sign(a["need"][m]) == np.sign(a["give"][m]))) if m.any() else np.nan,
            "roll_ratio": _med(a["give"][m] / a["need"][m]), "low_roll_given": _med(np.abs(a["give"][lo])),
            "swing_need": _med(a["swing_need"][t15]), "swing_give": _med(a["swing_give"][t15]),
            "over_turn": _med(a["swing_give"][t15] - a["swing_need"][t15])}


def per_object(rows):
    """Per-object roll_stats and the object-balanced roll ratio (median over objects with >= 20 roll frames)."""
    a = roll_arrays(rows)
    ob = np.array([r["obj"] for r in rows])
    tab = {o: roll_stats(a, np.where(ob == o)[0]) for o in sorted(set(ob))}
    ok = [v["roll_ratio"] for v in tab.values() if v["roll_frames"] >= ROLL_RULE["obj_min_roll_frames"]]
    return tab, _med(ok), len(ok)


def roll_summary(rows):
    tab, bal, n = per_object(rows)
    return dict(roll_stats(roll_arrays(rows)), object_balanced_roll_ratio=bal, objects_balanced=n,
                rescale_x1p5_median_err=roll_stats(roll_arrays(rescaled(rows, ROLL_RULE["rescale"])))["median_err"])


def summarise(items, per_frame_path):
    rows = collect(items)
    with open(per_frame_path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    e, turn, need, give = (np.array([r[k] for r in rows], float) for k in ("err", "turn", "need", "give"))
    med, over, ratio, rr = stats(e, turn, need, give)
    return {"tracks": len(items), "frames": len(rows), "median": float(med), "over30": float(over),
            "ratio": float(ratio), "roll_ratio": float(rr), "roll": roll_summary(rows), "bins": bin_stats(rows),
            "per_frame": os.path.basename(per_frame_path)}


def stored_stock_items(size="336x336"):
    """Stock VGGT's stored HOT3D-dev predictions (res_gate/<size>) with the stored virtual cameras V of the crop run."""
    items = []
    for t in sorted(os.listdir(os.path.join(STORED, "res_gate", size))):
        p = os.path.join(STORED, "res_gate", size, t, "pred.json")
        if os.path.exists(p):
            scan = os.path.join(ROOT, "data", "hot3d_scans", t)
            V = np.load(os.path.join(STORED, "object_crop", t, "vggt_object_crop_white", "raw_outputs_slim.npz"))
            items.append((p, scan, V["V_virtual_from_orig"], C.load_gt(scan)["source"].get("sequence_id")))
    return items


PAIRED = ("median_err_diff_deg", "over30_diff_points", "roll_ratio_diff", "roll_err_diff_deg", "same_sign_diff",
          "low_roll_given_diff_deg", "err_minus_stock_x1p5_deg")


def paired(stock_rows, model_rows, n_boot=2000, seed=0):
    """Fine-tuned minus stock on the same frames: median error, share over 30 deg (points), roll ratio, roll error on
    roll frames, same-sign rate, median |given roll| on low-roll frames, and median error minus stock's x1.5 rescale
    (when the rows carry the rotations); 95% intervals from resampling groups (recordings for HOT3D, objects for the
    validation clips) with replacement. Roll and low-roll frames are set by the truth (same for both)."""
    ms = {(r["track"], r["frame"]): r for r in model_rows}
    keys = [(r["track"], r["frame"]) for r in stock_rows if (r["track"], r["frame"]) in ms]
    st = {(r["track"], r["frame"]): r for r in stock_rows}
    A = {k: np.array([st[x][k] for x in keys], float) for k in ("err", "turn", "need", "give")}
    B = np.array([ms[x]["err"] for x in keys], float)
    Bg = np.array([ms[x]["give"] for x in keys], float)
    A15 = np.array([r["err"] for r in rescaled([st[x] for x in keys], ROLL_RULE["rescale"])], float) \
        if keys and "Ev" in st[keys[0]] else None
    grp = np.array([st[x]["group"] for x in keys])
    R = np.abs(wrap(Bg - A["need"])), np.abs(wrap(A["give"] - A["need"]))
    SS = np.sign(Bg) == np.sign(A["need"]), np.sign(A["give"]) == np.sign(A["need"])

    def d(ii):
        m = (A["turn"][ii] > 15) & (np.abs(A["need"][ii]) > 10)
        lo = np.abs(A["need"][ii]) < 5
        rr = lambda g: np.median(g[ii][m] / A["need"][ii][m]) if m.any() else np.nan  # noqa: E731
        md = lambda x, w: np.median(x[ii][w]) if w.any() else np.nan  # noqa: E731
        return np.array([np.median(B[ii]) - np.median(A["err"][ii]),
                         100 * (np.mean(B[ii] > 30) - np.mean(A["err"][ii] > 30)), rr(Bg) - rr(A["give"]),
                         md(R[0], m) - md(R[1], m), (np.mean(SS[0][ii][m]) - np.mean(SS[1][ii][m])) if m.any() else np.nan,
                         md(np.abs(Bg), lo) - md(np.abs(A["give"]), lo),
                         np.median(B[ii]) - np.median(A15[ii]) if A15 is not None else np.nan])
    point, lo, hi, ng = boot_groups(grp, d, n_boot, seed)
    names = PAIRED if A15 is not None else PAIRED[:-1]
    return {n: {"point": float(point[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, n in enumerate(names)} | \
        {"frames": len(keys), "groups": ng, "n_boot": n_boot, "seed": seed}


def boot_groups(grp, d, n_boot=2000, seed=0):
    """d(all frames) and its 95% interval from resampling the groups with replacement (recordings for HOT3D, objects for
    the validation clips): the one resampler of stop rule (i), the roll rule and the large-turn bins."""
    point = d(np.arange(len(grp)))
    gs = sorted(set(grp))
    idx = {g: np.where(grp == g)[0] for g in gs}
    rng = np.random.default_rng(seed)
    boot = np.array([d(np.concatenate([idx[g] for g in rng.choice(gs, len(gs))])) for _ in range(n_boot)])
    with warnings.catch_warnings():  # an entry with no frames (e.g. no low-roll frames) is NaN, not an error
        warnings.simplefilter("ignore", RuntimeWarning)
        return point, np.nanpercentile(boot, 2.5, 0), np.nanpercentile(boot, 97.5, 0), len(gs)


# ----------------------------------------------------------------------------- large turns (ledger 2026-12-12 18:12 ET)
def bin_stats(rows):
    """Per true-turn bin (TURN_BINS, deg from frame 0): frames, median error, share over 30 deg (%), mean error, median
    true and predicted turn, median predicted / true turn (NaN when the rows carry no 'pturn')."""
    t, e = (np.array([r[k] for r in rows], float) for k in ("turn", "err"))
    p = np.array([r.get("pturn", np.nan) for r in rows], float)
    out = []
    for name, lo, hi in TURN_BINS:
        m = (t >= lo) & (t < hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append({"bin": name, "frames": int(m.sum()), "median": _med(e[m]),
                        "over30": float(100 * np.mean(e[m] > 30)) if m.any() else np.nan,
                        "mean": float(np.mean(e[m])) if m.any() else np.nan, "true_turn": _med(t[m]),
                        "pred_turn": _med(p[m]), "ratio": _med(p[m] / t[m])})
    return out


def paired_bins(stock_rows, model_rows, n_boot=2000, seed=0):
    """Model minus stock median error per turn bin on the same frames (bins set by the truth), plus the change of the
    > 90 bin's predicted / true turn; 95% intervals from boot_groups (same groups, seed and draws as paired())."""
    ms = {(r["track"], r["frame"]): r for r in model_rows}
    st = {(r["track"], r["frame"]): r for r in stock_rows}
    keys = [(r["track"], r["frame"]) for r in stock_rows if (r["track"], r["frame"]) in ms]
    t, A, B = (np.array([src[x][k] for x in keys], float) for src, k in ((st, "turn"), (st, "err"), (ms, "err")))
    Pa, Pb = (np.array([src[x].get("pturn", np.nan) for x in keys], float) for src in (st, ms))
    bins = [(t >= lo) & (t < hi) for _, lo, hi in TURN_BINS]

    def d(ii):
        out = [np.median(B[ii][m[ii]]) - np.median(A[ii][m[ii]]) if m[ii].any() else np.nan for m in bins]
        big = bins[-1][ii]
        out.append(np.median(Pb[ii][big] / t[ii][big]) - np.median(Pa[ii][big] / t[ii][big]) if big.any() else np.nan)
        return np.array(out)
    point, lo, hi, ng = boot_groups(np.array([st[x]["group"] for x in keys]), d, n_boot, seed)
    names = [b[0] for b in TURN_BINS] + ["> 90 ratio"]
    return {n: {"point": float(point[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, n in enumerate(names)} | \
        {"frames": len(keys), "groups": ng, "n_boot": n_boot, "seed": seed}


def large_turn_claim(model_bins, pb):
    """The pre-registered large-turn sub-claim and its drop signal (secondary: never part of the go/no-go)."""
    L, big, r = LARGE_TURN, pb["> 90"], model_bins[-1]["ratio"]
    c = {"falls": bool(big["hi"] < 0), "ratio_ok": bool(r >= L["ratio_min"]),
         "small_ok": bool(all(pb[b]["point"] <= L["small_worsen_max"] for b in ("0-15", "15-30")))}
    return dict(c, passed=all(c.values()), no_large_turn_reading=bool(big["point"] < 0 and r <= L["drop_ratio_max"]))


def large_turn_lines(sb, mb, pb):
    """Per-bin table (stock / model, paired change) and the sub-claim's pass/fail and drop lines, for stop_rules.md."""
    iv = lambda x: f"{x['point']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"  # noqa: E731
    c = large_turn_claim(mb, pb)
    out = [f"Large-turn sub-claim (ledger R1-pilot 2026-12-12 18:12 ET; secondary and pre-registered, NOT a stop rule: it "
           f"does not change the go/no-go above). HOT3D dev 336 px, bins on the true turn from frame 0; change = model "
           f"minus stock median, paired over {pb['groups']} recordings ({pb['n_boot']} resamples, seed {pb['seed']}).", "",
           "| true turn (deg) | frames | median error stock / model | change [95%] | share > 30 deg stock / model | "
           "mean error stock / model | predicted / true turn stock / model |", "|---|---|---|---|---|---|---|"]
    for s, m in zip(sb, mb):
        out.append(f"| {s['bin']} | {s['frames']} | {s['median']:.1f} / {m['median']:.1f} | {iv(pb[s['bin']])} | "
                   f"{s['over30']:.1f}% / {m['over30']:.1f}% | {s['mean']:.1f} / {m['mean']:.1f} | "
                   f"{s['ratio']:.2f} / {m['ratio']:.2f} |")
    L = LARGE_TURN
    out += ["", f"Large-turn sub-claim: {'PASS' if c['passed'] else 'FAIL'}. (1) > 90 median change {iv(pb['> 90'])}, "
            f"interval below 0: {'yes' if c['falls'] else 'no'}; (2) > 90 predicted / true turn {mb[-1]['ratio']:.2f} "
            f"(stock {sb[-1]['ratio']:.2f}; change {iv(pb['> 90 ratio'])}) >= {L['ratio_min']}: "
            f"{'yes' if c['ratio_ok'] else 'no'}; (3) 0-15 / 15-30 median change {pb['0-15']['point']:+.2f} / "
            f"{pb['15-30']['point']:+.2f}, each <= {L['small_worsen_max']} deg: {'yes' if c['small_ok'] else 'no'}.",
            f"Drop signal: no large-turn reading (> 90 median falls while its ratio stays {mb[-1]['ratio']:.2f} <= "
            f"{L['drop_ratio_max']}); report as no large-turn gain." if c["no_large_turn_reading"] else
            f"Drop signal (> 90 median falls while its ratio stays <= {L['drop_ratio_max']}): not raised."]
    return out, c


def motion_stats(Rs):
    """Rs: per clip, the object's rotation in the camera per frame (n,3,3). Median over clips of path / max turn (path =
    sum of frame-to-frame turns, max turn = largest turn from frame 0) and the share of frames 1.. turned > 90 deg from
    frame 0 (pooled, %)."""
    pm, mx, big, n = [], [], 0, 0
    for R in Rs:
        t = np.array([ang(R[k] @ R[0].T) for k in range(len(R))])
        path = sum(ang(R[k] @ R[k - 1].T) for k in range(1, len(R)))
        pm.append(path / max(t.max(), 1e-6))
        mx.append(t.max())
        big, n = big + int(np.sum(t[1:] > 90)), n + len(t) - 1
    return {"clips": len(pm), "path_over_max_median": _med(pm), "max_turn_median": _med(mx),
            "over90_share": float(100 * big / n) if n else float("nan")}


def clip_motion(data_root, splits=("train", "val")):
    """motion_stats of the pilot clips (clip.json T_cam_obj) per split and over all of them; any clip count."""
    import data as D
    R = {s: [np.array([np.array(f["T_cam_obj"])[:3, :3] for f in json.load(open(os.path.join(d, "clip.json")))["frames"]])
             for d in D.list_clips(data_root, s)] for s in splits}
    return {s: motion_stats(R[s]) for s in splits} | {"all": motion_stats([x for s in splits for x in R[s]])}


def sim_precondition(val_bins, data_root):
    """Stock's per-bin table on the val renders, the clips' path / max turn and > 90 deg share, and the reading rule
    (stock's > 90 median < 20 deg: sim carries no large-turn failure; >= 60 deg: sim carries it)."""
    mo, L, big = clip_motion(data_root), LARGE_TURN, val_bins[-1]
    h = HOT3D_DEV_MOTION
    if not big["frames"]:
        reading = "no > 90 deg frames in the val renders: no reading"
    elif big["median"] < L["sim_none_below"]:
        reading = "sim carries no large-turn failure (any HOT3D gain on > 90 deg would be appearance transfer)"
    elif big["median"] >= L["sim_carries_from"]:
        reading = "sim carries it"
    else:
        reading = f"between {L['sim_none_below']:.0f} and {L['sim_carries_from']:.0f} deg: no pre-registered reading"
    lines = [f"Sim precondition (ledger R1-pilot 2026-12-12 18:12 ET): stock VGGT on the pilot val renders, bins on the "
             f"true turn from frame 0, no pairing.", "",
             "| true turn (deg) | frames | median error | share > 30 deg | mean error | predicted / true turn |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {b['bin']} | {b['frames']} | {b['median']:.1f} | {b['over30']:.1f}% | {b['mean']:.1f} | {b['ratio']:.2f} |"
              for b in val_bins]
    lines += ["", "Clip motion (path = sum of frame-to-frame turns, max turn = largest turn from frame 0): " + "; ".join(
        f"{s} clips ({m['clips']}): median path / max turn {m['path_over_max_median']:.2f}, frames > 90 deg "
        f"{m['over90_share']:.1f}%" for s, m in mo.items()) + f"; HOT3D dev ({h['tracks']} tracks): "
        f"{h['path_over_max_median']:.2f}, {h['over90_share']:.1f}%.",
        f"Reading: stock's > 90 deg median on the renders is {big['median']:.1f} deg ({big['frames']} frames): {reading}."]
    return {"val_bins": val_bins, "motion": mo, "reading": reading}, "\n".join(lines)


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
def stored_stock_check(data_root=os.path.join(ROOT, "sim", "out", "pilot_v1")):
    """The roll rule's and the large-turn readout's stock numbers from stock VGGT's stored 336 px HOT3D-dev predictions
    (no model run), plus path / max turn of the 83 dev tracks and of the local pilot clips."""
    items = stored_stock_items()
    rows = collect(items)
    out = {"tracks": len(items), "recordings": len({it[3] for it in items}), "stock": roll_summary(rows)}
    for name, rr in (("x1.5", rescaled(rows, 1.5)), ("x2", rescaled(rows, 2.0)),
                     ("true twist, own swing", swapped(rows, lambda r: r["need"]))):
        out[name] = roll_stats(roll_arrays(rr))
    out["bins"] = bin_stats(rows)
    rot = lambda scan: np.array([np.array(f["T_cam_obj"])[:3, :3] for f in C.load_gt(scan)["frames"]])  # noqa: E731
    out["motion"] = {"hot3d_dev": motion_stats([rot(it[1]) for it in items]), "pilot_local": clip_motion(data_root)["all"]}
    return out, rows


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
    notes = []
    if "hot3d" in st and "hot3d" in md:  # (a)-(e) replace old (iii) "roll ratio >= 0.6" (ledger 2026-12-12 17:17 ET)
        SR, MR = pf(stock_dir, st["hot3d"]["per_frame"]), pf(os.path.join(run_dir, "eval"), md["hot3d"]["per_frame"])
        assert "Ev" in SR[0] and "Ev" in MR[0], "per-frame rows without rotations: re-run evaluate.py --what hot3d"
        s, m = roll_stats(roll_arrays(SR)), roll_stats(roll_arrays(MR))
        s15 = roll_stats(roll_arrays(rescaled(SR, ROLL_RULE["rescale"])))
        R = ROLL_RULE
        iv = lambda x, nd=2: f"{x['point']:+.{nd}f} [{x['lo']:+.{nd}f}, {x['hi']:+.{nd}f}]"  # noqa: E731
        ok_a = m["roll_err"] <= R["roll_err_max"] and P["roll_err_diff_deg"]["hi"] < 0
        row(f"(a) HOT3D dev 336: median roll error on roll frames ({s['roll_frames']} frames: turn > 15, needed roll > 10 deg)",
            f"{s['roll_err']:.2f}", f"{m['roll_err']:.2f}; change {iv(P['roll_err_diff_deg'])}", ok_a,
            f"<= {R['roll_err_max']} deg and paired 95% interval below 0 ({P['groups']} recordings, {P['n_boot']} "
            f"resamples, seed {P['seed']})")
        row("(b) same-sign rate on roll frames", f"{s['same_sign']:.3f}",
            f"{m['same_sign']:.3f}; change {iv(P['same_sign_diff'], 3)}", m["same_sign"] >= R["same_sign_min"],
            f">= {R['same_sign_min']:.2f}")
        row("(c) roll ratio (median given / needed on roll frames)", f"{s['roll_ratio']:.3f}",
            f"{m['roll_ratio']:.3f}; change {iv(P['roll_ratio_diff'], 3)}",
            R["ratio_band"][0] <= m["roll_ratio"] <= R["ratio_band"][1],
            f"reported; pass band {R['ratio_band'][0]}-{R['ratio_band'][1]} (above = over-reading)")
        row(f"(d) guard: median given roll on the {s['low_roll_frames']} frames needing < 5 deg", f"{s['low_roll_given']:.2f}",
            f"{m['low_roll_given']:.2f}; change {iv(P['low_roll_given_diff_deg'])}", m["low_roll_given"] <= R["guard_max"],
            f"<= {R['guard_max']} deg")
        row("(e) median error vs stock's post-hoc roll rescale (swing kept, twist x1.5)",
            f"{s['median_err']:.2f} (x1.5: {s15['median_err']:.2f})",
            f"{m['median_err']:.2f}; minus stock x1.5 {iv(P['err_minus_stock_x1p5_deg'])}",
            m["median_err"] < s15["median_err"], "below stock x1.5, not only below stock")
        rr = P["roll_ratio_diff"]
        notes.append(f"Drop signal for roll as a training target ((a) fails while (c) rises, interval above 0): "
                     f"{'YES' if not ok_a and rr['lo'] > 0 else 'no'}.")
        (ts, bs, ns), (tm, bm, nm) = per_object(SR), per_object(MR)
        notes.append(f"Object-balanced roll ratio (median over objects with >= {R['obj_min_roll_frames']} roll frames): "
                     f"stock {bs:.2f} ({ns} objects), model {bm:.2f} ({nm} objects).")
        notes.append(f"In-depth over-turn, frames turning > 15 deg: median swing needed {s['swing_need']:.1f}, given "
                     f"stock {s['swing_give']:.1f} / model {m['swing_give']:.1f}; median (given - needed) stock "
                     f"{s['over_turn']:+.1f} / model {m['over_turn']:+.1f} deg.")
        notes += ["", "| object | frames | roll frames | median error stock / model | roll error stock / model | "
                  "roll ratio stock / model | same sign stock / model |", "|---|---|---|---|---|---|---|"]
        for o in ts:
            a, b = ts[o], tm.get(o, {k: float("nan") for k in ts[o]})
            notes.append(f"| {o} | {a['frames']} | {a['roll_frames']} | {a['median_err']:.1f} / {b['median_err']:.1f} | "
                         f"{a['roll_err']:.1f} / {b['roll_err']:.1f} | {a['roll_ratio']:.2f} / {b['roll_ratio']:.2f} | "
                         f"{a['same_sign']:.2f} / {b['same_sign']:.2f} |")
        b2 = os.path.join(stock_dir, "hot3d_roll2d", "summary.json")
        if os.path.exists(b2):
            z = json.load(open(b2))["swap"]
            notes.append(f"\nBaseline, stock + 2D twist (train/roll2d.py, swing kept): roll error {z['roll_err']:.2f}, "
                         f"median error {z['median_err']:.2f}; dropped if roll error > 15 deg: "
                         f"{'DROPPED' if z['roll_err'] > 15 else 'kept'}.")
        # large-turn sub-claim: secondary, reported below the table; it never enters `rows` (the go/no-go)
        sb, mb, pb = bin_stats(SR), bin_stats(MR), paired_bins(SR, MR)
        lt, claim = large_turn_lines(sb, mb, pb)
        if "pturn" not in SR[0] or "pturn" not in MR[0]:
            lt.append("Per-frame rows without the predicted turn: ratios are NaN; re-run evaluate.py --what hot3d.")
        notes += [""] + lt
        json.dump({"stock": sb, "model": mb, "paired": pb, "claim": claim},
                  open(os.path.join(run_dir, "eval", "hot3d_bins.json"), "w"), indent=1)
    sp = os.path.join(stock_dir, "sim_precondition.md")
    if os.path.exists(sp):
        notes += ["", open(sp).read().rstrip()]
    lines = ["| rule | stock | model | result | threshold |", "|---|---|---|---|---|"]
    lines += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
    txt = "\n".join(lines + ([""] + notes if notes else []))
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
    ap.add_argument("--stored_stock", action="store_true")
    ap.add_argument("--clip_motion", action="store_true")
    ap.add_argument("--trackhead_chunk", type=int, default=64, help="E0b: query points per track-head pass (OOM: 16)")
    a = ap.parse_args(argv)
    if a.stop_rules:
        return stop_rules(a.stock, a.run)
    if a.clip_motion:
        out = clip_motion(a.data_root)
        print(json.dumps(out, indent=1))
        return out
    if a.stored_stock:
        out = stored_stock_check(a.data_root)[0]
        print(json.dumps(out, indent=1))
        print("\n| true turn (deg) | frames | median error | share > 30 deg | mean error | predicted / true turn |")
        for b in out["bins"]:
            print(f"| {b['bin']} | {b['frames']} | {b['median']:.1f} | {b['over30']:.1f}% | {b['mean']:.1f} | "
                  f"{b['ratio']:.2f} |")
        for k, m in out["motion"].items():
            print(f"{k}: {m['clips']} clips, median path / max turn {m['path_over_max_median']:.2f}, frames > 90 deg "
                  f"{m['over90_share']:.1f}%")
        return out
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
            if a.model == "stock":  # sim precondition of the large-turn readout (ledger 2026-12-12 18:12 ET)
                summ["sim_precondition"], txt = sim_precondition(summ["val"]["bins"], a.data_root)
                open(os.path.join(a.out, "sim_precondition.md"), "w").write(txt + "\n")
                print(txt, flush=True)
        if "val_holes" in what:
            summ["val_holes"] = eval_val(m, a.out, device, a.data_root, holes=True)
        if "tum" in what:
            summ["tum"] = eval_tum(m, device, a.tum_root)
        json.dump(summ, open(sp, "w"), indent=1)
        del m
        torch.cuda.empty_cache()
    if "trackhead" in what:  # baseline E0b (stock only; before hot3d, whose res_driver patches resize to 336 globally)
        import trackhead as TH
        summ["hot3d_trackhead"] = TH.eval_trackhead(a.out, a.trackhead_chunk)
        json.dump(summ, open(sp, "w"), indent=1)
        torch.cuda.empty_cache()
    if "hot3d" in what:
        summ["hot3d"] = eval_hot3d(a.model, a.ckpt, a.out)
        if a.model == "stock":
            summ["hot3d_ledger_reference"] = STOCK_HOT3D_336
    json.dump(summ, open(sp, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
