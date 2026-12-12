"""Does object-mode VGGT read the object's position in the image as rotation evidence? (Mac, pulled files only)

For each frame k >= 1, VGGT's relative rotation (pred[k] pred[0]^T, object mode) is scored two ways:
  err      against the true R_rel_cam[k] (the scored error, same as scores_per_frame.jsonl);
  err_app  against the appearance-only rotation V_k R_rel_cam[k] V_0^T, where V_k turns the camera to look straight
           at the object's centre (same no-roll rule as track/inputs.reaim_rotation). This is the rotation a model
           would report if it judged the object only by which side it sees, ignoring where in the image it is.
bearing = angle between the object-centre directions at frames 0 and k (the part of a head turn that only moves the
object across the image). Small err_app with large err means the error comes from ignoring that shift.

  .venv-sim/bin/python track/results_g0/_scripts/bearing_check.py   (writes track/results_g0/bearing_check.json)"""
import glob, json, os
import numpy as np

P = "/Users/stevenyang/Documents/vggt"


def ang(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))


def V_of(t):
    z = np.asarray(t, float) / np.linalg.norm(t)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def one(gt_path, pred_path):
    gt, pr = json.load(open(gt_path)), json.load(open(pred_path))
    fr = gt["frames"]
    R = np.full((pr["n_frames"], 3, 3), np.nan)
    for f in pr["frames"]:
        if f.get("R_rel_cam") is not None:
            R[f["index"]] = f["R_rel_cam"]
    if np.isnan(R[0]).any():
        return []
    V0 = V_of(np.array(fr[0]["T_cam_obj"])[:3, 3])
    b0 = V0[2]
    out = []
    for k in range(1, len(fr)):
        if np.isnan(R[k]).any():
            continue
        Rt = np.array(fr[k]["R_rel_cam"])
        Vk = V_of(np.array(fr[k]["T_cam_obj"])[:3, 3])
        Rp = R[k] @ R[0].T
        out.append((ang(Rp, Rt), ang(Rp, Vk @ Rt @ V0.T), float(np.degrees(np.arccos(np.clip(b0 @ Vk[2], -1, 1)))),
                    ang(Rt, np.eye(3)), float(np.degrees(np.arccos(np.clip(Vk[2, 2], -1, 1))))))
    return out


OFF = [(0, 15), (15, 30), (30, 45), (45, 180)]


def by_offaxis(rows):
    """Median error by the object's angle from the optical axis at frame k (wide-lens stretch grows with it)."""
    a = np.array(rows)
    if not len(a):
        return None
    return {f"{lo}-{hi} deg": {"frames": int(((a[:, 4] >= lo) & (a[:, 4] < hi)).sum()),
                               "median_err": float(np.median(a[(a[:, 4] >= lo) & (a[:, 4] < hi), 0]))
                               if ((a[:, 4] >= lo) & (a[:, 4] < hi)).any() else None,
                               "median_true_turn": float(np.median(a[(a[:, 4] >= lo) & (a[:, 4] < hi), 3]))
                               if ((a[:, 4] >= lo) & (a[:, 4] < hi)).any() else None} for lo, hi in OFF}


def summ(rows):
    a = np.array(rows)
    if not len(a):
        return None
    return {"frames": len(a), "median_err": float(np.median(a[:, 0])), "share_err_gt30": float((a[:, 0] > 30).mean()),
            "median_err_app": float(np.median(a[:, 1])), "share_err_app_gt30": float((a[:, 1] > 30).mean()),
            "median_bearing_change": float(np.median(a[:, 2])), "p90_bearing_change": float(np.percentile(a[:, 2], 90)),
            "median_true_turn": float(np.median(a[:, 3])), "median_off_axis": float(np.median(a[:, 4])),
            "by_off_axis": by_offaxis(rows)}


res = {}
rows = []
for gp in sorted(glob.glob(f"{P}/data/hot3d_scans/*/gt.json")):
    tid = os.path.basename(os.path.dirname(gp))
    pp = f"{P}/track/results_hot3d/object/{tid}/vggt_object_white/pred.json"
    if os.path.exists(pp):
        rows += one(gp, pp)
res["HOT3D object"] = summ(rows)
for arm in "ABCDE":
    rows = []
    for pp in sorted(glob.glob(f"{P}/track/results_g0/object/{arm}/*/vggt_object_white/pred.json")):
        cid = pp.split("/")[-3]
        rows += one(f"{P}/sim/out/g0/{arm}/{cid}/gt.json", pp)
    res[f"sim {arm} object"] = summ(rows)

# ---- paired C vs D: same clip, same per-frame true rotation relative to the camera; D adds the head camera.
def frame_feats(arm, cid):
    gt = json.load(open(f"{P}/sim/out/g0/{arm}/{cid}/gt.json"))
    fr = gt["frames"]
    t0 = np.array(fr[0]["T_cam_obj"])[:3, 3]
    out = {}
    for k in range(1, len(fr)):
        t = np.array(fr[k]["T_cam_obj"])[:3, 3]
        head = ang(np.array(fr[k]["cam_from_world"])[:3, :3], np.array(fr[0]["cam_from_world"])[:3, :3]) \
            if "cam_from_world" in fr[k] else 0.0
        out[k] = {"head_rot": head, "off_axis": float(np.degrees(np.arccos(t[2] / np.linalg.norm(t)))),
                  "bearing": float(np.degrees(np.arccos(np.clip(t @ t0 / np.linalg.norm(t) / np.linalg.norm(t0), -1, 1)))),
                  "depth_ratio": float(np.linalg.norm(t) / np.linalg.norm(t0))}
    return out


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


sc = {}
for ln in open(f"{P}/track/results_g0/scores_per_frame.jsonl"):
    r = json.loads(ln)
    if r["mode"] == "object" and r["arm"] in ("C", "D") and r["err_deg"] is not None and r["frame"] > 0:
        sc[(r["arm"], r["clip_id"], r["frame"])] = r
pairs = []
for (arm, cid, k), r in sc.items():
    if arm == "D" and ("C", cid, k) in sc:
        pairs.append((cid, k, r["err_deg"] - sc[("C", cid, k)]["err_deg"], r["true_turn_deg"],
                      r["object_px_visible"], sc[("C", cid, k)]["object_px_visible"]))
if pairs:
    feats = {cid: frame_feats("D", cid) for cid in {p[0] for p in pairs}}
    d = np.array([p[2] for p in pairs])
    X = {"head rotation since frame 0": [feats[p[0]][p[1]]["head_rot"] for p in pairs],
         "object bearing change since frame 0": [feats[p[0]][p[1]]["bearing"] for p in pairs],
         "object angle from optical axis": [feats[p[0]][p[1]]["off_axis"] for p in pairs],
         "|log distance ratio to frame 0|": [abs(np.log(feats[p[0]][p[1]]["depth_ratio"])) for p in pairs],
         "true turn": [p[3] for p in pairs]}
    res["paired D minus C (object mode)"] = {
        "frames": len(d), "clips": len({p[0] for p in pairs}), "median_diff_deg": float(np.median(d)),
        "share_D_worse_by_10deg": float((d > 10).mean()),
        "spearman_with_diff": {k: float(np.corrcoef(ranks(np.array(v)), ranks(d))[0, 1]) for k, v in X.items()},
        "median_diff_by_head_rotation": {f"{lo}-{hi} deg": (float(np.median(d[(np.array(X['head rotation since frame 0']) >= lo) &
                                                                           (np.array(X['head rotation since frame 0']) < hi)]))
                                                     if ((np.array(X['head rotation since frame 0']) >= lo) &
                                                         (np.array(X['head rotation since frame 0']) < hi)).any() else None)
                                         for lo, hi in [(0, 5), (5, 15), (15, 30), (30, 360)]}}
json.dump(res, open(f"{P}/track/results_g0/bearing_check.json", "w"), indent=1)
print(f"{'set':16s} {'frames':>6s} {'med err':>8s} {'>30':>6s} {'med err_app':>11s} {'>30':>6s} {'med bearing':>11s} {'p90':>6s} {'med turn':>8s}")
for k, v in res.items():
    if k.startswith("paired"):
        print(k, json.dumps(v, indent=1))
    elif v:
        print(f"{k:16s} {v['frames']:6d} {v['median_err']:8.1f} {100*v['share_err_gt30']:5.1f}% {v['median_err_app']:11.1f} "
              f"{100*v['share_err_app_gt30']:5.1f}% {v['median_bearing_change']:11.1f} {v['p90_bearing_change']:6.1f} {v['median_true_turn']:8.1f}"
              f"  off-axis med {v['median_off_axis']:.1f}: " +
              "  ".join(f"{b} n={d['frames']} err={d['median_err'] if d['median_err'] is None else round(d['median_err'], 1)}"
                        f" turn={d['median_true_turn'] if d['median_true_turn'] is None else round(d['median_true_turn'], 1)}"
                        for b, d in v["by_off_axis"].items()))
