"""Score pred.json files against a scan's gt.json.

  .venv-sim/bin/python track/score.py --pred track/out/demo_scan/*/pred.json --out track/results/scores.jsonl
  .venv-sim/bin/python track/score.py --from_results track/results/scores.jsonl     # summary from the lines only

Writes one JSON line per frame. The printed summary is computed only from those lines, so every report
can be re-derived from the results file (see --from_results).

What is compared (the gauge): for frame k the estimate is re-anchored at frame 0,
    R_hat_k = R_pred[k] @ R_pred[0]^T,
and the error is the geodesic angle between R_hat_k and the true R_rel_cam[k] (gt R_rel_cam[0] = I).
So err_deg at frame k is the error of the relative rotation between frame 0 and frame k, in the camera
frame. Frame 0 always scores 0 and is excluded from the summary statistics.

Position and full pose (only for pred files that carry the optional t_rel_cam). The prediction is
re-anchored at frame 0 in the same way, t_hat_k = t_pred[k] - R_hat_k t_pred[0]. The scored point is the
gt object origin (mesh bounding-box centre), true camera-frame position p_k = T_cam_obj[k][:3, 3]. Its
frame-0 position p_0 is given to the prediction (the same frame-0 gauge as for rotation), so the predicted
position at frame k is
    p_hat_k = R_hat_k p_0 + s t_hat_k,
with ONE scale s per pred file (metres per model unit), fitted by least squares on frames 1..N-1 that
have both rotation and translation:
    s = sum_k t_hat_k . (p_k - R_hat_k p_0) / sum_k |t_hat_k|^2.
This scale uses ground truth: it is the best single scale the file could be given, so the position error
is what remains after the one unknown that VGGT cannot output (metric scale) is set optimally.
  pos_err_mm   |p_hat_k - p_k| in millimetres;  pos_err_frac = that / |p_k| (camera-to-object distance)
  add_mm       full-pose error: mean over gt sample_points_obj of the distance between each point as
               predicted (R_hat_k q_0 + s t_hat_k, q_0 = the point in camera 0) and its true position
               (the ADD metric of 6D pose estimation); add_frac = that / |p_k|
  true_obj_disp_mm  |p_k - p_0|: how far the object centre truly moved. In the sim scans it is 0 (the
               object turns about its own centre), so a prediction of "no motion" scores pos_err 0 there;
               add_mm is the number that also checks the turn.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

MAX_THRESH_DEG = 10.0
MEDIAN_THRESH_DEG = 3.0


def score_pred(pred_path, scan_dir=None):
    """Return the per-frame result lines for one pred.json."""
    doc = C.read_pred(pred_path)
    scan_dir = scan_dir or C.resolve_path(doc["scan_dir"])
    gt = C.load_gt(scan_dir)
    frames = gt["frames"]
    if doc["n_frames"] != len(frames):
        raise ValueError(f"{pred_path}: {doc['n_frames']} frames, gt has {len(frames)}")
    R_pred, conf = C.pred_rotations(doc)
    R_gt = np.array([f["R_rel_cam"] for f in frames])
    ok0 = not np.isnan(R_pred[0]).any()
    anchor = R_pred[0] if ok0 else np.full((3, 3), np.nan)
    off0 = float(C.angle_deg(anchor)) if ok0 else None
    extras = {fr["index"]: fr.get("extra") for fr in doc["frames"]}
    t_pred = C.pred_translations(doc)
    pos = position_errors(R_pred, t_pred, gt) if t_pred is not None else None
    p_gt = np.array([np.array(f["T_cam_obj"])[:3, 3] for f in frames])
    lines = []
    for k, fr in enumerate(frames):
        missing = (not ok0) or np.isnan(R_pred[k]).any()
        err = None if missing else float(C.angle_between_deg(R_pred[k] @ anchor.T, R_gt[k]))
        dist = float(np.linalg.norm(p_gt[k]))
        pe, ad = (None, None) if pos is None else (pos["pos_err_m"][k], pos["add_m"][k])
        lines.append({
            "scan_id": doc["scan_id"], "frame": k, "t_s": fr["t_s"],
            "true_turn_deg": fr["turn_deg"], "true_rel_angle_deg": float(C.angle_deg(R_gt[k])),
            "hand_coverage": fr["hand_coverage"],
            "err_deg": err, "missing": bool(missing),
            "method": doc["method"], "settings": doc["settings"], "settings_hash": doc["settings_hash"],
            "confidence": None if np.isnan(conf[k]) else float(conf[k]),
            "extra": extras.get(k),
            "pred_frame0_offset_deg": off0,
            "pred_file": C.portable_path(pred_path),
            "true_obj_dist_mm": 1e3 * dist, "true_obj_disp_mm": 1e3 * float(np.linalg.norm(p_gt[k] - p_gt[0])),
            "pos_err_mm": None if pe is None else 1e3 * pe, "pos_err_frac": None if pe is None else pe / dist,
            "add_mm": None if ad is None else 1e3 * ad, "add_frac": None if ad is None else ad / dist,
            "pos_scale_m_per_unit": None if pos is None else pos["scale"],
            "pos_scale_n_frames": None if pos is None else pos["n_fit"],
        })
    return lines


def position_errors(R_pred, t_pred, gt, scale=None):
    """Per-frame object-centre error and ADD (metres) after one least-squares scale per file (see top);
    `scale` (metres per model unit) replaces the fit when given (tests only)."""
    frames = gt["frames"]
    N = len(frames)
    T = np.array([f["T_cam_obj"] for f in frames], float)
    p = T[:, :3, 3]
    P = np.array(gt["object"]["sample_points_obj"], float)
    ok = ~(np.isnan(R_pred).reshape(N, -1).any(1) | np.isnan(t_pred).any(1))
    out = {"scale": None, "n_fit": 0, "pos_err_m": [None] * N, "add_m": [None] * N}
    if not ok[0]:
        return out
    Rh = R_pred @ R_pred[0].T
    th = t_pred - Rh @ t_pred[0]
    d = p - Rh @ p[0]
    fit = ok.copy()
    fit[0] = False
    den = float(np.sum(th[fit] ** 2))
    s = float(np.sum(th[fit] * d[fit]) / den) if den > 0 else 0.0
    s = s if scale is None else float(scale)
    q0 = P @ T[0, :3, :3].T + p[0]
    for k in np.nonzero(ok)[0]:
        out["pos_err_m"][k] = float(np.linalg.norm(Rh[k] @ p[0] + s * th[k] - p[k]))
        out["add_m"][k] = float(np.linalg.norm(q0 @ Rh[k].T + s * th[k] - (P @ T[k, :3, :3].T + p[k]), axis=1).mean())
    out.update(scale=s, n_fit=int(fit.sum()))
    return out


def run_summary(lines, max_thresh=MAX_THRESH_DEG, median_thresh=MEDIAN_THRESH_DEG):
    """One summary row per (scan, method, settings); uses only result lines; frame 0 excluded."""
    groups = {}
    for ln in lines:
        groups.setdefault((ln["scan_id"], ln["method"], ln["settings_hash"]), []).append(ln)
    rows = []
    for (scan, method, sh), g in sorted(groups.items()):
        g = [x for x in g if x["frame"] != 0]
        errs = np.array([x["err_deg"] for x in g if x["err_deg"] is not None], float)
        n_miss = sum(x["missing"] for x in g)
        n_flag = sum(bool((x.get("extra") or {}).get("flag")) for x in g)
        if len(errs):
            med, mean, p90, mx = (float(np.median(errs)), float(errs.mean()), float(np.percentile(errs, 90)),
                                  float(errs.max()))
        else:
            med = mean = p90 = mx = None
        usable = bool(n_miss == 0 and len(errs) > 0 and mx <= max_thresh and med <= median_thresh)
        tag = os.path.basename(os.path.dirname(g[0]["pred_file"])) if g else ""
        rows.append({"scan_id": scan, "method": method, "settings_hash": sh, "tag": tag, "n_frames": len(g),
                     "n_missing": int(n_miss), "median_err_deg": med, "mean_err_deg": mean,
                     "p90_err_deg": p90, "max_err_deg": mx,
                     "share_le_3deg": float(np.mean(errs <= 3.0)) if len(errs) else None,
                     "share_le_10deg": float(np.mean(errs <= 10.0)) if len(errs) else None,
                     "usable": usable, "n_flagged": int(n_flag)})
        for key in ("pos_err_mm", "pos_err_frac", "add_mm", "add_frac"):  # position: only files with t_rel_cam
            v = np.array([x[key] for x in g if x.get(key) is not None], float)
            rows[-1][f"median_{key}"] = float(np.median(v)) if len(v) else None
            rows[-1][f"max_{key}"] = float(v.max()) if len(v) else None
        rows[-1]["pos_scale_m_per_unit"] = g[0].get("pos_scale_m_per_unit") if g else None
        rows[-1]["max_true_obj_disp_mm"] = max((x["true_obj_disp_mm"] for x in g
                                                if x.get("true_obj_disp_mm") is not None), default=None)
    return rows


def method_summary(rows):
    out = {}
    for r in rows:
        out.setdefault((r["method"], r["settings_hash"]), []).append(r)
    res = []
    for (m, sh), g in sorted(out.items()):
        meds = [r["median_err_deg"] for r in g if r["median_err_deg"] is not None]
        res.append({"method": m, "settings_hash": sh, "n_scans": len(g),
                    "n_usable": int(sum(r["usable"] for r in g)),
                    "median_of_scan_medians_deg": float(np.median(meds)) if meds else None,
                    "worst_scan_max_deg": max((r["max_err_deg"] for r in g if r["max_err_deg"] is not None),
                                              default=None)})
    return res


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def print_summary(rows, max_thresh=MAX_THRESH_DEG, median_thresh=MEDIAN_THRESH_DEG, file=sys.stdout):
    print(f"per scan (frames 1..N-1; usable = max <= {max_thresh} deg and median <= {median_thresh} deg, "
          f"no missing frames)", file=file)
    hdr = f"{'scan':<20} {'method':<34} {'output folder':<30} {'n':>3} {'median':>8} {'mean':>8} {'p90':>8} " \
          f"{'max':>8} {'<=3':>5} {'<=10':>5} {'usable':>6} {'flag':>4}"
    print(hdr, file=file)
    for r in rows:
        print(f"{r['scan_id'][:20]:<20} {r['method'][:34]:<34} {r['tag'][:30]:<30} {r['n_frames']:>3} "
              f"{fmt(r['median_err_deg']):>8} {fmt(r['mean_err_deg']):>8} {fmt(r['p90_err_deg']):>8} "
              f"{fmt(r['max_err_deg']):>8} {fmt(r['share_le_3deg'], 2):>5} {fmt(r['share_le_10deg'], 2):>5} "
              f"{str(r['usable']):>6} {r['n_flagged']:>4}", file=file)
    pr = [r for r in rows if r.get("median_pos_err_mm") is not None]
    if pr:
        print("\nposition (files with t_rel_cam; one least-squares scale per file against gt, frame-0 position "
              "given; frac = share of the camera-to-object distance; ADD = mean object-point error)", file=file)
        print(f"{'scan':<20} {'method':<34} {'output folder':<30} {'scale m/unit':>12} {'pos med mm':>10} "
              f"{'pos max mm':>10} {'pos max frac':>12} {'ADD med mm':>10} {'ADD max mm':>10} {'true move mm':>12}",
              file=file)
        for r in pr:
            print(f"{r['scan_id'][:20]:<20} {r['method'][:34]:<34} {r['tag'][:30]:<30} "
                  f"{fmt(r['pos_scale_m_per_unit'], 4):>12} {fmt(r['median_pos_err_mm']):>10} "
                  f"{fmt(r['max_pos_err_mm']):>10} {fmt(r['max_pos_err_frac'], 5):>12} {fmt(r['median_add_mm']):>10} "
                  f"{fmt(r['max_add_mm']):>10} {fmt(r['max_true_obj_disp_mm']):>12}", file=file)
    ms = method_summary(rows)
    if len(ms) < len(rows):
        print("\nper method (across scans)", file=file)
        for m in ms:
            print(f"{m['method'][:34]:<34} {m['settings_hash']:<10} scans {m['n_scans']:>3}  usable "
                  f"{m['n_usable']:>3}  median of scan medians {fmt(m['median_of_scan_medians_deg'])}  "
                  f"worst max {fmt(m['worst_scan_max_deg'])}", file=file)


def read_results(paths):
    lines = []
    for p in paths:
        with open(p) as f:
            lines += [json.loads(s) for s in f if s.strip()]
    return lines


def write_lines(lines, out, append=False):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "a" if append else "w") as f:
        for ln in lines:
            f.write(json.dumps(ln, default=C._json_default) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", nargs="*", default=[], help="pred.json files")
    p.add_argument("--scan", default=None, help="scan folder (default: scan_dir stored in each pred.json)")
    p.add_argument("--out", default=None, help="results .jsonl (one line per frame)")
    p.add_argument("--append", action="store_true", help="append to --out instead of overwriting")
    p.add_argument("--from_results", nargs="*", default=None, help="summarise existing results files only")
    p.add_argument("--summary_json", default=None, help="also write the summary rows here")
    p.add_argument("--max_thresh", type=float, default=MAX_THRESH_DEG)
    p.add_argument("--median_thresh", type=float, default=MEDIAN_THRESH_DEG)
    a = p.parse_args(argv)
    if a.from_results:
        lines = read_results(a.from_results)
    else:
        if not a.pred:
            p.error("give --pred files or --from_results")
        lines = []
        for path in a.pred:
            lines += score_pred(path, a.scan)
        if a.out:
            write_lines(lines, a.out, a.append)
            print(f"[score] wrote {len(lines)} frame lines to {a.out}")
    rows = run_summary(lines, a.max_thresh, a.median_thresh)
    print_summary(rows, a.max_thresh, a.median_thresh)
    if a.summary_json:
        C.dump_json({"rows": rows, "methods": method_summary(rows)}, a.summary_json)
    return rows


if __name__ == "__main__":
    main()
