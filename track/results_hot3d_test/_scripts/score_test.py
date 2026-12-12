"""Score E0 - stock VGGT-1B (no training) on the frozen HOT3D test split - on the Mac, from the pulled files alone.

  .venv-sim/bin/python track/results_hot3d_test/_scripts/score_test.py [--boot 2000]

Reads (paths relative to the project root, found from this script's location; no runtime access):
  track/results_hot3d_test/split.json                     frozen split (recording of every test clip)
  track/results_hot3d_test/_runtime_logs/clip_rows/*.json converter rows (selection + checks) per clip
  track/results_hot3d_test/_runtime_logs/timings.jsonl    one line per VGGT call
  track/results_hot3d_test/<mode>/<track>/vggt_<mode>*/pred.json
  data/hot3d_scans_test/<track>/gt.json
Writes into track/results_hot3d_test/: selection.csv, checks.csv, scores_per_frame.jsonl, summary_table.md,
summary_by_true_angle.md, summary_by_coverage.md, summary_by_object.md, summary_position.md (each with a .json),
timing_summary.json.

Method (per pred file = one track in one input mode; frame 0 is the anchor and is left out of every statistic):
- Rotation: track/score.py score_pred, unchanged. Truth R_rel_cam[k] = R_cam_obj[k] R_cam_obj[0]^T (gt.json);
  estimate R_hat_k = R_pred[k] R_pred[0]^T; error = geodesic angle between them (deg).
  Predict-no-rotation baseline: R_hat_k = I, error = angle of R_rel_cam[k] (= the true turn since frame 0).
- Position (score.py position_errors, unchanged): p_k = object centre (mesh bounding-box centre) in camera k,
  from gt T_cam_obj[k]. VGGT's relative transform (R_hat_k, t_hat_k = t_pred[k] - R_hat_k t_pred[0], model units)
  moves the frame-0 centre to p_hat_k = R_hat_k p_0 + s t_hat_k, with ONE scale s per track and mode fitted by least
  squares over frames 1..49 against the truth: s = sum_k t_hat_k.(p_k - R_hat_k p_0) / sum_k |t_hat_k|^2. The error
  |p_hat_k - p_k| is the error of the object's translation since frame 0 in the camera frame (p_hat_k - p_0 vs
  p_k - p_0). The scale uses ground truth, so this is the best a single scale can do. Reported in cm and as a
  share of the track's true path length L = sum_{k=1..49} |p_k - p_{k-1}| (camera frame, all 50 frames).
  Predict-no-motion baseline: p_hat_k = p_0, error |p_k - p_0|.
- Bins: true turn since frame 0 (<15, 15-45, 45-90, >90 deg); hand coverage = 1 - visibilities_modeled (the share
  of the object hidden by anything HOT3D models: hands, other objects, the fisheye vignette) in 0-10, 10-30, 30-50,
  >50 %.
- 95 % intervals: percentile bootstrap over whole recordings (resample the recordings present in the group with
  replacement, pool all their frames, recompute the statistic), --boot resamples, numpy default_rng(0).
"""
import argparse, csv, glob, json, os, sys
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(P, "track"))
import score as SC  # noqa: E402

R = os.path.join(P, "track", "results_hot3d_test")
SCANS = os.path.join(P, "data", "hot3d_scans_test")
LOGS = os.path.join(R, "_runtime_logs")
MODES = ["raw", "object", "object_crop"]
MODE_NAME = {"raw": "raw frames", "object": "object only (white fill)", "object_crop": "object, re-aimed crop"}
TURN_BINS = [(0, 15, "< 15 deg"), (15, 45, "15-45 deg"), (45, 90, "45-90 deg"), (90, 181, "> 90 deg")]
COV_BINS = [(0.0, 0.10, "0-10 %"), (0.10, 0.30, "10-30 %"), (0.30, 0.50, "30-50 %"), (0.50, 1.01, "> 50 %")]


def binname(v, bins):
    return next(n for lo, hi, n in bins if lo <= v < hi)


# ------------------------------------------------------------------ csvs
def write_csvs(used):
    sel_cols = ["clip", "recording", "track_id", "object_name", "object_bop_id", "status", "reasons", "rot_world_max_deg",
                "frames_with_modal_mask", "frames_with_visibility", "bbox_short_min_px"]
    chk_cols = ["track_id", "object_name", "check_a_iou_median", "check_a_iou_p10", "check_a_iou_min", "check_a_pass",
                "check_b_max_err_deg", "check_b_pass", "check_b_world_max_err_deg", "hidden_mean", "hidden_max",
                "rel_angle_max_deg", "head_rotation_max_deg", "bbox_short_min_px", "object_px_min", "used"]
    split = json.load(open(os.path.join(R, "split.json")))
    rec_of = {c: r for r, v in split["test"]["recordings"].items() for c in v["clips"]}
    docs = {json.load(open(p))["clip"]: json.load(open(p)) for p in glob.glob(os.path.join(LOGS, "clip_rows", "*.json"))}
    n_sel = n_chk = 0
    with open(os.path.join(R, "selection.csv"), "w", newline="") as fs, open(os.path.join(R, "checks.csv"), "w", newline="") as fc:
        ws, wc = csv.DictWriter(fs, sel_cols, extrasaction="ignore"), csv.DictWriter(fc, chk_cols, extrasaction="ignore")
        ws.writeheader()
        wc.writeheader()
        for c in sorted(docs):
            rec = rec_of[int(c.split("-")[1])]
            for r in docs[c]["rows"]:
                ok = r.get("qualifies") and r.get("check_a_pass") and r.get("check_b_pass")
                st = ("used" if r["track_id"] in used else "passed, not run") if ok else (
                    "failed converter check" if r.get("qualifies") else "rejected")
                ws.writerow({**r, "recording": rec, "status": st})
                n_sel += 1
                if r.get("qualifies"):
                    wc.writerow({**r, "used": r["track_id"] in used})
                    n_chk += 1
    info = [d["info"] for d in docs.values()]
    out = {"clips_converted": len(docs), "clips_in_split": split["test"]["n_clips"], "candidates": n_sel,
           "qualified": n_chk, "passed_both_checks": sum(1 for d in docs.values() for r in d["rows"]
                                                         if r.get("qualifies") and r.get("check_a_pass") and r.get("check_b_pass")),
           "selftest_undistort_max_abs_diff": max(((i.get("selftest_undistort") or {}).get("max_abs_diff", 0) for i in info), default=None),
           "calib_projection_params_max_abs_diff": max((i.get("calib_projection_params_max_abs_diff", 0) for i in info), default=None)}
    json.dump(out, open(os.path.join(R, "clips_summary.json"), "w"), indent=1)
    return out, rec_of


# ------------------------------------------------------------------ per frame
def per_frame(rec_of):
    rows, missing = [], []
    tracks = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(SCANS, "*", "gt.json")))
    for tid in tracks:
        gt = json.load(open(os.path.join(SCANS, tid, "gt.json")))
        src = gt["source"]
        p = np.array([np.array(f["T_cam_obj"])[:3, 3] for f in gt["frames"]])
        L = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        for m in MODES:
            fs = glob.glob(os.path.join(R, m, tid, f"vggt_{m}*", "pred.json"))
            if len(fs) != 1:
                missing.append({"track_id": tid, "mode": m, "pred_files": len(fs)})
                continue
            for ln in SC.score_pred(fs[0], os.path.join(SCANS, tid)):
                k = ln["frame"]
                fr = gt["frames"][k]
                vp = fr.get("visibility_predicted")
                pe = None if ln["pos_err_mm"] is None else ln["pos_err_mm"] / 10
                nm = ln["true_obj_disp_mm"] / 10
                rows.append({
                    "mode": m, "track_id": tid, "frame": k, "clip": src["clip"],
                    "recording": rec_of[int(src["clip"].split("-")[1])], "participant": src["participant_id"],
                    "object": src["object_name"], "true_turn_deg": ln["true_rel_angle_deg"],
                    "hand_coverage": ln["hand_coverage"], "hidden_predicted": None if vp is None else 1 - vp,
                    "rot_err_deg": ln["err_deg"], "norot_err_deg": ln["true_rel_angle_deg"],
                    "pos_err_cm": pe, "nomotion_pos_err_cm": nm, "true_path_len_cm": 100 * L,
                    "pos_err_share_of_path": None if pe is None or L == 0 else pe / (100 * L),
                    "nomotion_share_of_path": nm / (100 * L) if L else None,
                    "true_obj_dist_cm": ln["true_obj_dist_mm"] / 10, "pos_scale_m_per_unit": ln["pos_scale_m_per_unit"],
                    "missing": ln["missing"], "pred_file": ln["pred_file"]})
    with open(os.path.join(R, "scores_per_frame.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows, missing, tracks


# ------------------------------------------------------------------ statistics
STATS = {
    "rot_median_deg": lambda g: np.median(g["rot"]),
    "rot_share_gt30": lambda g: np.mean(g["rot"] > 30),
    "norot_median_deg": lambda g: np.median(g["norot"]),
    "norot_share_gt30": lambda g: np.mean(g["norot"] > 30),
    "ratio_of_medians": lambda g: np.median(g["rot"]) / np.median(g["norot"]),
    "pos_median_cm": lambda g: np.nanmedian(g["pos"]),
    "pos_share_path_median": lambda g: np.nanmedian(g["pshare"]),
    "nomotion_median_cm": lambda g: np.nanmedian(g["nm"]),
    "nomotion_share_path_median": lambda g: np.nanmedian(g["nmshare"]),
}


def arrays(rows):
    ok = [r for r in rows if r["frame"] > 0 and not r["missing"]]
    f = lambda key: np.array([np.nan if r[key] is None else r[key] for r in ok], float)  # noqa: E731
    return {"rot": f("rot_err_deg"), "norot": f("norot_err_deg"), "pos": f("pos_err_cm"),
            "pshare": f("pos_err_share_of_path"), "nm": f("nomotion_pos_err_cm"), "nmshare": f("nomotion_share_of_path")}


def summarize(rows, B, rng):
    rows = [r for r in rows if r["frame"] > 0]
    by_rec = {}
    for r in rows:
        by_rec.setdefault(r["recording"], []).append(r)
    recs = sorted(by_rec)
    arr = {k: arrays(v) for k, v in by_rec.items()}
    full = arrays(rows)
    out = {"n_tracks": len({r["track_id"] for r in rows}), "n_frames": len(full["rot"]), "n_recordings": len(recs),
           "n_missing_frames": sum(r["missing"] for r in rows)}
    for k, fn in STATS.items():
        out[k] = float(fn(full)) if len(full["rot"]) else None
    if not len(full["rot"]):
        return out
    boots = {k: [] for k in STATS}
    for _ in range(B):
        pick = rng.integers(0, len(recs), len(recs))
        g = {key: np.concatenate([arr[recs[i]][key] for i in pick]) for key in full}
        for k, fn in STATS.items():
            boots[k].append(fn(g))
    for k in STATS:
        b = np.array(boots[k], float)
        out[k + "_ci95"] = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
    return out


def fmt(s, k, nd=1, pct=False):
    if s.get(k) is None:
        return "-"
    m = 100 if pct else 1
    v = f"{m * s[k]:.{nd}f}"
    ci = s.get(k + "_ci95")
    return v + (f" [{m * ci[0]:.{nd}f}, {m * ci[1]:.{nd}f}]" if ci else "")


ROT_HEAD = ("| tracks | frames | recordings | VGGT median (deg) | VGGT > 30 deg (%) | no-rotation median (deg) | "
            "no-rotation > 30 deg (%) | ratio of medians |")
ROT_SEP = "|---|---|---|---|---|---|---|---|"


def rot_cells(s):
    return (f"| {s['n_tracks']} | {s['n_frames']} | {s['n_recordings']} | {fmt(s, 'rot_median_deg')} | "
            f"{fmt(s, 'rot_share_gt30', 1, True)} | {fmt(s, 'norot_median_deg')} | {fmt(s, 'norot_share_gt30', 1, True)} | "
            f"{fmt(s, 'ratio_of_medians', 2)} |")


def grouped(rows, key, order, B, rng, mode_first=True):
    out = []
    for m in MODES:
        for g in order:
            sub = [r for r in rows if r["mode"] == m and key(r) == g]
            if sub:
                out.append({"mode": m, "group": g, **summarize(sub, B, rng)})
    return out


def write_md(name, title, intro, sections):
    L = [f"# {title}", "", intro, ""]
    for head, lines in sections:
        L += [f"## {head}", ""] + lines + [""]
    open(os.path.join(R, name), "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    B = a.boot
    tracks_with_gt = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(SCANS, "*", "gt.json")))
    used = {t for t in tracks_with_gt if all(glob.glob(os.path.join(R, m, t, f"vggt_{m}*", "pred.json")) for m in MODES)}
    csv_info, rec_of = write_csvs(used)
    rows, missing, tracks = per_frame(rec_of)
    print(f"[score_test] {len(tracks)} tracks with gt, {len(used)} with all three modes, {len(rows)} per-frame rows, "
          f"missing pred files {len(missing)}", flush=True)
    intro = (f"Stock VGGT-1B (no training), bf16, 50 frames, on the frozen HOT3D test split (split.json). {len(used)} tracks "
             f"from {len({rec_of[int(t.split('_obj')[0].split('-')[1])] for t in used})} recordings. Frames 1-49 of each track "
             "(frame 0 is the anchor). Brackets: 95 % interval from resampling whole recordings "
             f"({B} resamples). Method: see _scripts/score_test.py docstring.")
    rng = np.random.default_rng(0)
    # main table + per participant
    main_rows = [{"mode": m, **summarize([r for r in rows if r["mode"] == m], B, rng)} for m in MODES]
    parts = sorted({r["participant"] for r in rows})
    part_rows = grouped(rows, lambda r: r["participant"], parts, B, rng)
    L1 = ["| input mode " + ROT_HEAD, "|---" + ROT_SEP] + [f"| {MODE_NAME[s['mode']]} " + rot_cells(s) for s in main_rows]
    L2 = ["| input mode | participant " + ROT_HEAD, "|---|---" + ROT_SEP] + \
         [f"| {MODE_NAME[s['mode']]} | {s['group']} " + rot_cells(s) for s in part_rows]
    write_md("summary_table.md", "E0: stock VGGT on the HOT3D test split - rotation error", intro,
             [("All test tracks", L1), ("By participant", L2)])
    json.dump({"all": main_rows, "by_participant": part_rows}, open(os.path.join(R, "summary_table.json"), "w"), indent=1)
    # true turn bins
    turn_rows = grouped(rows, lambda r: binname(r["true_turn_deg"], TURN_BINS), [b[2] for b in TURN_BINS], B, rng)
    write_md("summary_by_true_angle.md", "E0: rotation error by true turn since frame 0", intro,
             [("Binned per frame by the true rotation since frame 0 (camera frame)",
               ["| input mode | true turn " + ROT_HEAD, "|---|---" + ROT_SEP] +
               [f"| {MODE_NAME[s['mode']]} | {s['group']} " + rot_cells(s) for s in turn_rows])])
    json.dump(turn_rows, open(os.path.join(R, "summary_by_true_angle.json"), "w"), indent=1)
    # coverage bins
    cov_rows = grouped(rows, lambda r: binname(r["hand_coverage"], COV_BINS), [b[2] for b in COV_BINS], B, rng)
    write_md("summary_by_coverage.md", "E0: rotation error by how much of the object is hidden", intro +
             " Hidden share = 1 - visibilities_modeled (hands, other objects and the fisheye vignette; not arms).",
             [("Binned per frame by hidden share", ["| input mode | hidden share " + ROT_HEAD, "|---|---" + ROT_SEP] +
               [f"| {MODE_NAME[s['mode']]} | {s['group']} " + rot_cells(s) for s in cov_rows])])
    json.dump(cov_rows, open(os.path.join(R, "summary_by_coverage.json"), "w"), indent=1)
    # objects
    objs = sorted({r["object"] for r in rows})
    obj_rows = grouped(rows, lambda r: r["object"], objs, B, rng)
    write_md("summary_by_object.md", "E0: rotation error by object", intro +
             " Intervals for objects seen in one recording are degenerate (a single cluster).",
             [("By object", ["| input mode | object " + ROT_HEAD, "|---|---" + ROT_SEP] +
               [f"| {MODE_NAME[s['mode']]} | {s['group']} " + rot_cells(s) for s in obj_rows])])
    json.dump(obj_rows, open(os.path.join(R, "summary_by_object.json"), "w"), indent=1)
    # position
    PH = ("| tracks | frames | VGGT median (cm) | VGGT median / path length | no-motion median (cm) | "
          "no-motion median / path length |")
    pc = lambda s: (f"| {s['n_tracks']} | {s['n_frames']} | {fmt(s, 'pos_median_cm', 2)} | "  # noqa: E731
                    f"{fmt(s, 'pos_share_path_median', 3)} | {fmt(s, 'nomotion_median_cm', 2)} | "
                    f"{fmt(s, 'nomotion_share_path_median', 3)} |")
    pos_cov = cov_rows
    pos_turn = turn_rows
    meth = ("Object centre's translation since frame 0 in the camera frame. VGGT's relative transform moves the frame-0 "
            "centre to p_hat_k = R_hat_k p_0 + s t_hat_k, with one scale s per track and mode fitted by least squares over "
            "frames 1-49 against the truth (track/score.py position_errors, unchanged); error = |p_hat_k - p_k|. Share = "
            "error / the track's true path length (sum of frame-to-frame centre moves in the camera frame over all 50 "
            "frames). No-motion baseline: p_hat_k = p_0. The scale uses ground truth, so this is the best one scale can do.")
    write_md("summary_position.md", "E0: position error (scale fitted per track)", intro + "\n\n" + meth,
             [("All test tracks", ["| input mode " + PH, "|---|---|---|---|---|---|---|"] +
               [f"| {MODE_NAME[s['mode']]} " + pc(s) for s in main_rows]),
              ("By hidden share", ["| input mode | hidden share " + PH, "|---|---|---|---|---|---|---|---|"] +
               [f"| {MODE_NAME[s['mode']]} | {s['group']} " + pc(s) for s in pos_cov]),
              ("By true turn", ["| input mode | true turn " + PH, "|---|---|---|---|---|---|---|---|"] +
               [f"| {MODE_NAME[s['mode']]} | {s['group']} " + pc(s) for s in pos_turn])])
    timing()
    json.dump({"csv": csv_info, "missing_pred_files": missing, "tracks_scored": sorted(used), "boot": B},
              open(os.path.join(R, "score_info.json"), "w"), indent=1)
    print(open(os.path.join(R, "summary_table.md")).read())
    print(open(os.path.join(R, "summary_position.md")).read().split("## By hidden")[0])


def timing():
    p = os.path.join(LOGS, "timings.jsonl")
    if not os.path.exists(p):
        return
    recs = {}
    for s in open(p):
        x = json.loads(s)
        recs[(x["track_id"], x["mode"])] = x  # last record per call
    recs = list(recs.values())
    q = lambda v, k: float(np.percentile(v, k)) if len(v) else None  # noqa: E731
    out = {"n_calls": len(recs), "by_mode": {}}
    for m in MODES:
        r = [x for x in recs if x["mode"] == m]
        mw = np.array([x["model_wall_s"] for x in r])
        out["by_mode"][m] = {"calls": len(r), "frames": sorted({x["n_frames"] for x in r}),
                             "model_s_median": q(mw, 50), "model_s_max": float(mw.max()) if len(mw) else None,
                             "peak_alloc_mib_max": max((x["peak_gpu_mem_mib"] for x in r), default=None),
                             "prep_s_median": q(np.array([x["prep_s"] for x in r]), 50),
                             "loader_replica_max_abs_diff": max((x["checks"]["preprocess_replica_max_abs_diff"] for x in r), default=None),
                             "frame0_offset_deg_max": max((x["frame0_offset_deg"] for x in r), default=None)}
    ends = sorted(x["end_epoch"] for x in recs)
    if len(ends) > 1:
        out["wall_between_calls_s_median"] = q(np.diff(ends), 50)
        out["model_s_sum_h"] = float(sum(x["model_wall_s"] for x in recs) / 3600)
        out["first_end_epoch"], out["last_end_epoch"] = ends[0], ends[-1]
    json.dump(out, open(os.path.join(R, "timing_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
