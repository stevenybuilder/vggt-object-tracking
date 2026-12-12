"""Score the simulator gate (G0) on the Mac from the pulled files alone.

  .venv-sim/bin/python track/results_g0/_scripts/score_g0.py

Reads sim/out/g0/<arm>/<clip>/gt.json (+ _render.json, _check.txt), track/results_g0/<mode>/<arm>/<clip>/vggt_*/pred.json,
track/results_g0/_runtime_logs/*, sim/out/g0/_plan/plan.json, and the HOT3D reference per-frame file
track/results_hot3d/scores_per_frame.jsonl (+ data/hot3d_scans/<twin>/gt.json for the twin check).

Scored quantity and convention are those of the HOT3D scoring (track/score.py score_pred, unchanged): the estimate is
re-anchored at frame 0, R_hat_k = R_pred[k] R_pred[0]^T, and compared with the true R_rel_cam[k] = R_cam_obj[k]
R_cam_obj[0]^T by the geodesic angle. "Predict no rotation" (R_hat_k = I) has error = angle(R_rel_cam[k]) = the true
turn since frame 0. Summaries leave frame 0 out (as the HOT3D tables do).

Writes in track/results_g0/: scores_per_frame.jsonl, summary_table.md/.json, summary_by_true_angle.md/.json,
paired_arm_differences.md/.json, checks.csv, scene_stats.md, timings_summary.json, backgrounds_manifest.csv,
verdict.json, sheets/ (6 contact sheets per arm).
"""
import csv, glob, json, os, shutil, sys
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(P, "track"))
import score as SC  # noqa: E402

R = os.path.join(P, "track", "results_g0")
SIMD = os.path.join(P, "sim", "out", "g0")
LOGS = os.path.join(R, "_runtime_logs")
HOT = os.path.join(P, "track", "results_hot3d", "scores_per_frame.jsonl")
ARMS = ["A", "B", "C", "D", "E"]
ARM_NAME = {"A": "A control (current sim)", "B": "B + small object", "C": "C + HOT3D turns",
            "D": "D + moving head camera", "E": "E + real background"}
MODES = ["object", "object_crop"]
BINS = [(0, 15, "<15 deg"), (15, 45, "15-45 deg"), (45, 90, "45-90 deg"), (90, 181, ">90 deg")]
N_BOOT = 5000


def binname(a):
    return next(n for lo, hi, n in BINS if lo <= a < hi)


def q(v, p):
    v = np.asarray(v, float)
    return float(np.percentile(v, p)) if len(v) else None


def stats(err, nr):
    err, nr = np.asarray(err, float), np.asarray(nr, float)
    if not len(err):
        return {"frames": 0}
    return {"frames": int(len(err)), "median_deg": q(err, 50), "p90_deg": q(err, 90),
            "share_gt30": float((err > 30).mean()), "norot_median_deg": q(nr, 50),
            "norot_share_gt30": float((nr > 30).mean()), "ratio_medians": q(err, 50) / q(nr, 50) if q(nr, 50) else None}


def load_plan():
    return json.load(open(os.path.join(SIMD, "_plan", "plan.json")))


def score_all(plan):
    ent = {(p["arm"], p["clip_id"]): p for p in plan["plan"]}
    lines = []
    for mode in MODES:
        for arm in ARMS:
            for pf in sorted(glob.glob(os.path.join(R, mode, arm, "*", f"vggt_{mode}_*", "pred.json"))):
                cid = pf.split(os.sep)[-3]
                e = ent[(arm, cid)]
                gt = json.load(open(os.path.join(SIMD, arm, cid, "gt.json")))
                for ln in SC.score_pred(pf):
                    k = ln["frame"]
                    lines.append({"arm": arm, "mode": mode, "clip_index": e["clip_index"], "clip_id": cid,
                                  "object": e["object"], "twin": e["twin"], "frame": k,
                                  "true_turn_deg": ln["true_rel_angle_deg"], "err_deg": ln["err_deg"],
                                  "norot_err_deg": ln["true_rel_angle_deg"], "missing": ln["missing"],
                                  "hand_coverage": ln["hand_coverage"],
                                  "object_px_visible": gt["frames"][k]["object_px_visible"],
                                  "pred_file": ln["pred_file"]})
    with open(os.path.join(R, "scores_per_frame.jsonl"), "w") as f:
        for ln in lines:
            f.write(json.dumps(ln) + "\n")
    return lines


def hot3d_ref(twins):
    """HOT3D camera-only VGGT rows (object, object_crop), all 83 tracks and the 30 twin tracks."""
    ref = {}
    for s in open(HOT):
        ln = json.loads(s)
        if ln["method"] != "vggt" or ln["frame"] == 0:
            continue
        mode = ln["pred_file"].split("/")[2]
        if mode not in MODES:
            continue
        for sub in ("all 83 tracks", "30 twin tracks"):
            if sub == "30 twin tracks" and ln["scan_id"] not in twins:
                continue
            for b in ("all", binname(ln["true_rel_angle_deg"])):
                d = ref.setdefault((sub, mode, b), {"err": [], "nr": [], "tracks": set()})
                d["err"].append(ln["err_deg"]); d["nr"].append(ln["true_rel_angle_deg"]); d["tracks"].add(ln["scan_id"])
    return {k: dict(stats(v["err"], v["nr"]), tracks=len(v["tracks"])) for k, v in ref.items()}


def group(lines):
    g = {}
    for ln in lines:
        if ln["frame"] == 0 or ln["err_deg"] is None:
            continue
        for b in ("all", binname(ln["true_turn_deg"])):
            d = g.setdefault((ln["arm"], ln["mode"], b), {"err": [], "nr": [], "clips": set()})
            d["err"].append(ln["err_deg"]); d["nr"].append(ln["norot_err_deg"]); d["clips"].add(ln["clip_index"])
    return {k: dict(stats(v["err"], v["nr"]), clips=len(v["clips"])) for k, v in g.items()}


def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def tables(lines, ref, plan):
    g = group(lines)
    n_miss = sum(1 for ln in lines if ln["frame"] and ln["err_deg"] is None)
    L = ["# G0 simulator gate: stock VGGT-1B, per-frame rotation error (frames 1..49), from scores_per_frame.jsonl", "",
         "Error = geodesic angle between VGGT's rotation since frame 0 and the true one (camera frame), same code as "
         "the HOT3D scoring. No rotation = the error of predicting no rotation (= the true turn). Ratio = median error "
         f"/ no-rotation median. Missing frames (no prediction): {n_miss}.", "",
         "| arm | input mode | clips | frames | median error (deg) | p90 (deg) | frames > 30 deg | no-rotation median (deg) "
         "| no-rotation > 30 deg | ratio of medians |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for mode in MODES:
        for arm in ARMS:
            s = g.get((arm, mode, "all"))
            if not s:
                continue
            rows.append(dict(s, arm=arm, mode=mode))
            L.append(f"| {ARM_NAME[arm]} | {mode} | {s['clips']} | {s['frames']} | {f(s['median_deg'])} | {f(s['p90_deg'])} | "
                     f"{f(100 * s['share_gt30'])} % | {f(s['norot_median_deg'])} | {f(100 * s['norot_share_gt30'])} % | "
                     f"{f(s['ratio_medians'], 2)} |")
        for sub in ("all 83 tracks", "30 twin tracks"):
            s = ref[(sub, mode, "all")]
            rows.append(dict(s, arm=f"HOT3D {sub}", mode=mode))
            L.append(f"| HOT3D, {sub} | {mode} | {s['tracks']} | {s['frames']} | {f(s['median_deg'])} | {f(s['p90_deg'])} | "
                     f"{f(100 * s['share_gt30'])} % | {f(s['norot_median_deg'])} | {f(100 * s['norot_share_gt30'])} % | "
                     f"{f(s['ratio_medians'], 2)} |")
    json.dump(rows, open(os.path.join(R, "summary_table.json"), "w"), indent=1)
    open(os.path.join(R, "summary_table.md"), "w").write("\n".join(L) + "\n")
    # by true turn
    L2 = ["# G0: error by the true turn since frame 0 (relative to the camera), frames 1..49", "",
          "HOT3D columns: VGGT on HOT3D (83 tracks, same mode, from track/results_hot3d/scores_per_frame.jsonl; "
          "matches summary_by_true_angle.md). Factor = sim median / HOT3D median (pass band for arm E object mode: "
          "0.5-2).", "",
          "| arm | input mode | true turn | clips | frames | median error (deg) | frames > 30 deg | HOT3D median (deg) | "
          "HOT3D frames > 30 deg | factor sim / HOT3D |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows2 = []
    for mode in MODES:
        for arm in ARMS:
            for _, _, b in BINS:
                s, h = g.get((arm, mode, b)), ref[("all 83 tracks", mode, b)]
                if not s:
                    L2.append(f"| {ARM_NAME[arm]} | {mode} | {b} | 0 | 0 | - | - | {f(h['median_deg'])} | "
                              f"{f(100 * h['share_gt30'])} % | - |")
                    rows2.append({"arm": arm, "mode": mode, "bin": b, "frames": 0, "hot3d_median_deg": h["median_deg"]})
                    continue
                fac = s["median_deg"] / h["median_deg"]
                rows2.append(dict(s, arm=arm, mode=mode, bin=b, hot3d_median_deg=h["median_deg"],
                                  hot3d_share_gt30=h["share_gt30"], factor=fac))
                L2.append(f"| {ARM_NAME[arm]} | {mode} | {b} | {s['clips']} | {s['frames']} | {f(s['median_deg'])} | "
                          f"{f(100 * s['share_gt30'])} % | {f(h['median_deg'])} | {f(100 * h['share_gt30'])} % | {f(fac, 2)} |")
    json.dump(rows2, open(os.path.join(R, "summary_by_true_angle.json"), "w"), indent=1)
    open(os.path.join(R, "summary_by_true_angle.md"), "w").write("\n".join(L2) + "\n")
    return g, rows, rows2


def paired(lines):
    """Consecutive arms on the same clip indices; bootstrap over clip indices (pooled-frame statistics)."""
    rng = np.random.default_rng(0)
    by = {}
    for ln in lines:
        if ln["frame"] == 0 or ln["err_deg"] is None:
            continue
        d = by.setdefault((ln["arm"], ln["mode"], ln["clip_index"]), {"err": [], "nr": []})
        d["err"].append(ln["err_deg"]); d["nr"].append(ln["norot_err_deg"])
    out = []
    L = ["# G0: paired differences between consecutive arms (later arm minus earlier arm, same clip indices)", "",
         f"Statistic on the pooled frames of the clips present in both arms; 95 % interval = 2.5/97.5 percentiles of "
         f"{N_BOOT} bootstrap resamples of clip indices (the same indices for both arms).", "",
         "| step | input mode | clips | change in median error (deg) [95 % CI] | change in frames > 30 deg (points) [95 % CI] | "
         "change in ratio of medians [95 % CI] |", "|---|---|---|---|---|---|"]
    for mode in MODES:
        for a0, a1 in zip(ARMS[:-1], ARMS[1:]):
            idx = sorted({i for (a, m, i) in by if a == a0 and m == mode} & {i for (a, m, i) in by if a == a1 and m == mode})
            if not idx:
                continue

            def stat(ids):
                o = []
                for a in (a0, a1):
                    e = np.concatenate([by[(a, mode, i)]["err"] for i in ids])
                    nr = np.concatenate([by[(a, mode, i)]["nr"] for i in ids])
                    o.append((np.median(e), (e > 30).mean() * 100, np.median(e) / np.median(nr)))
                return [o[1][j] - o[0][j] for j in range(3)]
            est = stat(idx)
            boots = np.array([stat(rng.choice(idx, len(idx))) for _ in range(N_BOOT)])
            lo, hi = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
            out.append({"step": f"{a0}->{a1}", "mode": mode, "clips": len(idx), "d_median_deg": est[0],
                        "d_median_ci": [lo[0], hi[0]], "d_share_gt30_pts": est[1], "d_share_ci": [lo[1], hi[1]],
                        "d_ratio": est[2], "d_ratio_ci": [lo[2], hi[2]]})
            L.append(f"| {a0} -> {a1} ({ARM_NAME[a1].split(' ', 1)[1]}) | {mode} | {len(idx)} | {est[0]:+.1f} "
                     f"[{lo[0]:+.1f}, {hi[0]:+.1f}] | {est[1]:+.1f} [{lo[1]:+.1f}, {hi[1]:+.1f}] | {est[2]:+.2f} "
                     f"[{lo[2]:+.2f}, {hi[2]:+.2f}] |")
    json.dump(out, open(os.path.join(R, "paired_arm_differences.json"), "w"), indent=1)
    open(os.path.join(R, "paired_arm_differences.md"), "w").write("\n".join(L) + "\n")
    return out


def checks_and_scene(plan, lines):
    rows, scene = [], {}
    for p in plan["plan"]:
        sd = os.path.join(SIMD, p["arm"], p["clip_id"])
        rj = os.path.join(sd, "_render.json")
        if not os.path.exists(rj):
            continue
        r = json.load(open(rj))
        st = lambda key: ("PASS" if r.get(key, "").split(" ")[1:2] == ["PASS"] else "FAIL")  # noqa: E731
        rows.append({"arm": p["arm"], "clip_id": p["clip_id"], "object": p["object"], "twin": p["twin"],
                     "a_camera_projection": st("check_a"), "b_object_gyro": st("check_b"), "c_forearm_gyro": st("check_c"),
                     "all_pass": "PASS" if r["check_rc"] == 0 else "FAIL", "cam_dist_m": f"{r['cam_dist']:.4f}",
                     "target_px": f"{p['target_px']:.0f}" if p["arm"] != "A" else "",
                     "px_median_all_frames": f"{r['px_median_all_frames']:.0f}", "empty_object_frames": r["empty_object_frames"],
                     "hand_coverage_mean": f"{r['hand_coverage_mean']:.3f}", "forearm_coverage_max": f"{r['forearm_coverage_max']:.3f}",
                     "frames_forearm_cov_gt_10pct": r["frames_forearm_cov_gt_10pct"], "true_turn_max_deg": f"{r['true_turn_max_deg']:.1f}",
                     "backdrop": r.get("backdrop") or "", "a_detail": r["check_a"], "b_detail": r["check_b"], "c_detail": r["check_c"]})
        gt = json.load(open(os.path.join(sd, "gt.json")))
        d = scene.setdefault(p["arm"], {"px": [], "cov": [], "turn": [], "fa": [], "dist": [], "twin_err": []})
        fr = gt["frames"]
        d["px"] += [x["object_px_visible"] for x in fr[1:]]
        d["cov"] += [x["hand_coverage"] for x in fr[1:] if x["hand_coverage"] is not None]
        d["fa"] += [x["forearm_coverage"] for x in fr[1:] if x["forearm_coverage"] is not None]
        d["turn"] += [x["turn_deg"] for x in fr[1:]]
        d["dist"].append(r["cam_dist"])
        if p["arm"] in ("C", "D", "E"):  # true rotation relative to the camera = the HOT3D twin's, frame by frame
            h = json.load(open(os.path.join(P, "data", "hot3d_scans", p["twin"], "gt.json")))["frames"]
            T = [np.array(x["T_cam_obj"])[:3, :3] for x in fr]
            d["twin_err"].append(max(SC.C.angle_between_deg(T[k] @ T[0].T, np.array(h[k]["R_rel_cam"])) for k in range(len(fr))))
    if rows:
        with open(os.path.join(R, "checks.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    hot_px = json.load(open(os.path.join(P, "track", "results_hot3d", "object_size_in_model_input.json")))["object"]
    hc = [ln["hand_coverage"] for ln in map(json.loads, open(HOT))
          if ln["method"] == "vggt" and ln["frame"] and ln["pred_file"].split("/")[2] == "object"]
    L = ["# G0: what the simulated clips look like next to HOT3D (frames 1..49)", "",
         "| arm | clips | object px in model input: median (p10) | equivalent square side (px) | hand coverage median / "
         "mean | forearm coverage max | true turn median (deg) | camera distance median (m) | max deviation from the "
         "HOT3D twin's true rotation (deg) |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        d = scene.get(arm)
        if not d:
            continue
        L.append(f"| {ARM_NAME[arm]} | {len(d['dist'])} | {q(d['px'], 50):.0f} ({q(d['px'], 10):.0f}) | {np.sqrt(q(d['px'], 50)):.1f} | "
                 f"{q(d['cov'], 50):.3f} / {np.mean(d['cov']):.3f} | {max(d['fa']):.3f} | {q(d['turn'], 50):.1f} | "
                 f"{q(d['dist'], 50):.3f} | {f(max(d['twin_err']), 6) if d['twin_err'] else '-'} |")
    L.append(f"| HOT3D (83 tracks) | 83 | {hot_px['object_px_median']:.0f} ({hot_px['object_px_p10']:.0f}) | "
             f"{hot_px['equivalent_square_side_px_median']:.1f} | {q(hc, 50):.3f} / {np.mean(hc):.3f} | - | 34.6 | - | - |")
    open(os.path.join(R, "scene_stats.md"), "w").write("\n".join(L) + "\n")
    return rows


def timings():
    p = os.path.join(LOGS, "timings.jsonl")
    if not os.path.exists(p):
        return
    recs = [json.loads(s) for s in open(p)]
    out = {"calls": len(recs), "by_mode": {}}
    for m in MODES:
        r = [x for x in recs if x["mode"] == m]
        if r:
            out["by_mode"][m] = {"calls": len(r), "model_s_median": q([x["model_wall_s"] for x in r], 50),
                                 "prep_s_median": q([x["prep_s"] for x in r], 50),
                                 "peak_alloc_mib_max": max(x["peak_gpu_mem_mib"] for x in r),
                                 "loader_replica_max_abs_diff": max(x["checks"]["preprocess_replica_max_abs_diff"] for x in r),
                                 "frame0_offset_deg_max": max(x["frame0_offset_deg"] for x in r)}
    ends = sorted(x["end_epoch"] for x in recs)
    out["first_call_end_epoch"], out["last_call_end_epoch"] = ends[0], ends[-1]
    rl = os.path.join(LOGS, "render_log.jsonl")
    if os.path.exists(rl):
        rr = [json.loads(s) for s in open(rl)]
        out["render"] = {"clip_indices": len(rr), "wall_s_per_clip_index_median": q([x["wall_s"] for x in rr], 50),
                         "render_s_per_clip_median": q([a.get("render_s", np.nan) for x in rr for a in x["arms"].values()
                                                        if "render_s" in a], 50)}
    json.dump(out, open(os.path.join(R, "timings_summary.json"), "w"), indent=1)


def verdict(rows, rows2, pairs):
    e = next((r for r in rows if r["arm"] == "E" and r["mode"] == "object"), None)
    if e is None:
        return None
    bins = [r for r in rows2 if r["arm"] == "E" and r["mode"] == "object"]
    ratio_ok = e["ratio_medians"] is not None and e["ratio_medians"] >= 0.6
    bin_ok = {r["bin"]: (r.get("factor") is not None and 0.5 <= r["factor"] <= 2.0) for r in bins}
    obj_pairs = [p for p in pairs if p["mode"] == "object"]
    biggest = max(obj_pairs, key=lambda p: abs(p["d_ratio"])) if obj_pairs else None
    biggest_med = max(obj_pairs, key=lambda p: abs(p["d_median_deg"])) if obj_pairs else None
    v = {"rule": "arm E, object mode: median error / no-rotation median >= 0.6 (HOT3D 0.86) and every true-turn bin's "
                 "median error within a factor of 2 of HOT3D's (coordinator's thresholds)",
         "E_object_ratio": e["ratio_medians"], "ratio_ok": ratio_ok,
         "E_object_bins": {r["bin"]: {"sim_median": r.get("median_deg"), "hot3d_median": r["hot3d_median_deg"],
                                      "factor": r.get("factor"), "ok": bin_ok[r["bin"]]} for r in bins},
         "PASS": bool(ratio_ok and all(bin_ok.values()) and len(bins) == 4),
         "largest_step_by_ratio": biggest and {k: biggest[k] for k in ("step", "d_ratio", "d_ratio_ci")},
         "largest_step_by_median": biggest_med and {k: biggest_med[k] for k in ("step", "d_median_deg", "d_median_ci")}}
    json.dump(v, open(os.path.join(R, "verdict.json"), "w"), indent=1)
    return v


def sheets(plan):
    d = os.path.join(R, "sheets")
    os.makedirs(d, exist_ok=True)
    for arm in ARMS:
        for p in [x for x in plan["plan"] if x["arm"] == arm][:6]:
            src = os.path.join(SIMD, arm, p["clip_id"], "sheet_g0.jpg")
            if os.path.exists(src):
                shutil.copy(src, os.path.join(d, f"{arm}_{p['clip_id']}.jpg"))


def main():
    plan = load_plan()
    lines = score_all(plan)
    ref = hot3d_ref(set(plan["meta"]["twins"]))
    g, rows, rows2 = tables(lines, ref, plan)
    pairs = paired(lines)
    checks_and_scene(plan, lines)
    timings()
    bm = os.path.join(LOGS, "backgrounds_manifest.csv")
    if os.path.exists(bm):
        shutil.copy(bm, os.path.join(R, "backgrounds_manifest.csv"))
    sheets(plan)
    v = verdict(rows, rows2, pairs)
    for fn in ("summary_table.md", "summary_by_true_angle.md", "paired_arm_differences.md", "scene_stats.md"):
        print(open(os.path.join(R, fn)).read())
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
