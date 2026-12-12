"""Robustness of the G0 gate numbers (Mac, from scores_per_frame.jsonl and the pulled _render.json files).

Recomputes the gate quantities (arm E, object mode: ratio of medians and the four true-turn bin factors vs HOT3D;
C->D change in ratio) for:
  all          all 30 clips
  size_ok      drop every clip index where the size search missed the twin's object size by more than 25 % in
               any arm (the 5-probe search can fail when the visible area is not monotonic in distance: object at
               the image edge, or hidden by the hand); same indices dropped from every arm (paired)
  cov_le_0.5   drop frames where the hand covers more than half of the object (sim has 9.7 % such frames in C-E,
               HOT3D 1.9 %)
plus a 95 % clip-bootstrap interval for arm E's object-mode ratio.

  .venv-sim/bin/python track/results_g0/_scripts/sensitivity.py   (writes track/results_g0/sensitivity.json)"""
import glob, json, os
import numpy as np

P = "/Users/stevenyang/Documents/vggt"
R = f"{P}/track/results_g0"
BINS = [("<15 deg", 0, 15), ("15-45 deg", 15, 45), ("45-90 deg", 45, 90), (">90 deg", 90, 1e9)]

rows = [json.loads(l) for l in open(f"{R}/scores_per_frame.jsonl")]
rows = [r for r in rows if r["frame"] > 0 and not r["missing"]]
hot = [json.loads(l) for l in open(f"{P}/track/results_hot3d/scores_per_frame.jsonl")]
hot = [h for h in hot if h["method"] == "vggt" and h["frame"] and h["pred_file"].split("/")[2] == "object"]
hb = {b: float(np.median([h["err_deg"] for h in hot if lo <= h["true_rel_angle_deg"] < hi])) for b, lo, hi in BINS}

size = {}
for rj in glob.glob(f"{P}/sim/out/g0/*/*/_render.json"):
    r = json.load(open(rj))
    if r.get("target_px") and r["arm"] != "A":  # A keeps the original sim size by design
        size[(r["arm"], r["clip_index"])] = r["px_median_all_frames"] / r["target_px"]
bad = sorted({i for (a, i), f in size.items() if not (0.75 <= f <= 1.25)})


def stats(sel):
    out = {}
    for arm in "CDE":
        s = [r for r in sel if r["arm"] == arm and r["mode"] == "object"]
        e = np.array([r["err_deg"] for r in s]); n = np.array([r["norot_err_deg"] for r in s])
        t = np.array([r["norot_err_deg"] for r in s])  # no-rotation error = true relative angle
        out[arm] = {"frames": len(s), "median_err": float(np.median(e)), "ratio": float(np.median(e) / np.median(n)),
                    "bin_factor": {b: float(np.median(e[(t >= lo) & (t < hi)]) / hb[b]) for b, lo, hi in BINS
                                   if ((t >= lo) & (t < hi)).any()}}
    E = out["E"]
    out["E_pass"] = bool(E["ratio"] >= 0.6 and all(0.5 <= f <= 2 for f in E["bin_factor"].values()) and len(E["bin_factor"]) == 4)
    out["C_to_D_change_in_ratio"] = out["D"]["ratio"] - out["C"]["ratio"]
    return out


res = {"size_failed_clip_indices": bad,
       "size_ratio_of_failed": {f"{a}{i}": round(f, 2) for (a, i), f in sorted(size.items()) if i in bad},
       "all": stats(rows),
       "size_ok": stats([r for r in rows if r["clip_index"] not in bad]),
       "cov_le_0.5": stats([r for r in rows if r["hand_coverage"] is None or r["hand_coverage"] <= 0.5])}
s = [r for r in rows if r["arm"] == "E" and r["mode"] == "object"]
e = np.array([r["err_deg"] for r in s]); n = np.array([r["norot_err_deg"] for r in s]); cl = np.array([r["clip_index"] for r in s])
rng = np.random.default_rng(0)
bs = []
for _ in range(5000):
    idx = np.concatenate([np.nonzero(cl == c)[0] for c in rng.choice(np.unique(cl), len(np.unique(cl)))])
    bs.append(np.median(e[idx]) / np.median(n[idx]))
res["E_object_ratio_clip_bootstrap_95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
res["E_object_ratio_bootstrap_share_ge_0.6"] = float(np.mean(np.array(bs) >= 0.6))
json.dump(res, open(f"{R}/sensitivity.json", "w"), indent=1)
print(json.dumps(res, indent=1))
