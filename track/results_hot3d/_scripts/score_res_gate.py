"""E0 resolution sweep (HOT3D dev, stock VGGT-1B, re-aimed crop at 518x336 and 336x336), Mac CPU scoring from the
pulled files only.

  .venv-sim/bin/python track/results_hot3d/_scripts/score_res_gate.py

Scores track/results_hot3d/res_gate/<size>/<track>/pred.json with track/score.py and compares, on the same frames,
with the stored 518x518 crop run (track/results_hot3d/object_crop/<track>/vggt_object_crop_white/pred.json, re-scored
here with the same code). Roll ratio as track/results_hot3d_test/_scripts/extra_scores.py, in the stored re-aimed
camera V (the same V for every size). Intervals: 2000 resamples of recordings (seed 0). Seconds per call =
VGGT forward wall time (model_wall_s); memory = peak allocated GPU memory of the forward (torch).
Writes res_gate/scores_per_frame.jsonl and res_gate/summary.md."""
import csv, glob, json, os, sys

import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(P, "track"))
import common as C  # noqa: E402
import score as S  # noqa: E402

DEV = os.path.join(P, "track", "results_hot3d")
OUT = os.path.join(DEV, "res_gate")
SCANS = os.path.join(P, "data", "hot3d_scans")
SIZES = ["518x336", "336x336"]


def ang(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def roll(R):
    return float(np.degrees(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1])))


def stats(e, turn, need, give, ii=None):
    if ii is not None:
        e, turn, need, give = e[ii], turn[ii], need[ii], give[ii]
    m = (turn > 15) & (np.abs(need) > 10)
    return (np.median(e), 100 * np.mean(e > 30), np.median(e) / np.median(turn), np.median(give[m] / need[m]))


def main():
    tids = [r["track_id"] for r in csv.DictReader(open(os.path.join(DEV, "selection.csv"))) if r["status"] == "used"]
    lines_all, L = [], []
    w = L.append
    w("# E0 resolution sweep: stock VGGT-1B on the HOT3D dev tracks, re-aimed crop at cheaper input sizes")
    w("")
    w("518x336 = the stored 518x518 crop (same virtual camera, same focal) keeping only the central 336 rows. "
      "336x336 = the stored 518x518 crop resized to 336x336 by VGGT's own square loader. Everything else as the stored "
      "run (bf16, 50 frames, white fill). Frames 1..49 of each track; each size is compared with the stored 518x518 crop "
      "on the same frames. Brackets: 95 % interval from 2000 resamples of recordings (seed 0). Roll ratio = predicted / "
      "needed in-plane rotation in the re-aimed camera on frames needing > 15 deg of turn and > 10 deg of roll.")
    w("")
    w("| input size | tracks | frames | median error (deg) | frames > 30 deg | ratio to no-rotation median | roll ratio | "
      "median s per call (forward) | peak GPU memory (MiB) |")
    w("|---|---|---|---|---|---|---|---|---|")
    stored_t = {}
    for t in tids:
        z = np.load(os.path.join(DEV, "object_crop", t, "vggt_object_crop_white", "raw_outputs_slim.npz"))
        stored_t[t] = (float(z["model_wall_s"]), float(z["peak_gpu_mem_mib"]))
    rows_out, cut = [], {}
    for size in SIZES:
        have = [t for t in tids if os.path.exists(os.path.join(OUT, size, t, "pred.json"))]
        if not have:
            w(f"| {size} | 0 | - | - | - | - | - | - | - |")
            continue
        en, eo, turn, need, gn, go, rec = [], [], [], [], [], [], []
        secs, mem = [], []
        for t in have:
            scan = os.path.join(SCANS, t)
            ln = S.score_pred(os.path.join(OUT, size, t, "pred.json"), scan)
            lo = S.score_pred(os.path.join(DEV, "object_crop", t, "vggt_object_crop_white", "pred.json"), scan)
            lines_all += ln
            gt = C.load_gt(scan)
            F = gt["frames"]
            V = np.load(os.path.join(DEV, "object_crop", t, "vggt_object_crop_white", "raw_outputs_slim.npz"))["V_virtual_from_orig"]
            zn = np.load(os.path.join(OUT, size, t, "raw_outputs_slim.npz"))
            assert np.abs(zn["V_virtual_from_orig"] - V).max() < 1e-9, t  # same virtual cameras as the stored run
            Rn = np.array([f["R_rel_cam"] for f in json.load(open(os.path.join(OUT, size, t, "pred.json")))["frames"]], float)
            Ro = np.array([f["R_rel_cam"] for f in json.load(open(os.path.join(
                DEV, "object_crop", t, "vggt_object_crop_white", "pred.json")))["frames"]], float)
            R0 = np.array(F[0]["T_cam_obj"])[:3, :3]
            info = json.load(open(os.path.join(OUT, size, t, "res_info.json")))
            secs.append(info["model_wall_s"])
            mem.append(info["peak_gpu_mem_mib"])
            if size == "518x336":
                cut[t] = [s["box_cut"] for s in info["strip"]]
            for k in range(1, len(F)):
                Rt = np.array(F[k]["T_cam_obj"])[:3, :3] @ R0.T
                en.append(ln[k]["err_deg"])
                eo.append(lo[k]["err_deg"])
                turn.append(ang(Rt))
                need.append(roll(V[k] @ Rt @ V[0].T))
                gn.append(roll(V[k] @ (Rn[k] @ Rn[0].T) @ V[0].T))
                go.append(roll(V[k] @ (Ro[k] @ Ro[0].T) @ V[0].T))
                rec.append(gt["source"].get("sequence_id"))
        en, eo, turn, need, gn, go, rec = map(np.array, (en, eo, turn, need, gn, go, rec))
        recs = sorted(set(rec))
        idx = {x: np.where(rec == x)[0] for x in recs}
        rng = np.random.default_rng(0)
        bn, bo = [], []
        for _ in range(2000):
            ii = np.concatenate([idx[x] for x in rng.choice(recs, len(recs))])
            bn.append(stats(en, turn, need, gn, ii))
            bo.append(stats(eo, turn, need, go, ii))
        bn, bo = np.array(bn), np.array(bo)
        sn, so = stats(en, turn, need, gn), stats(eo, turn, need, go)
        so_t = [stored_t[t] for t in have]
        rows_out.append((size, len(have), len(en), sn, bn, so, bo, secs, mem, so_t))
    last = None
    for size, nt, nf, sn, bn, so, bo, secs, mem, so_t in rows_out:
        f = lambda v, b, j, nd: f"{v[j]:.{nd}f} [{np.percentile(b[:, j], 2.5):.{nd}f}, {np.percentile(b[:, j], 97.5):.{nd}f}]"
        if (nt, nf) != last:  # the stored row once per distinct track set
            last = (nt, nf)
            w(f"| 518x518 stored (same {nt} tracks) | {nt} | {nf} | {f(so, bo, 0, 1)} | {f(so, bo, 1, 1)} % | {f(so, bo, 2, 2)} | "
              f"{f(so, bo, 3, 2)} | {np.median([x[0] for x in so_t]):.2f} | {np.median([x[1] for x in so_t]):.0f} |")
        w(f"| {size} | {nt} | {nf} | {f(sn, bn, 0, 1)} | {f(sn, bn, 1, 1)} % | {f(sn, bn, 2, 2)} | {f(sn, bn, 3, 2)} | "
          f"{np.median(secs):.2f} | {np.median(mem):.0f} |")
    w("")
    if cut:
        fr = np.concatenate([np.array(v, bool) for v in cut.values()])
        w(f"518x336 strip: the object's box is cut by the strip in {100 * fr.mean():.1f} % of frames ({fr.sum()} of {len(fr)}, "
          f"all 50 frames of {len(cut)} tracks); tracks with at least one cut frame: {sum(any(v) for v in cut.values())}.")
    sess = os.path.join(P, "track", "results_g0b", "_runtime", "timings.jsonl")
    if os.path.exists(sess):
        tt = [json.loads(s) for s in open(sess)]
        tt = [x for x in tt if x.get("arm", "").startswith("true roll")]
        if tt:
            w(f"Same runtime, same day, 518x518 crop calls (G0b roll-removed run, {len(tt)} calls): median forward "
              f"{np.median([x['model_wall_s'] for x in tt]):.2f} s, peak {np.median([x['peak_gpu_mem_mib'] for x in tt]):.0f} MiB "
              "(the stored 518x518 seconds are from the 2026-12-11 runtime).")
    w("")
    w("Files: res_gate/<size>/<track>/pred.json, raw_outputs_slim.npz, res_info.json (per-call time, memory, strip cut per "
      "frame); res_gate/_strips/ (6 model inputs per call); res_gate/scores_per_frame.jsonl; scripts "
      "track/results_hot3d/_scripts/score_res_gate.py, tools/colab/res_driver.py.")
    S.write_lines(lines_all, os.path.join(OUT, "scores_per_frame.jsonl"))
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
