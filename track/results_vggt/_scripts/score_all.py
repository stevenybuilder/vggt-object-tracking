"""Score the VGGT run (MuJoCo 4.1 sweep) on the Mac.

  .venv-sim/bin/python track/results_vggt/_scripts/score_all.py            # fuse + score + table
  .venv-sim/bin/python track/results_vggt/_scripts/score_all.py --table    # table only, from the per-frame file

1. fuse.py (CLI defaults, via fuse.main) for the object-mounted gyro and the forearm gyro on the object-only modes
   (object, object_crop); outputs next to each camera folder (fused__*, gyro_obj__*, fused_fa__*, gyro_fa__*).
2. score.py (via score.main) on every VGGT pred.json (4 modes) and every fused / gyro-only pred.json ->
   track/results_vggt/scores_per_frame.jsonl (one line per frame, score.py's own format), scores_summary.txt/json.
3. Table from scores_per_frame.jsonl only (frame 0 left out): median and 90th percentile of err_deg and pos_err_mm
   (and add_mm) per source, input mode and target coverage (manifest.csv of sim/out/sweep_v1_mj41).
"""
import concurrent.futures as cf, contextlib, csv, glob, io, json, os, sys, traceback
import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(P, "track"))
R = os.path.join(P, "track", "results_vggt")
MODES = ["raw", "object", "object_hand", "object_crop"]
FUSE_MODES = ["object", "object_crop"]
PER_FRAME = os.path.join(R, "scores_per_frame.jsonl")
MANIFEST = os.path.join(P, "sim", "out", "sweep_v1_mj41", "manifest.csv")


def fuse_job(job):
    import fuse as FU, common as C
    cam, mount = job
    doc = C.read_pred(cam)
    scan_dir = C.resolve_path(doc["scan_dir"])
    log = os.path.join(R, "_fuse_logs", f"{cam.split(os.sep)[-4]}__{doc['scan_id']}__{mount}.log")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            FU.main(["--scan", scan_dir, "--camera_pred", cam, "--mount", mount])
        ok = None
    except Exception:
        ok = traceback.format_exc()[-1500:]
    open(log, "w").write(buf.getvalue() + ("" if ok is None else "\nERROR\n" + ok))
    return cam, mount, ok


def cams(mode):
    return sorted(glob.glob(os.path.join(R, mode, "*", f"vggt_{mode}*", "pred.json")))


def run_fusion_and_scoring():
    import score as SC
    for m in MODES:
        print(f"[score_all] {m}: {len(cams(m))} VGGT pred files", flush=True)
    os.makedirs(os.path.join(R, "_fuse_logs"), exist_ok=True)
    jobs = [(c, mount) for m in FUSE_MODES for c in cams(m) for mount in ("obj", "fa")]
    errs = []
    with cf.ProcessPoolExecutor(7) as ex:
        for i, (cam, mount, err) in enumerate(ex.map(fuse_job, jobs, chunksize=4)):
            if err:
                errs.append({"camera_pred": os.path.relpath(cam, P), "mount": mount, "error": err})
            if (i + 1) % 100 == 0:
                print(f"[score_all] fused {i + 1}/{len(jobs)}", flush=True)
    json.dump(errs, open(os.path.join(R, "fuse_errors.json"), "w"), indent=1)
    print(f"[score_all] fusion jobs {len(jobs)}, errors {len(errs)}", flush=True)
    preds = [c for m in MODES for c in cams(m)]
    for m in FUSE_MODES:
        for pre in ("fused__", "gyro_obj__", "fused_fa__", "gyro_fa__"):
            preds += sorted(glob.glob(os.path.join(R, m, "*", f"{pre}vggt_{m}*", "pred.json")))
    print(f"[score_all] scoring {len(preds)} pred files", flush=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        SC.main(["--pred", *preds, "--out", PER_FRAME, "--summary_json", os.path.join(R, "scores_summary.json")])
    open(os.path.join(R, "scores_summary.txt"), "w").write(buf.getvalue())


SOURCES = [("camera only (VGGT)", lambda m: m == "vggt"),
           ("gyro only, object gyro", lambda m: m.startswith("gyro_obj[")),
           ("fused, object gyro", lambda m: m.startswith("fused[")),
           ("gyro only, forearm gyro", lambda m: m.startswith("gyro_fa_scaled[")),
           ("fused, forearm gyro", lambda m: m.startswith("fused_forearm_partial["))]


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else None


def table():
    cov = {r["scan_id"]: float(r["target_coverage"]) for r in csv.DictReader(open(MANIFEST))}
    groups = {}
    with open(PER_FRAME) as f:
        for s in f:
            ln = json.loads(s)
            if ln["frame"] == 0:
                continue
            src = next(name for name, test in SOURCES if test(ln["method"]))
            mode = ln["pred_file"].split("/")[2]  # track/results_vggt/<mode>/...
            c = cov[ln["scan_id"]]
            for key in ((src, mode, "all"), (src, mode, c)):
                groups.setdefault(key, []).append(ln)
    rows = []
    for (src, mode, c), g in groups.items():
        e = np.array([x["err_deg"] for x in g if x["err_deg"] is not None], float)
        pe = np.array([x["pos_err_mm"] for x in g if x.get("pos_err_mm") is not None], float)
        ad = np.array([x["add_mm"] for x in g if x.get("add_mm") is not None], float)
        rows.append({"source": src, "mode": mode, "target_coverage": c, "n_frames": len(g),
                     "n_scans": len({x["scan_id"] for x in g}), "n_missing": sum(x["missing"] for x in g),
                     "rot_median_deg": q(e, 50), "rot_p90_deg": q(e, 90), "pos_median_mm": q(pe, 50),
                     "pos_p90_mm": q(pe, 90), "add_median_mm": q(ad, 50), "add_p90_mm": q(ad, 90)})
    so = [s for s, _ in SOURCES]
    rows.sort(key=lambda r: (so.index(r["source"]), MODES.index(r["mode"]),
                             -1 if r["target_coverage"] == "all" else r["target_coverage"]))
    json.dump(rows, open(os.path.join(R, "summary_table.json"), "w"), indent=1)
    f = lambda x, nd=2: "-" if x is None else f"{x:.{nd}f}"  # noqa: E731
    L = ["| source | input mode | target coverage | scans | frames | rotation median (deg) | rotation p90 (deg) | "
         "position median (mm) | position p90 (mm) | ADD median (mm) | ADD p90 (mm) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        c = "all" if r["target_coverage"] == "all" else f"{100 * r['target_coverage']:.0f} %"
        L.append(f"| {r['source']} | {r['mode']} | {c} | {r['n_scans']} | {r['n_frames']} | {f(r['rot_median_deg'])} | "
                 f"{f(r['rot_p90_deg'])} | {f(r['pos_median_mm'])} | {f(r['pos_p90_mm'])} | {f(r['add_median_mm'])} | "
                 f"{f(r['add_p90_mm'])} |")
    open(os.path.join(R, "summary_table.md"), "w").write(
        "# VGGT on the MuJoCo 4.1 sweep: per-frame errors (frames 1..N-1), from scores_per_frame.jsonl\n\n"
        + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if "--table" not in sys.argv:
        run_fusion_and_scoring()
    table()
