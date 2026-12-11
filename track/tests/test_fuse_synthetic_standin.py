"""SYNTHETIC STAND-IN TEST of fuse.py on the demo scan (or any scan). Not a finding about VGGT.

Camera estimates are made by corrupting ground truth (standin.py). For each scenario and seed:
stand-in -> fuse.py -> score.py for camera-only, gyro-only (mount from hand-eye), fused, and once a
gyro-only with the TRUE mount from gt.json (reference). All per-frame lines go to
track/results/SYNTHETIC_standin_fuse_test_<scan>.jsonl; the summary printed here (and saved next to it)
is computed from those lines only.

With --mount fa the gyro is the forearm watch (partial prior, see fuse.py), run twice: on the scan's own
forearm gyro (share constant within the scan) and on a SYNTHETIC forearm gyro whose share ramps from 0.7 to
0.3 over the scan (same axis, same bias and noise realisation); results go to ..._forearm.jsonl.

  .venv-sim/bin/python track/tests/test_fuse_synthetic_standin.py [--scan sim/out/demo_scan] [--seeds 50]
      [--mount obj|fa]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import fuse  # noqa: E402
import score  # noqa: E402
import standin  # noqa: E402

SCENARIOS = {
    "S1_noise_only": dict(noise_deg=1.0, gross_p1=0.0, flip_prob=0.0),
    "S2_gross_rises_with_coverage": dict(noise_deg=1.0, gross_p1=0.5, flip_prob=0.0),
    "S3_heavy_gross_plus_180flip": dict(noise_deg=1.0, gross_p1=0.8, flip_prob=0.15),
}
LABEL = "SYNTHETIC stand-in test of the code (corrupted ground truth), not a VGGT result"
SHARE_CONDITIONS = {
    "constant_share_scan_gyro": "the scan's own forearm gyro (share of the turn constant, 1 - wrist_share)",
    "varying_share_SYNTHETIC_gyro": "SYNTHETIC forearm gyro, share ramps linearly 0.7 -> 0.3 from the first to "
                                    "the last frame (same axis, same bias and noise as the scan's)",
}
VARYING_SHARE = (0.7, 0.3)


def varying_share_gyro(scan, ends=VARYING_SHARE):
    """SYNTHETIC forearm gyro: the scan's noise-free forearm rate rescaled so the share of the turn it sees
    goes linearly from ends[0] at the first frame time to ends[1] at the last (held outside), plus the
    scan's own forearm bias + noise realisation."""
    gt = C.load_gt(scan)
    t, w_meas = C.read_gyro(scan, "fa")
    _, w_true = C.read_gyro(scan, "fa", noise_free=True)
    ft = C.read_frame_times(scan)
    f_t = np.interp(t, [ft[0], ft[-1]], list(ends))
    return t, w_true * (f_t / (1.0 - gt["config"]["wrist_share"]))[:, None] + (w_meas - w_true)


def run(scan, n_seeds, out_root, results_path, mount="obj"):
    gt = C.load_gt(scan)
    sid = C.scan_id_for(scan)
    lines = []
    conds = [None] if mount == "obj" else list(SHARE_CONDITIONS)
    gyros = {c: (varying_share_gyro(scan) if c and c.startswith("varying") else None) for c in conds}
    oracle_done = set()
    for scen, kw in SCENARIOS.items():
        for seed in range(n_seeds):
            settings = dict(seed=seed, scenario=scen, **kw)
            Rs, ex = standin.make_standin(gt, **{k: v for k, v in settings.items() if k != "scenario"})
            d = os.path.join(out_root, sid, scen, f"seed{seed:03d}")
            cam = C.write_pred(os.path.join(d, "camera_standin", "pred.json"), scan_dir=scan, scan_id=sid,
                               method=standin.METHOD, settings=settings, R_rel_cam=Rs, extras=ex,
                               meta={"note": LABEL})
            tagged = [(cam, None)]
            for c in conds:
                oracle = gyros[c] is None and c not in oracle_done
                fo = fuse.run_fusion(scan, cam, out_dir=d if c is None else os.path.join(d, c), mount=mount,
                                     oracle_gyro=oracle, seed=seed, gyro=gyros[c],
                                     gyro_source=SHARE_CONDITIONS[c] if gyros[c] is not None else None)
                tagged += [(fo["fused"], c), (fo["gyro"], c)] + ([(fo["gyro_oracle"], c)] if fo["gyro_oracle"] else [])
                oracle_done.add(c)
            for pth, c in tagged:
                for ln in score.score_pred(pth, scan):
                    ln["test"] = {"label": LABEL, "scenario": scen, "seed": seed}
                    if mount != "obj":
                        ln["test"].update(mount=mount, share_condition=c)
                    lines.append(ln)
    score.write_lines(lines, results_path)
    return lines


def summarise(lines, file=sys.stdout):
    """Everything below is computed from the per-frame result lines only."""
    print(f"### {LABEL}", file=file)
    conds = sorted({x["test"].get("share_condition") for x in lines} - {None})
    if not conds:
        return {"label": LABEL, **_summarise(lines, file)}
    out = {"label": LABEL, "mount": "fa (forearm watch, partial prior)", "share_conditions": {}}
    for c in conds:
        print(f"\n=== forearm gyro, {c}: {SHARE_CONDITIONS[c]}", file=file)
        out["share_conditions"][c] = _summarise([x for x in lines if x["test"].get("share_condition") in (c, None)],
                                                file)
    return out


def _summarise(lines, file):
    out = {"scenarios": {}}
    oracle = [x for x in lines if "oracle mount" in x["method"] and x["frame"] > 0]
    for scen in SCENARIOS:
        L = [x for x in lines if x["test"]["scenario"] == scen and x["frame"] > 0 and "oracle" not in x["method"]]
        seeds = sorted({x["test"]["seed"] for x in L})
        res = {}
        print(f"\n{scen}  ({len(seeds)} seeds x {len({x['frame'] for x in L})} frames; settings "
              f"{SCENARIOS[scen]})", file=file)
        print(f"  {'method':<52} {'median':>7} {'mean':>7} {'p95':>7} {'max':>8} {'usable scans':>13}", file=file)
        for m in sorted({x["method"] for x in L}, key=lambda s: ("fused" in s, "gyro" in s)):
            e = np.array([x["err_deg"] for x in L if x["method"] == m])
            rows = score.run_summary([x for x in lines if x["test"]["scenario"] == scen and x["method"] == m])
            us = sum(r["usable"] for r in rows)
            res[m] = {"median_err_deg": float(np.median(e)), "mean_err_deg": float(e.mean()),
                      "p95_err_deg": float(np.percentile(e, 95)), "max_err_deg": float(e.max()),
                      "usable_scans": int(us), "n_scans": len(rows), "n_frames": int(len(e))}
            print(f"  {m[:52]:<52} {np.median(e):7.3f} {e.mean():7.3f} {np.percentile(e, 95):7.3f} "
                  f"{e.max():8.3f} {us:>6}/{len(rows):<6}", file=file)
        # failure detector: fused-line flags vs the stand-in's injected mode / camera error
        cam = {(x["test"]["seed"], x["frame"]): x for x in L if x["method"] == standin.METHOD}
        fz = [x for x in L if x["method"].startswith("fused")]
        bad = np.array([cam[(x["test"]["seed"], x["frame"])]["extra"]["standin_mode"] in ("gross", "flip") for x in fz])
        big = np.array([cam[(x["test"]["seed"], x["frame"])]["err_deg"] > 10 for x in fz])
        flag = np.array([bool(x["extra"]["flag"]) for x in fz])
        dis = np.array([x["extra"]["disagreement_deg"] for x in fz])
        det = {"n_frames": int(len(fz)), "n_gross_or_flip": int(bad.sum()), "n_camera_err_gt10": int(big.sum()),
               "n_flagged": int(flag.sum()),
               "recall_gross_or_flip": float(flag[bad].mean()) if bad.any() else None,
               "false_flag_rate_on_clean": float(flag[~bad].mean()) if (~bad).any() else None,
               "recall_camera_err_gt10": float(flag[big].mean()) if big.any() else None,
               "max_disagreement_clean_deg": float(dis[~bad].max()) if (~bad).any() else None}
        if bad.any() and (~bad).any():  # ROC AUC of the disagreement angle for gross/flip frames
            pos, neg = dis[bad], dis[~bad]
            det["auc_disagreement_gross_or_flip"] = float((pos[:, None] > neg[None]).mean()
                                                          + 0.5 * (pos[:, None] == neg[None]).mean())
        print(f"  failure detector (threshold {fz[0]['settings']['flag_deg']} deg): flagged {det['n_flagged']}/"
              f"{det['n_frames']} frames; gross/flip frames {det['n_gross_or_flip']}, recall "
              f"{score.fmt(det['recall_gross_or_flip'])}; false-flag rate on clean frames "
              f"{score.fmt(det['false_flag_rate_on_clean'])}; max disagreement on clean frames "
              f"{score.fmt(det['max_disagreement_clean_deg'])} deg", file=file)
        # scan level: calibration support and the fused error on scans whose calibration is supported
        rel = {x["test"]["seed"]: x["extra"]["handeye_reliable"] for x in fz}
        unrel = sorted(s for s, r in rel.items() if not r)
        e_rel = np.array([x["err_deg"] for x in fz if rel[x["test"]["seed"]]])
        det["scans_with_unsupported_or_ambiguous_calibration"] = unrel
        det["fused_max_err_deg_on_supported_scans"] = float(e_rel.max()) if len(e_rel) else None
        print(f"  scans whose hand-eye step was unsupported or ambiguous (scan flagged): {len(unrel)} {unrel}; "
              f"fused max error on the other scans {score.fmt(det['fused_max_err_deg_on_supported_scans'])} deg",
              file=file)
        sh = {x["test"]["seed"]: x["extra"].get("share_used") for x in fz}
        if any(v is not None for v in sh.values()):
            v = np.array([sh[s] for s in sorted(sh)])
            det["share_estimate_per_scan"] = {"median": float(np.median(v)), "min": float(v.min()),
                                              "max": float(v.max())}
            print(f"  share of the turn seen by the forearm, estimated per scan: median {np.median(v):.4f}, "
                  f"range {v.min():.4f}..{v.max():.4f}", file=file)
        out["scenarios"][scen] = {"settings": SCENARIOS[scen], "methods": res, "failure_detector": det}
    if not oracle:
        out["gyro_oracle_mount_reference"] = None
        return out
    e = np.array([x["err_deg"] for x in oracle])
    out["gyro_oracle_mount_reference"] = {"method": oracle[0]["method"], "median_err_deg": float(np.median(e)),
                                          "max_err_deg": float(e.max())}
    print(f"\nreference, same for every scenario: {oracle[0]['method']}: median {np.median(e):.3f} deg, "
          f"max {e.max():.3f} deg", file=file)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scan", default=os.path.join(C.PROJECT_ROOT, "sim", "out", "demo_scan"))
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--from_results", action="store_true", help="only re-summarise the saved results file")
    p.add_argument("--mount", default="obj", choices=["obj", "fa"])
    a = p.parse_args(argv)
    sid = C.scan_id_for(a.scan).replace("/", "_")
    res_dir = os.path.join(C.PROJECT_ROOT, "track", "results")
    results = os.path.join(res_dir, f"SYNTHETIC_standin_fuse_test_{sid}{'_forearm' if a.mount == 'fa' else ''}.jsonl")
    if not a.from_results:
        run(a.scan, a.seeds, os.path.join(C.PROJECT_ROOT, "track", "out_synthetic", "standin_fuse_test"), results,
            a.mount)
    lines = score.read_results([results])
    summ = summarise(lines)
    C.dump_json(summ, results.replace(".jsonl", "_summary.json"))
    print(f"\n[test] per-frame lines: {results}")
    return summ


if __name__ == "__main__":
    main()
