"""Dry run of run_vggt.py on the demo scan in all four input modes, scored by score.py.

The model call is replaced by a fake that returns ground truth plus a rotation error of exactly
--dry_noise_deg on frames 1..N-1, in VGGT's own output convention (float32 pose encoding, random world
gauge so frame 0 is not identity, per-call scale). Everything else (loading, masking, re-aimed crop,
VGGT preprocessing replica, pose decoding, gauge fix, conversion back to the original camera, writing,
scoring) is the real code. The scored error must therefore equal the injected noise.

Position: the fake also returns translations (object centre kept at its true place in each original
camera frame, plus an offset of exactly POS_NOISE_MM in the noise-2 run, none in the noise-1 run). Checks:
noise-1 run, position error 0 in every mode (the conversion is exact); noise-2 run, at the fake's true
scale (known from the noise-1 run, same seed) every frame's error equals POS_NOISE_MM, and as scored (scale
fitted per file) the errors are reported next to it; crop mode with the virtual rotation NOT undone gives a
large error (negative check).

  .venv-sim/bin/python track/tests/test_dry_run.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import fuse  # noqa: E402
import run_vggt as RV  # noqa: E402
import score  # noqa: E402

DEMO = os.path.join(C.PROJECT_ROOT, "sim", "out", "demo_scan")
OUT = os.path.join(C.PROJECT_ROOT, "track", "out_dryrun")
RES = os.path.join(C.PROJECT_ROOT, "track", "results", "dry_run_demo_scan.jsonl")
POS_NOISE_MM = {1.0: 0.0, 2.0: 5.0}


def main():
    lines, summary = [], {"note": "dry run: fake model = ground truth + fixed-size rotation error; tests the "
                                  "code path, not VGGT", "cases": {}}
    true_scale = {}
    gt = C.load_gt(DEMO)
    for noise in (1.0, 2.0):
        root = os.path.join(OUT, f"noise{noise:g}deg")
        preds = RV.main(["--scan", DEMO, "--dry_run", "--dry_noise_deg", str(noise), "--dry_gauge_deg", "5",
                         "--tracks", "64", "--out_root", root, "--dry_pos_noise_mm", str(POS_NOISE_MM[noise])])
        for pth in preds:
            ls = score.score_pred(pth)
            doc = C.read_pred(pth)
            mode = doc["settings"]["input_mode"]
            e = np.array([x["err_deg"] for x in ls[1:]])
            dev = float(np.abs(e - noise).max())
            npz = np.load(os.path.join(os.path.dirname(pth), "raw_outputs.npz"))
            S = doc["n_frames"]
            shapes_ok = (npz["extrinsic"].shape == (S, 3, 4) and npz["intrinsic"].shape == (S, 3, 3)
                         and npz["depth_conf"].shape[0] == S and npz["track"].shape[:2] == (S, 64))
            summary["cases"][f"{mode}/noise{noise:g}"] = {
                "injected_deg": noise, "scored_err_min_deg": float(e.min()), "scored_err_max_deg": float(e.max()),
                "max_abs_deviation_deg": dev, "frame0_err_deg": ls[0]["err_deg"],
                "frame0_extrinsic_offset_deg": doc["meta"]["frame0_extrinsic_offset_deg"],
                "model_input_hw": doc["meta"]["model_input_hw"], "npz_shapes_ok": bool(shapes_ok),
                "virtual_rotation_deg_max": max(x["extra"]["virtual_rotation_deg"] for x in doc["frames"])}
            print(f"  {mode:<12} injected {noise:g} deg: scored {e.min():.5f}..{e.max():.5f} deg "
                  f"(max deviation {dev:.2e}); frame-0 gauge offset in the fake output "
                  f"{doc['meta']['frame0_extrinsic_offset_deg']:.2f} deg; npz ok {shapes_ok}")
            assert dev < 1e-3 and ls[0]["err_deg"] < 1e-6 and shapes_ok
            # position
            pn = POS_NOISE_MM[noise]
            pe = np.array([x["pos_err_mm"] for x in ls[1:]])
            if pn == 0:
                true_scale[mode] = ls[1]["pos_scale_m_per_unit"]
                at_true = pe
            else:
                pos = score.position_errors(C.pred_rotations(doc)[0], C.pred_translations(doc), gt, true_scale[mode])
                at_true = 1e3 * np.array(pos["pos_err_m"][1:])
            pdev = float(np.abs(at_true - pn).max())
            pcase = {"injected_pos_mm": pn, "max_abs_deviation_at_true_scale_mm": pdev,
                     "scored_pos_err_mm_fitted_scale": {"median": float(np.median(pe)), "min": float(pe.min()),
                                                        "max": float(pe.max())},
                     "fitted_scale_m_per_unit": ls[1]["pos_scale_m_per_unit"]}
            if mode == "object_crop":  # negative check: leave the virtual rotation in
                eye = np.repeat(np.eye(3)[None], S, 0)
                wrong = score.position_errors(RV.extrinsics_to_R_rel_cam(npz["extrinsic"], eye),
                                              RV.extrinsics_to_t_rel_cam(npz["extrinsic"], eye), gt)
                pcase["crop_without_undoing_V_median_pos_err_mm"] = 1e3 * float(np.median(wrong["pos_err_m"][1:]))
            summary["cases"][f"{mode}/noise{noise:g}"]["position"] = pcase
            print(f"  {'':<12} position, injected {pn:g} mm: at the fake's true scale max deviation {pdev:.2e} mm; "
                  f"as scored (scale fitted) {pe.min():.4f}..{pe.max():.4f} mm, median {np.median(pe):.4f}"
                  + (f"; crop without undoing V: median {pcase['crop_without_undoing_V_median_pos_err_mm']:.2f} mm"
                     if "crop_without_undoing_V_median_pos_err_mm" in pcase else ""))
            assert pdev < 1e-3 and (pn == 0 or abs(np.median(pe) / pn - 1) < 0.1)
            if mode == "object_crop":
                assert pcase["crop_without_undoing_V_median_pos_err_mm"] > 1.0
            for x in ls:
                x["test"] = {"label": "dry run", "injected_deg": noise}
            lines += ls
    # the chain continues: fuse the dry-run crop output with the gyro, score it
    cam = os.path.join(OUT, "noise2deg", "demo_scan", "vggt_object_crop_white", "pred.json")
    fo = fuse.run_fusion(DEMO, cam)
    for pth in (fo["fused"], fo["gyro"]):
        ls = score.score_pred(pth)
        for x in ls:
            x["test"] = {"label": "dry run", "injected_deg": 2.0}
        lines += ls
    score.write_lines(lines, RES)
    # re-derivability: the summary from the saved lines equals the summary from the in-memory lines
    direct = score.run_summary(lines)
    again = score.run_summary(score.read_results([RES]))
    assert json.dumps(direct, sort_keys=True) == json.dumps(again, sort_keys=True)
    print()
    score.print_summary(again)
    summary["summary_rows"] = again
    C.dump_json(summary, RES.replace(".jsonl", "_summary.json"))
    print(f"\nALL PASS; per-frame lines in {RES}")


if __name__ == "__main__":
    main()
