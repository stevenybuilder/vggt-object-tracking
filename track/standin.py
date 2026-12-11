"""SYNTHETIC STAND-IN camera estimates, made by corrupting ground truth.

These exist only to test fuse.py and score.py before any VGGT output exists. Every number produced from
them is a test of the code, not a finding about VGGT. Method names carry "SYNTHETIC" so they cannot be
confused with model output in a results file.

Per frame k >= 1 (frame 0 is identity, as in VGGT):
  flip  (prob --flip_prob): the near-symmetric failure, R = R_true @ F, F = 180 deg about the object axis
        closest to the turn axis (expressed in the frame-0 camera frame), i.e. the object is mistaken
        for its 180-degree-turned twin;
  gross (prob gross_p0 + gross_p1 * hand_coverage): R = exp(random axis * U[gross_min, gross_max]) @ R_true;
  clean (otherwise): R = exp(n) @ R_true, n ~ N(0, s^2 I), s = noise_deg * (1 + noise_cov_gain * coverage).

  .venv-sim/bin/python track/standin.py --scan sim/out/demo_scan --seed 0
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

METHOD = "camera_standin_SYNTHETIC"


def flip_rotation(gt, axis="turn"):
    R0 = np.array(gt["frames"][0]["T_cam_obj"])[:3, :3]
    if axis == "turn":
        n = np.array(gt["turn_axis_cam"])
        i = int(np.argmax(np.abs(R0.T @ n)))
    else:
        i = "xyz".index(axis[-1])
    return C.exp(np.pi * R0[:, i])


def make_standin(gt, seed=0, noise_deg=1.0, noise_cov_gain=1.0, gross_p0=0.0, gross_p1=0.5, gross_min_deg=20.0,
                 gross_max_deg=120.0, flip_prob=0.0, flip_axis="turn"):
    rng = np.random.default_rng(seed)
    F = flip_rotation(gt, flip_axis)
    Rs, extras = [], []
    for k, fr in enumerate(gt["frames"]):
        Rt = np.array(fr["R_rel_cam"])
        cov = fr["hand_coverage"] or 0.0
        if k == 0:
            Rs.append(np.eye(3))
            extras.append({"standin_mode": "anchor"})
            continue
        u_flip, u_gross = rng.random(), rng.random()
        if u_flip < flip_prob:
            mode, R = "flip", Rt @ F
        elif u_gross < np.clip(gross_p0 + gross_p1 * cov, 0, 1):
            ang = np.radians(rng.uniform(gross_min_deg, gross_max_deg))
            mode, R = "gross", C.exp(C.random_unit(rng) * ang) @ Rt
        else:
            s = np.radians(noise_deg * (1 + noise_cov_gain * cov))
            mode, R = "clean", C.exp(rng.normal(0, s, 3)) @ Rt
        Rs.append(R)
        extras.append({"standin_mode": mode, "standin_injected_deg": float(C.angle_between_deg(R, Rt))})
    return Rs, extras


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise_deg", type=float, default=1.0)
    p.add_argument("--noise_cov_gain", type=float, default=1.0)
    p.add_argument("--gross_p0", type=float, default=0.0)
    p.add_argument("--gross_p1", type=float, default=0.5)
    p.add_argument("--gross_min_deg", type=float, default=20.0)
    p.add_argument("--gross_max_deg", type=float, default=120.0)
    p.add_argument("--flip_prob", type=float, default=0.0)
    p.add_argument("--flip_axis", default="turn", choices=["turn", "obj_x", "obj_y", "obj_z"])
    p.add_argument("--out", default=None, help="default track/out_synthetic/<scan_id>/<tag>/pred.json")
    a = p.parse_args(argv)
    gt = C.load_gt(a.scan)
    sid = C.scan_id_for(a.scan)
    settings = {k: v for k, v in vars(a).items() if k not in ("scan", "out")}
    Rs, ex = make_standin(gt, **settings)
    out = a.out or os.path.join(C.PROJECT_ROOT, "track", "out_synthetic", sid,
                                f"{METHOD}_{C.settings_hash(settings)}", "pred.json")
    C.write_pred(out, scan_dir=a.scan, scan_id=sid, method=METHOD, settings=settings, R_rel_cam=Rs, extras=ex,
                 meta={"note": "SYNTHETIC stand-in made by corrupting ground truth; a code test, not model output"})
    print(f"[standin] modes {[e['standin_mode'] for e in ex]} -> {out}")
    return out


if __name__ == "__main__":
    main()
