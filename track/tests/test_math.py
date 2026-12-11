"""Unit tests of the rotation, gyro, hand-eye and IRLS code (synthetic inputs; not about VGGT).

  .venv-sim/bin/python track/tests/test_math.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import fuse  # noqa: E402

DEMO = os.path.join(C.PROJECT_ROOT, "sim", "out", "demo_scan")
RESULTS = {}


def record(name, **kv):
    RESULTS[name] = kv
    print(f"  {name}: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items()))


def test_integrate_constant_rate():
    w0 = np.array([0.3, -1.1, 0.7])
    t = np.arange(0, 2.0001, 0.01)
    w = np.tile(w0, (len(t), 1))
    R = C.integrate_gyro(t, w, 0.123, 1.777)
    err = float(C.angle_between_deg(R, C.exp(w0 * (1.777 - 0.123))))
    record("integrate_constant_rate", err_deg=err)
    assert err < 1e-9


def test_integrate_two_axis_convergence():
    """Non-commuting rate: 100 Hz midpoint/exp result vs a 20 kHz reference."""
    f = lambda t: np.stack([np.sin(3 * t), 0.5 * np.cos(2 * t), 1.0 + 0 * t], 1)
    t100, tref = np.arange(0, 1.5001, 0.01), np.arange(0, 1.5000001, 0.00005)
    R100 = C.integrate_gyro(t100, f(t100), 0.05, 1.45)
    Rref = C.integrate_gyro(tref, f(tref), 0.05, 1.45)
    err = float(C.angle_between_deg(R100, Rref))
    record("integrate_two_axis_100Hz_vs_20kHz", err_deg=err)
    assert err < 0.01


def test_demo_scan_gyro_reproduces_R_rel_cam():
    """Noise-free object gyro, mount rotation from gt: Y G_0k Y^T must equal gt R_rel_cam."""
    gt = C.load_gt(DEMO)
    ft = C.read_frame_times(DEMO)
    t, w = C.read_gyro(DEMO, "obj", noise_free=True)
    Y = np.array(gt["frames"][0]["T_cam_obj"])[:3, :3]
    P = fuse.gyro_prediction(t, w, ft, Y, np.zeros(3))
    err = max(float(C.angle_between_deg(P[k], np.array(f["R_rel_cam"]))) for k, f in enumerate(gt["frames"]))
    record("demo_scan_noise_free_gyro_vs_R_rel_cam", max_err_deg=err)
    assert err < 0.01


def test_rest_bias_demo_scan():
    gt = C.load_gt(DEMO)
    t, w = C.read_gyro(DEMO, "obj")
    b, rest, _ = fuse.rest_bias(t, w)
    bt = np.array(gt["gyro"]["bias_rad_s"]["obj"])
    err = float(np.degrees(np.abs(b - bt)).max())
    record("rest_bias_demo_scan", n_rest=int(rest.sum()), max_axis_err_dps=err,
           true_bias_norm_dps=float(np.degrees(np.linalg.norm(bt))))
    assert err < 0.1


def _random_motion(rng, N, one_axis, n_g=None):
    D = []
    for _ in range(N - 1):
        if one_axis:
            D.append(C.exp(n_g * np.radians(rng.uniform(20, 40)) + rng.normal(0, 1e-4, 3)))
        else:
            D.append(C.exp(C.random_unit(rng) * np.radians(rng.uniform(20, 40))))
    return C.chain(D)


def test_hand_eye_general_motion_with_outliers():
    rng = np.random.default_rng(1)
    Y = C.exp(C.random_unit(rng) * 2.0)
    G = _random_motion(rng, 12, False)
    Z = np.array([Y @ g @ Y.T for g in G])
    for k in range(1, 12):
        Z[k] = C.exp(rng.normal(0, np.radians(0.5), 3)) @ Z[k]
    bad = [3, 7, 10]
    for k in bad:
        Z[k] = C.exp(C.random_unit(rng) * np.radians(rng.uniform(30, 90))) @ Z[k]
    he = fuse.hand_eye_ransac(Z, G, np.ones(12, bool))
    err = float(C.angle_between_deg(he["Y"], Y))
    share_bad = max(he["pair_inlier_share_per_frame"][k] for k in bad)
    record("hand_eye_general_motion_3_of_12_outliers", degenerate=he["degenerate"], Y_err_deg=err,
           max_pair_inlier_share_on_outlier_frames=share_bad)
    assert not he["degenerate"] and err < 1.0 and share_bad < 0.2


def test_hand_eye_one_axis_degenerate():
    rng = np.random.default_rng(2)
    Y = C.exp(C.random_unit(rng) * 2.0)
    n_g = C.random_unit(rng)
    G = _random_motion(rng, 10, True, n_g)
    Z = np.array([C.exp(rng.normal(0, np.radians(0.5), 3)) @ Y @ g @ Y.T for g in G])
    Z[0] = np.eye(3)
    Z[5] = C.exp(C.random_unit(rng) * np.radians(60)) @ Z[5]
    he = fuse.hand_eye_ransac(Z, G, np.ones(10, bool))
    axis_err = float(np.degrees(np.arccos(np.clip(he["Y"] @ n_g @ (Y @ n_g), -1, 1))))
    pred_err = max(float(C.angle_between_deg(he["Y"] @ g @ he["Y"].T, Y @ g @ Y.T)) for g in G)
    # the free twist: Y and Y Rot(n_g, phi) predict the same rotations for turns about n_g
    Gp = np.array([C.exp(n_g * a) for a in np.radians([10, 95, 170, 250])])
    Yt = Y @ C.exp(n_g * np.radians(73))
    twist = max(float(C.angle_between_deg(Yt @ g @ Yt.T, Y @ g @ Y.T)) for g in Gp)
    record("hand_eye_one_axis", degenerate=he["degenerate"], turn_axis_err_deg=axis_err,
           max_prediction_err_deg=pred_err, twist_73deg_prediction_change_deg=twist)
    assert he["degenerate"] and axis_err < 1.0 and pred_err < 1.0 and twist < 1e-9


def test_irls_recovers_bias_and_rejects_outliers():
    """One-axis turn like the simulator (30 deg per 0.5 s, wobbly speed), bias 0.5 dps, no rest samples,
    camera noise 1 deg, two gross camera errors. IRLS starts from zero bias."""
    rng = np.random.default_rng(3)
    Y = C.exp(C.random_unit(rng) * 2.0)
    n_g = C.random_unit(rng)
    a, T, N = np.radians(60), 0.5, 9
    t = np.arange(0, T * (N - 1) + 1e-9, 0.01)
    rate = a * (1 - 0.6 * np.cos(2 * np.pi * t / T))
    theta = lambda s: a * (s - 0.6 * T / (2 * np.pi) * np.sin(2 * np.pi * s / T))
    b_true = C.random_unit(rng) * np.radians(0.5)
    w = rate[:, None] * n_g + b_true + rng.normal(0, np.radians(0.1), (len(t), 3))
    ft = T * np.arange(N)
    X_true = np.array([Y @ C.exp(n_g * theta(s)) @ Y.T for s in ft])
    Z = np.array([C.exp(rng.normal(0, np.radians(1.0), 3)) @ x for x in X_true])
    Z[0] = np.eye(3)
    for k in (4, 7):
        Z[k] = C.exp(C.random_unit(rng) * np.radians(70)) @ Z[k]
    G0 = C.chain(C.gyro_increments(t, w, ft))
    he = fuse.hand_eye_ransac(Z, G0, np.ones(N, bool))
    fu = fuse.fuse_irls(Z, np.ones(N), np.ones(N, bool), t, w, ft, he["Y"], np.zeros(3), sigma_bias_dps=2.0)
    e_f = np.array([float(C.angle_between_deg(fu["X"][k], X_true[k])) for k in range(1, N)])
    e_c = np.array([float(C.angle_between_deg(Z[k], X_true[k])) for k in range(1, N)])
    Pg = fuse.gyro_prediction(t, w, ft, he["Y"], np.zeros(3))
    e_g = np.array([float(C.angle_between_deg(Pg[k], X_true[k])) for k in range(1, N)])
    b_err_axis = float(np.degrees(abs((fu["bias"] - b_true) @ n_g)))
    record("irls_bias_and_outliers", fused_max_err_deg=float(e_f.max()), camera_max_err_deg=float(e_c.max()),
           gyro_uncorrected_max_err_deg=float(e_g.max()), bias_err_along_turn_axis_dps=b_err_axis,
           outlier_cam_weights=f"{fu['cam_weight'][4]:.4f},{fu['cam_weight'][7]:.4f}")
    assert e_f.max() < 1.0 and e_f.max() < e_g.max() and b_err_axis < 0.1
    assert fu["cam_weight"][4] < 0.01 and fu["cam_weight"][7] < 0.01


def test_pose_encoding_port_round_trip():
    import run_vggt as RV
    rng = np.random.default_rng(4)
    R = C.exp(C.random_unit(rng, 6) * rng.uniform(0, np.pi, (6, 1)))
    extr = np.concatenate([R, rng.normal(size=(6, 3, 1))], -1)
    K = np.array([[600.0, 0, 259], [0, 610.0, 196], [0, 0, 1]])
    pe = RV.extri_intri_to_pose_encoding_np(extr, np.tile(K, (6, 1, 1)), (392, 518))
    e2, i2 = RV.pose_encoding_to_extri_intri_np(pe, (392, 518))
    err = float(C.angle_between_deg(e2[:, :3, :3], R).max())
    ferr = float(np.abs(i2[:, [0, 1], [0, 1]] - [600.0, 610.0]).max())
    record("pose_encoding_port_float32_round_trip", rot_err_deg=err, focal_err_px=ferr)
    assert err < 1e-3 and ferr < 1e-2


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"ALL {len(tests)} PASS")
    C.dump_json(RESULTS, os.path.join(C.PROJECT_ROOT, "track", "results", "test_math.json"))


if __name__ == "__main__":
    main()
