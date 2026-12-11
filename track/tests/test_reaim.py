"""Tests of the re-aimed crop (virtual camera), the conversion back to the original camera, and the
VGGT preprocessing replica. Uses the demo scan's ground truth.

  .venv-sim/bin/python track/tests/test_reaim.py
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import inputs as I  # noqa: E402
import run_vggt as RV  # noqa: E402

DEMO = os.path.join(C.PROJECT_ROOT, "sim", "out", "demo_scan")
RESULTS = {}


def record(name, **kv):
    RESULTS[name] = kv
    print(f"  {name}: " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in kv.items()))


def project(K, R, t, P):
    pc = P @ R.T + t
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3], pc[:, 2]


def plan(gt, size=518, fill=0.8):
    seg = I.SimMaskSegmenter(DEMO, gt["frames"])
    masks = [seg(k)["object"] for k in range(len(gt["frames"]))]
    K = np.array(gt["intrinsics"]["K"])
    Vs, Kvs, _ = I.plan_reaim(K, masks, size, fill, "scan")
    return K, Vs, Kvs, masks


def test_markers_subpixel_in_virtual_camera():
    """Warp each marker's render into the virtual camera; its centroid must match the marker centre
    projected through the virtual camera (K_v V T_cam_obj) to under 1 px."""
    gt = C.load_gt(DEMO)
    K, Vs, Kvs, _ = plan(gt)
    S = 518
    mk = np.array(gt["object"]["marker_points_obj"])
    e_v, e_o = [], []
    for k, fr in enumerate(gt["frames"]):
        T = np.array(fr["T_cam_obj"])
        lab = np.asarray(Image.open(os.path.join(DEMO, fr["markers"])))
        H = Kvs[k] @ Vs[k] @ np.linalg.inv(K)
        uv_v, _ = project(Kvs[k], Vs[k] @ T[:3, :3], Vs[k] @ T[:3, 3], mk)
        uv_o, _ = project(K, T[:3, :3], T[:3, 3], mk)
        for i in range(len(mk)):
            m = (lab == i + 1).astype(float)
            ys, xs = np.nonzero(m)
            if len(xs) < 10 or xs.min() == 0 or ys.min() == 0 or xs.max() == m.shape[1] - 1 or ys.max() == m.shape[0] - 1:
                continue
            e_o.append(np.hypot(xs.mean() + 0.5 - uv_o[i, 0], ys.mean() + 0.5 - uv_o[i, 1]))
            mw = I.warp(m, np.linalg.inv(H), (S, S), order=1, cval=0.0)
            yy, xx = np.mgrid[0:S, 0:S]
            if mw.sum() < 10 or mw[0].any() or mw[-1].any() or mw[:, 0].any() or mw[:, -1].any():
                continue
            cx, cy = (mw * (xx + 0.5)).sum() / mw.sum(), (mw * (yy + 0.5)).sum() / mw.sum()
            e_v.append(np.hypot(cx - uv_v[i, 0], cy - uv_v[i, 1]))
    zoom = Kvs[0][0, 0] / K[0, 0]
    record("markers_virtual_camera", n=len(e_v), mean_px=float(np.mean(e_v)), max_px=float(np.max(e_v)),
           zoom=float(zoom), max_px_in_original_pixels=float(np.max(e_v) / zoom),
           original_image_mean_px=float(np.mean(e_o)), original_image_max_px=float(np.max(e_o)))
    assert len(e_v) >= 30 and max(e_v) < 1.0


def outside_distance(mask, uv):
    """Sub-pixel distance from continuous points uv to the region covered by the mask's pixels (0 inside):
    distance to the square of the nearest inside pixel."""
    _, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
    H, W = mask.shape
    ij = np.clip(np.floor(uv).astype(int), 0, [W - 1, H - 1])
    cx, cy = ix[ij[:, 1], ij[:, 0]] + 0.5, iy[ij[:, 1], ij[:, 0]] + 0.5
    dx = np.maximum(np.abs(uv[:, 0] - cx) - 0.5, 0)
    dy = np.maximum(np.abs(uv[:, 1] - cy) - 0.5, 0)
    return np.hypot(dx, dy)


def test_sample_points_vs_warped_silhouette():
    """Project the 300 gt sample points (mesh vertices, many exactly on the silhouette edge) through the
    virtual camera and measure their sub-pixel distance to the warped hand-free object mask. The same
    measure in the original image is the renderer's own rasterisation floor; the warp must not add to it.
    Distances are reported in original-image pixels (virtual px / zoom)."""
    gt = C.load_gt(DEMO)
    K, Vs, Kvs, _ = plan(gt)
    S = 518
    P = np.array(gt["object"]["sample_points_obj"])
    d_v, d_o, in_v, in_o = [], [], [], []
    for k, fr in enumerate(gt["frames"]):
        T = np.array(fr["T_cam_obj"])
        free = np.asarray(Image.open(os.path.join(DEMO, fr["mask_objfree"]))) > 0
        uv_o, _ = project(K, T[:3, :3], T[:3, 3], P)
        do = outside_distance(free, uv_o)
        H = Kvs[k] @ Vs[k] @ np.linalg.inv(K)
        mw = I.warp(free.astype(float), np.linalg.inv(H), (S, S), order=1, cval=0.0) >= 0.5
        uv_v, z = project(Kvs[k], Vs[k] @ T[:3, :3], Vs[k] @ T[:3, 3], P)
        assert (z > 0).all() and (uv_v >= 0).all() and (uv_v < S).all()
        dv = outside_distance(mw, uv_v) * K[0, 0] / Kvs[k][0, 0]
        d_o.append(do), d_v.append(dv), in_o.append(do == 0), in_v.append(dv == 0)
    d_o, d_v = np.concatenate(d_o), np.concatenate(d_v)
    record("sample_points_vs_silhouette", n=int(len(d_v)), zoom=float(Kvs[0][0, 0] / K[0, 0]),
           virtual_max_outside_px_orig_units=float(d_v.max()), virtual_mean_outside_px_orig_units=float(d_v.mean()),
           original_max_outside_px=float(d_o.max()), original_mean_outside_px=float(d_o.mean()),
           virtual_share_inside=float(np.concatenate(in_v).mean()),
           original_share_inside=float(np.concatenate(in_o).mean()))
    assert d_v.max() < 1.0 and d_v.max() <= d_o.max() + 0.25


def test_crop_is_aimed_at_object():
    """The visible object's centroid maps exactly to the crop centre (homography), and the warped object
    mask's centroid lands within a few px of it (perspective moves area centroids slightly)."""
    gt = C.load_gt(DEMO)
    K, Vs, Kvs, masks = plan(gt)
    S = 518
    e_h, e_m = [], []
    for k in range(len(gt["frames"])):
        H = Kvs[k] @ Vs[k] @ np.linalg.inv(K)
        c = I.centroid_px(masks[k])
        p = H @ np.array([c[0], c[1], 1.0])
        e_h.append(np.hypot(p[0] / p[2] - S / 2, p[1] / p[2] - S / 2))
        mw = I.warp(masks[k].astype(float), np.linalg.inv(H), (S, S), order=1, cval=0.0)
        yy, xx = np.mgrid[0:S, 0:S]
        e_m.append(np.hypot((mw * (xx + 0.5)).sum() / mw.sum() - S / 2, (mw * (yy + 0.5)).sum() / mw.sum() - S / 2))
    record("crop_aim", max_homography_centre_err_px=float(max(e_h)), max_warped_mask_centroid_offset_px=float(max(e_m)))
    assert max(e_h) < 1e-6 and max(e_m) < 3.0


def test_rotation_conversion_round_trip():
    """True rotations -> VGGT-style extrinsic rotations in the virtual cameras (with an arbitrary world
    gauge) -> conversion back to the original camera. Must round-trip to under 0.01 deg."""
    gt = C.load_gt(DEMO)
    _, Vs, _, _ = plan(gt)
    R_true = np.array([f["R_rel_cam"] for f in gt["frames"]])
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial in range(20):
        G = C.exp(C.random_unit(rng) * rng.uniform(0, np.pi))
        E = RV.R_rel_cam_to_extrinsic_rot(R_true, Vs) @ G
        back = RV.extrinsics_to_R_rel_cam(np.concatenate([E, np.zeros((len(E), 3, 1))], -1), Vs)
        worst = max(worst, float(C.angle_between_deg(back, R_true).max()))
    # sanity: skipping the V correction must NOT round-trip (the test can fail)
    E = RV.R_rel_cam_to_extrinsic_rot(R_true, Vs)
    naive = np.einsum("nij,kj->nik", E, E[0])
    naive_err = float(C.angle_between_deg(naive, R_true).max())
    record("conversion_round_trip", max_err_deg=worst, without_virtual_correction_max_err_deg=naive_err)
    assert worst < 0.01 and naive_err > 0.1


def test_vggt_preprocess_replica_geometry():
    """A blob at a known spot must land at A @ spot after the replica of VGGT's loader (crop and pad;
    landscape 640x480, portrait 480x640, and the 518x518 no-op)."""
    worst = 0.0
    cases = []
    for (w, h) in ((640, 480), (480, 640), (518, 518)):
        for mode in ("crop", "pad"):
            u0, v0 = 0.61 * w + 0.3, 0.27 * h + 0.7
            yy, xx = np.mgrid[0:h, 0:w]
            blob = np.exp(-((xx + 0.5 - u0) ** 2 + (yy + 0.5 - v0) ** 2) / (2 * 4.0 ** 2))
            img = np.repeat((blob * 255).round().astype(np.uint8)[..., None], 3, 2)
            arr, A = I.vggt_preprocess_np(img, mode)
            p = A @ np.array([u0, v0, 1.0])
            g = arr[0]
            Y, X = np.mgrid[0:g.shape[0], 0:g.shape[1]]
            win = (np.abs(X + 0.5 - p[0]) < 25) & (np.abs(Y + 0.5 - p[1]) < 25)
            wgt = g * win
            c = np.array([(wgt * (X + 0.5)).sum(), (wgt * (Y + 0.5)).sum()]) / wgt.sum()
            e = float(np.hypot(*(c - p[:2])))
            worst = max(worst, e)
            cases.append(f"{w}x{h}/{mode}->{g.shape[1]}x{g.shape[0]}")
    img = (np.random.default_rng(0).random((518, 518, 3)) * 255).astype(np.uint8)
    arr, A = I.vggt_preprocess_np(img, "crop")
    noop = float(np.abs(arr.transpose(1, 2, 0) * 255 - img).max())
    record("vggt_preprocess_replica", max_blob_err_px=worst, cases=";".join(cases), noop_518_max_diff=noop)
    assert worst < 0.1 and noop < 1e-3 and np.allclose(A, np.eye(3))


def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for f in tests:
        f()
    print(f"ALL {len(tests)} PASS")
    C.dump_json(RESULTS, os.path.join(C.PROJECT_ROOT, "track", "results", "test_reaim.json"))


if __name__ == "__main__":
    main()
