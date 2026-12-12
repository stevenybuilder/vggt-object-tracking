"""Camera-head labels for the pilot (derivation in train/LABELS.md). numpy, float64.

The model sees re-aimed crops; the object is the static world. For frame k with true pose T_cam_obj[k] = [R_k | t_k]
(original camera, OpenCV axes) and model-input camera V'_k = Rz(roll_k) V_k (V_k = V_virtual_from_orig, roll_k = the
in-plane augmentation angle, 0 when off), VGGT's convention (world = model camera 0, extrinsic = camera-from-world):
    E_k = V'_k R_rel[k] V'_0^T,   R_rel[k] = R_k R_0^T
    t_k' = V'_k (t_k - R_rel[k] t_0) / s,   s = mean distance from camera 0 to the object's surface points
    (clip.json sample_points_obj), else |t_0|; VGGT divides by the mean distance of the valid world points.
The evaluation (track/run_vggt.py extrinsics_to_R_rel_cam) inverts the rotation part: R_rel = V'_k^T (E_k E_0^T) V'_0.
"""
import numpy as np


def rz(theta):
    """Rotation by theta (rad) about the optical axis, OpenCV camera axes; batched over theta's shape."""
    th = np.asarray(theta, np.float64)
    c, s = np.cos(th), np.sin(th)
    R = np.zeros(th.shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1.0
    return R


def r_rel_cam(T_cam_obj):
    R = np.asarray(T_cam_obj, np.float64)[:, :3, :3]
    return R @ R[0].T


def camera_labels(T_cam_obj, V, roll=None, pts_obj=None):
    """-> extrinsics (N,3,4) in VGGT's convention, the model-input cameras V' (N,3,3), scale s (m)."""
    T = np.asarray(T_cam_obj, np.float64)
    R, t = T[:, :3, :3], T[:, :3, 3]
    V = np.asarray(V, np.float64)
    Vp = V if roll is None else rz(roll) @ V
    Rrel = R @ R[0].T
    E = Vp @ Rrel @ Vp[0].T
    if pts_obj is None:
        s = float(np.linalg.norm(t[0]))
    else:
        s = float(np.linalg.norm(np.asarray(pts_obj, np.float64) @ R[0].T + t[0], axis=1).mean())
    tt = np.einsum("nij,nj->ni", Vp, t - np.einsum("nij,j->ni", Rrel, t[0])) / s
    return np.concatenate([E, tt[..., None]], -1), Vp, s


def roll_homography(K, theta):
    """Pixel map original crop -> crop of the camera rotated by Rz(theta): H = K Rz K^-1 (K: 3x3 crop intrinsics)."""
    K = np.asarray(K, np.float64)
    return K @ rz(theta) @ np.linalg.inv(K)


def fov_from_K(K, hw):
    """VGGT's pose-encoding field of view (fov_h, fov_w) for intrinsics K at image size hw."""
    H, W = hw
    K = np.asarray(K, np.float64)
    return 2 * np.arctan((H / 2) / K[..., 1, 1]), 2 * np.arctan((W / 2) / K[..., 0, 0])
