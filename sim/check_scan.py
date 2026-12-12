"""Self-check a scan folder using only its saved files (gt.json, PNGs, gyro.csv).

  .venv-sim/bin/python sim/check_scan.py sim/out/demo_scan

(a) camera convention: project object-frame marker centres with the saved pose + K and
    compare with the centroids of the rendered markers; project mesh points and check
    they land inside the hand-free object mask.
(b) object-mount gyro (noise-free columns) integrated between frame timestamps must
    reproduce the saved relative rotation R_rel_obj.
(c) forearm-mount gyro must recover (1 - wrist_share) of the turn, and match the
    forearm rotation saved from the MuJoCo kinematic chain.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation


def project(K, T, P):
    Pc = P @ T[:3, :3].T + T[:3, 3]
    uv = Pc[:, :2] / Pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, Pc[:, 2]


def rot_angle_deg(R):
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


def integrate(t, w, t0, t1):
    """Body-frame rate samples (t, w[n,3]) -> rotation R(t1) relative to R(t0); linear interp of w."""
    ts = np.concatenate([[t0], t[(t > t0) & (t < t1)], [t1]])
    ws = np.stack([np.interp(ts, t, w[:, i]) for i in range(3)], 1)
    R = np.eye(3)
    for i in range(len(ts) - 1):
        R = R @ Rotation.from_rotvec(0.5 * (ws[i] + ws[i + 1]) * (ts[i + 1] - ts[i])).as_matrix()
    return R


def main(scan):
    gt = json.load(open(os.path.join(scan, "gt.json")))
    K = np.array(gt["intrinsics"]["K"])
    frames = gt["frames"]
    ok_all = True

    # ---------------- (a) projection
    mk_obj = np.array(gt["object"]["marker_points_obj"])
    pts_obj = np.array(gt["object"]["sample_points_obj"])
    mr = gt["config"].get("marker_r", gt["object"].get("marker_radius_m", 0.004))
    errs, inside, n_in_img, n_overlap = [], 0, 0, 0
    for fr in frames:
        T = np.array(fr["T_cam_obj"])
        mk = np.asarray(Image.open(os.path.join(scan, fr["markers"])))
        uv, zc = project(K, T, mk_obj)
        rad = K[0, 0] * mr / zc  # image radius of each marker (px)
        for i in range(len(mk_obj)):
            ys, xs = np.nonzero(mk == i + 1)
            if len(xs) < 10 or xs.min() == 0 or ys.min() == 0 or xs.max() == mk.shape[1] - 1 or ys.max() == mk.shape[0] - 1:
                continue
            # a nearer marker overlapping this one in the image cuts part of it off and moves its centroid
            if any(zc[j] < zc[i] and np.hypot(*(uv[i] - uv[j])) < rad[i] + rad[j] + 1.5 for j in range(len(mk_obj)) if j != i):
                n_overlap += 1
                continue
            errs.append(np.hypot(xs.mean() + 0.5 - uv[i, 0], ys.mean() + 0.5 - uv[i, 1]))
        free = binary_dilation(np.asarray(Image.open(os.path.join(scan, fr["mask_objfree"]))) > 0, iterations=1)
        uv, z = project(K, T, pts_obj)
        ij = np.floor(uv).astype(int)
        ok = (z > 0) & (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < free.shape[1]) & (ij[:, 1] < free.shape[0])
        n_in_img += ok.sum()
        inside += free[ij[ok, 1], ij[ok, 0]].sum()
    errs = np.array(errs)
    frac = inside / max(n_in_img, 1)
    pa = len(errs) > 0 and errs.max() < 1.0 and frac >= 0.99
    ok_all &= pa
    print(f"(a) {'PASS' if pa else 'FAIL'}  marker reprojection error over {len(errs)} marker sightings: "
          f"mean {errs.mean():.3f} px, max {errs.max():.3f} px (pass < 1 px; {n_overlap} sightings behind another "
          f"marker skipped); "
          f"mesh points inside hand-free object mask: {inside}/{n_in_img} = {100 * frac:.2f}% (pass >= 99%)")

    # ---------------- gyro
    g = np.genfromtxt(os.path.join(scan, "gyro.csv"), delimiter=",", names=True)
    t = g["t_s"]
    col = lambda p, sfx="": np.stack([g[f"{p}_w{a}{sfx}"] for a in "xyz"], 1)
    w_obj, w_fa, w_obj_meas = col("obj", "_true"), col("fa", "_true"), col("obj")
    t0 = frames[0]["t_s"]

    # The gyros turn with the world. With a moving camera (per-frame cam_from_world, --path scans) the reference
    # rotations are taken relative to the world (R_world = R_cam_from_world^T R_cam); for a still camera this is the
    # same as the saved camera-relative ones.
    moving = "cam_from_world" in frames[0]

    def world_R(fr, key):
        R = np.array(fr[key])[:3, :3]
        return np.array(fr["cam_from_world"])[:3, :3].T @ R if moving else R

    # ---------------- (b) object-mount gyro vs saved poses
    eb, drift = [], []
    Rw0 = world_R(frames[0], "T_cam_obj")
    for fr in frames[1:]:
        R_gt = Rw0.T @ world_R(fr, "T_cam_obj") if moving else np.array(fr["R_rel_obj"])
        R_int = integrate(t, w_obj, t0, fr["t_s"])
        eb.append(rot_angle_deg(R_int.T @ R_gt))
        drift.append(rot_angle_deg(integrate(t, w_obj_meas, t0, fr["t_s"]).T @ R_gt))
    pb = max(eb) < 0.1
    ok_all &= pb
    path = gt["config"].get("path")
    total = max(f["turn_deg"] for f in frames) if path else (len(frames) - 1) * gt["config"]["turn"]
    print(f"(b) {'PASS' if pb else 'FAIL'}  integrated object gyro (noise off) vs saved relative rotation, "
          f"{len(eb)} frames, total turn {total:.0f} deg: max error {max(eb):.5f} deg (pass < 0.1 deg). "
          f"[info: with bias+noise on, error at last frame {drift[-1]:.2f} deg]")

    # ---------------- (c) forearm-mount gyro
    s = gt["config"]["wrist_share"]
    dt = np.diff(t)
    ang = lambda w: np.concatenate([[0], np.cumsum(0.5 * (np.linalg.norm(w[1:], axis=1) + np.linalg.norm(w[:-1], axis=1)) * dt)])
    A_obj, A_fa = ang(w_obj), ang(w_fa)
    t_last = frames[-1]["t_s"]
    ratio = (np.interp(t_last, t, A_fa) - np.interp(t0, t, A_fa)) / (np.interp(t_last, t, A_obj) - np.interp(t0, t, A_obj))
    ec = []
    R_f0 = world_R(frames[0], "T_cam_forearm")
    for fr in frames[1:]:
        R_fa_gt = R_f0.T @ world_R(fr, "T_cam_forearm")
        ec.append(rot_angle_deg(integrate(t, w_fa, t0, fr["t_s"]).T @ R_fa_gt))
    if path:  # replayed motion: the forearm is posed by roll + wrist, not a fixed share of one turn
        pc = max(ec) < 0.1
        ok_all &= pc
        print(f"(c) {'PASS' if pc else 'FAIL'}  replayed path (forearm by roll + wrist; share test not applicable, "
              f"forearm gyro sees {ratio:.4f} of the object's path length): integrated forearm gyro vs MuJoCo "
              f"forearm pose: max error {max(ec):.5f} deg (pass < 0.1 deg){' [moving camera]' if moving else ''}")
        print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
        return 0 if ok_all else 1
    pc = abs(ratio - (1 - s)) < 0.02 and max(ec) < 0.1
    ok_all &= pc
    note = "" if abs(s - 0.5) < 1e-9 else "  (note: spec asks for this check at wrist_share=0.5)"
    print(f"(c) {'PASS' if pc else 'FAIL'}  wrist_share={s}: forearm gyro sees {ratio:.4f} of the object turn "
          f"(expected {1 - s:.4f}; {ratio * total:.1f} of {total:.0f} deg); "
          f"vs MuJoCo forearm pose: max error {max(ec):.5f} deg{note}")
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
