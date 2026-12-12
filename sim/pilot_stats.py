"""Summary numbers of the 83 HOT3D dev tracks for the R1-pilot generator -> sim/pilot_stats.json.

  .venv-sim/bin/python sim/pilot_stats.py

The ONLY place where HOT3D enters the pilot. Reads data/hot3d_scans/*/gt.json (and, for the roll split, the stored
re-aimed crop rotations in track/results_hot3d/object_crop/*/vggt_object_crop_white/raw_outputs_slim.npz) and writes
quantiles (21-point grid, 0..100 % in 5 % steps), rank correlations and a few shares. No pose sequence, frame or mesh
is written. Knots are frames 10/20/30/40/49 of the 50-frame tracks."""
import glob
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import spearmanr

SIM = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(SIM)
SCANS = os.path.join(P, "data", "hot3d_scans")
CROP = os.path.join(P, "track", "results_hot3d", "object_crop")
OUT = os.path.join(SIM, "pilot_stats.json")
KNOTS = [10, 20, 30, 40, 49]
GRID = np.linspace(0, 1, 21)
FRAME = 518  # model-input frame; HOT3D frames are 1408 px with the same lens


def ang(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def tw(R):  # as research/loop/lit/tick_008_diag/roll.py: twist about the viewing axis, swing = the rest
    q = Rot.from_matrix(R).as_quat()
    t = (2 * np.degrees(np.arctan2(q[2], q[3])) + 180) % 360 - 180
    return t, ang(R @ Rot.from_euler("z", t, degrees=True).as_matrix().T)


def q(x):
    return np.quantile(np.asarray(x, float), GRID).round(6).tolist()


def axis(R):
    v = Rot.from_matrix(R).as_rotvec()
    return v / max(np.linalg.norm(v), 1e-12)


def object_tone(tile):
    """Mean and std of luminance (0-255, Rec. 601) over the object pixels of a white-fill crop tile (RGB uint8):
    pixels with any channel < 250, mask eroded 2 px against JPEG ringing. Same function for HOT3D and sim crops."""
    from scipy.ndimage import binary_erosion
    a = np.asarray(tile, float)
    m = binary_erosion((a < 250).any(-1), iterations=2)
    if m.sum() < 30:
        return None
    y = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])[m]
    return float(y.mean()), float(y.std())


def strip_tiles(jpg, n=6, T=224, top=16):
    """The 6 model-input tiles (336 crops thumbnailed to 224, JPEG q85) of one res_gate strip."""
    from PIL import Image
    im = np.asarray(Image.open(jpg).convert("RGB"))
    return [im[top:top + T, j * T:(j + 1) * T] for j in range(n)]


def sim_tile(crop336):
    """A 336 sim crop put through the strip's path (thumbnail to 224, JPEG q85), so both sides are measured alike."""
    from PIL import Image
    im = Image.fromarray(np.asarray(crop336)).convert("RGB")
    im.thumbnail((224, 224))
    buf = __import__("io").BytesIO()
    im.save(buf, "JPEG", quality=85)
    return np.asarray(Image.open(buf).convert("RGB"))


def tone_stats():
    strips = sorted(glob.glob(os.path.join(P, "track", "results_hot3d", "res_gate", "_strips", "*__336x336.jpg")))
    fr, tr = [], []
    for s in strips:
        v = [t for t in (object_tone(x) for x in strip_tiles(s)) if t]
        fr += v
        if v:
            tr.append(np.median(np.array(v), 0))
    fr, tr = np.array(fr), np.array(tr)
    return {"what": "object luminance (mean) and contrast (std of luminance) in the 336 x 336 re-aimed crops of the HOT3D "
                    "dev tracks (6 frames per track from track/results_hot3d/res_gate/_strips, 224 px JPEG thumbnails); "
                    "object = pixels with any channel < 250, eroded 2 px (sim/pilot_stats.py object_tone)",
            "n_tracks": int(len(tr)), "n_frames": int(len(fr)),
            "brightness_per_frame_quantiles": q(fr[:, 0]), "contrast_per_frame_quantiles": q(fr[:, 1]),
            "brightness_per_track_median_quantiles": q(tr[:, 0]), "contrast_per_track_median_quantiles": q(tr[:, 1]),
            "brightness_p5_p95_per_track": [float(np.quantile(tr[:, 0], 0.05)), float(np.quantile(tr[:, 0], 0.95))]}


def head_roll(Tcw):
    """Per frame k >= 1 with head rotation > 5 deg: (|twist about camera-0's optical axis|, swing) of R_c0_ck."""
    out = []
    for k in range(1, len(Tcw)):
        R = (Tcw[0] @ np.linalg.inv(Tcw[k]))[:3, :3]
        if ang(R) > 5:
            t, s = tw(R)
            out.append((abs(t), s))
    return out


def main():
    paths = sorted(glob.glob(os.path.join(SCANS, "*", "gt.json")))
    hroll = []
    turn, hrot, htr, dist_ratio, udir = ([] for _ in range(5))
    side_frame, side_track, dist_track, hidden, hidden_track, off0, off_all, drift = ([] for _ in range(8))
    roll = []
    for p in paths:
        g = json.load(open(p))
        F = g["frames"]
        sc = FRAME / g["image_size"]["width"]
        Tco = [np.array(f["T_cam_obj"]) for f in F]
        Tcw = [np.array(f["T_cam_world"]) for f in F]
        Rrel = [np.array(f["R_rel_cam"]) for f in F]
        turn.append([ang(Rrel[k]) for k in KNOTS])
        Tc0ck = [Tcw[0] @ np.linalg.inv(Tcw[k]) for k in KNOTS]
        hroll += head_roll(Tcw)
        hrot.append([ang(T[:3, :3]) for T in Tc0ck])
        htr.append([float(np.linalg.norm(T[:3, 3])) for T in Tc0ck])
        p_ = np.array([T[:3, 3] for T in Tco])
        d = np.linalg.norm(p_, axis=1)
        u = p_ / d[:, None]
        dist_ratio.append([d[k] / d[0] for k in KNOTS])
        udir.append([float(np.degrees(np.arccos(np.clip(u[0] @ u[k], -1, 1)))) for k in KNOTS])
        off = np.degrees(np.arccos(np.clip(u[:, 2], -1, 1)))
        off0.append(off[0]); off_all += off.tolist()
        s = np.sqrt(np.array([float(f["object_px"]) for f in F])) * sc
        side_frame += s.tolist(); side_track.append(float(np.median(s))); dist_track.append(float(np.median(d)))
        h = np.array([np.nan if f["hand_coverage"] is None else float(f["hand_coverage"]) for f in F])
        hidden += h[np.isfinite(h)].tolist(); hidden_track.append(float(np.nanmean(h)))
        if ang(Rrel[20]) > 15 and ang(Rrel[49]) > 15:
            drift.append(float(np.degrees(np.arccos(np.clip(abs(axis(Rrel[20]) @ axis(Rrel[49])), -1, 1)))))
        tid = os.path.basename(os.path.dirname(p))
        npz = glob.glob(os.path.join(CROP, tid, "vggt_object_crop_white", "raw_outputs_slim.npz"))
        if npz:
            V = np.load(npz[0])["V_virtual_from_orig"]
            R0 = Tco[0][:3, :3]
            for k in range(1, len(F)):
                Et = V[k] @ (Tco[k][:3, :3] @ R0.T) @ V[0].T
                if ang(Et) > 15:
                    roll.append(tw(Et))
    turn, hrot, htr, dist_ratio, udir = (np.array(x) for x in (turn, hrot, htr, dist_ratio, udir))
    hidden = np.array(hidden)
    roll = np.array(roll)
    rc = lambda a: np.round(spearmanr(a).correlation, 4).tolist()
    st = {
        "source": "HOT3D-Clips dev tracks (data/hot3d_scans), summary numbers only; written by sim/pilot_stats.py",
        "n_tracks": len(paths), "knots": KNOTS, "grid": GRID.round(3).tolist(),
        "frame_px": FRAME, "hot3d_frame_px": 1408,
        "turn_deg": {"what": "angle of R_rel_cam (true turn since frame 0) at each knot; quantiles over tracks",
                     "quantiles": [q(turn[:, j]) for j in range(5)], "rank_corr": rc(turn)},
        "head_rot_deg": {"what": "angle of camera-k-from-camera-0 rotation at each knot",
                         "quantiles": [q(hrot[:, j]) for j in range(5)], "rank_corr": rc(hrot)},
        "head_trans_m": {"what": "camera-k centre offset from camera 0 (m) at each knot",
                         "quantiles": [q(htr[:, j]) for j in range(5)], "rank_corr": rc(htr)},
        "object_dir_change_deg": {"what": "angle between the camera->object directions at frame 0 and the knot (camera frames)",
                                  "quantiles": [q(udir[:, j]) for j in range(5)], "rank_corr": rc(udir)},
        "distance_ratio": {"what": "object distance at the knot / at frame 0",
                           "quantiles": [q(dist_ratio[:, j]) for j in range(5)], "rank_corr": rc(dist_ratio)},
        "off_axis_frame0_deg": {"what": "angle between optical axis and object centre at frame 0", "quantiles": q(off0)},
        "off_axis_all_deg": {"what": "same, all frames", "quantiles": q(off_all)},
        "axis_drift_deg": {"what": "angle between the rotation axes of R_rel_cam at frames 20 and 49 (sign-free), tracks "
                                   "with both turns > 15 deg", "n": len(drift), "quantiles": q(drift)},
        "object_side_px": {"what": "sqrt(visible object px) scaled to the 518 frame",
                           "per_frame_quantiles": q(side_frame), "per_track_median_quantiles": q(side_track)},
        "distance_m": {"what": "per-track median camera-object distance", "per_track_median_quantiles": q(dist_track),
                       "rank_corr_with_side": round(float(spearmanr(side_track, dist_track).correlation), 4)},
        "hidden_share": {"what": "hand_coverage (1 - visible / hand-free object px; HOT3D: anything modelled)",
                         "per_frame_quantiles": q(hidden), "per_track_mean_quantiles": q(hidden_track),
                         "share_under_0.1": round(float((hidden < 0.1).mean()), 4),
                         "share_over_0.5": round(float((hidden > 0.5).mean()), 4)},
        "roll_split": {"what": "re-aimed crop camera, frames with turn > 15 deg: |twist about the viewing axis| (roll "
                               "need) and the rest (in-depth), as research/loop/lit/tick_008_diag/roll.py",
                       "n_frames": int(len(roll)), "roll_median_deg": round(float(np.median(np.abs(roll[:, 0]))), 2),
                       "in_depth_median_deg": round(float(np.median(roll[:, 1])), 2)} if len(roll) else None,
    }
    hroll = np.array(hroll)
    st["head_roll_split"] = {"what": "head rotation R_c0_ck, frames with > 5 deg: |twist about camera 0's optical axis| "
                                     "(roll) and the rest (swing)", "n_frames": int(len(hroll)),
                             "roll_median_deg": round(float(np.median(hroll[:, 0])), 2),
                             "swing_median_deg": round(float(np.median(hroll[:, 1])), 2)}
    st["object_tone"] = tone_stats()
    json.dump(st, open(OUT, "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if "quant" not in kk})
                      for k, v in st.items()}, indent=1)[:3000])
    print("turn median at knots", [st["turn_deg"]["quantiles"][j][10] for j in range(5)],
          "p90", [st["turn_deg"]["quantiles"][j][18] for j in range(5)])
    print("head rot median", [st["head_rot_deg"]["quantiles"][j][10] for j in range(5)],
          "head trans median", [st["head_trans_m"]["quantiles"][j][10] for j in range(5)])
    print("side median per track", st["object_side_px"]["per_track_median_quantiles"][10],
          "distance median", st["distance_m"]["per_track_median_quantiles"][10])


if __name__ == "__main__":
    main()
