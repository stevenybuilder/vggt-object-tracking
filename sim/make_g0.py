"""Simulator gate (G0): plan of 5 arms x 30 paired clips (50 frames, 30 fps), one factor added per arm.

  .venv-sim/bin/python sim/make_g0.py          # writes sim/out/g0/_plan/plan.json and the motion files (no rendering)
  .venv-sim/bin/python sim/make_g0.py --dry    # print the plan only

Arms (clip i uses the same object, grip, gyro seed and HOT3D twin track in every arm):
  A  control: current settings. Still camera 0.5 m away, 50 deg lens, turn about the vertical axis at 3 deg per frame
     on average with two slow-fast speed cycles (as the existing sweep's 60-frame clips), wrist_share 0.5, plain room.
  B  A + small object: HOT3D's lens (98.2 deg, pinhole of the undistorted Aria RGB camera) and a camera distance set
     on the runtime so the clip's median visible object area in the 518 px model input equals the twin track's.
  C  B + large turns: the object's rotation relative to the (still) camera replays the twin track's true rotation
     since frame 0 frame by frame (HOT3D R_rel_cam: varied, changing axes, up to 180 deg). Distance re-set as in B.
  D  C + moving head camera: the twin's head-camera motion and the object's own motion in the world, both relative
     to camera 0 and scaled by sim distance / HOT3D distance, and the object first seen where HOT3D saw it. The
     rotation relative to the camera is then the same as in C (now caused by head and object together).
  E  D + real background: a CC0 indoor panorama (Poly Haven, fetched on the runtime) as a skybox; room removed;
     same distance as D.
Twins: the 30 of the 83 scored HOT3D tracks at evenly spaced ranks of their median true turn; clip i takes object
OBJECTS[i % 6] and grip = the existing sweep's 30 % coverage clip grip for that object.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

SIM = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(SIM)
OUT = os.path.join(SIM, "out", "g0")
PLAN_DIR = os.path.join(OUT, "_plan")
ARMS = ["A", "B", "C", "D", "E"]
N_CLIPS, N_FRAMES, FPS = 30, 50, 30.0
OBJECTS = ["nips_box", "white_mug", "pill_bottle", "mario_figure", "wooden_sheep", "gaming_mouse"]
GRIPS = os.path.join(SIM, "out", "sweep_v1", "_search", "grips.json")
HOT3D_SCANS = os.path.join(P, "data", "hot3d_scans")
HOT3D_RES = os.path.join(P, "track", "results_hot3d")
BASE = {"views": N_FRAMES, "turn": 3.0, "turn_rate": 3.0 * FPS, "wobble_cycles": 2, "speed_wobble": 0.6,
        "wrist_share": 0.5, "light": "room", "size": "518x518", "axis": "vertical", "cam_dist": 0.5, "fovy": 50.0,
        "cam_elev": 10.0}
PATH_GYRO_RATE = 300.0   # replayed paths turn fast between frames; 300 Hz keeps the gyro self-check exact


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def hot3d_tracks():
    """Per HOT3D track: median true turn (frames 1..), median object px in the model input, gt path."""
    out = []
    for gtp in sorted(glob.glob(os.path.join(HOT3D_SCANS, "*", "gt.json"))):
        tid = os.path.basename(os.path.dirname(gtp))
        npz = glob.glob(os.path.join(HOT3D_RES, "object", tid, "vggt_object_*", "raw_outputs_slim.npz"))
        if not npz:
            continue
        g = json.load(open(gtp))
        turns = [angle_deg(np.array(f["R_rel_cam"])) for f in g["frames"][1:]]
        out.append({"track_id": tid, "turn_median_deg": float(np.median(turns)), "turn_max_deg": float(max(turns)),
                    "object_px_median": float(np.median(np.load(npz[0])["object_px_model_input"])),
                    "fx": g["intrinsics"]["fx"], "width": g["image_size"]["width"]})
    return out


def hot3d_paths(tid):
    """Motion files for the still-camera arm (C) and the moving-camera arms (D, E) from one HOT3D track."""
    g = json.load(open(os.path.join(HOT3D_SCANS, tid, "gt.json")))
    fr = g["frames"]
    T_cw = [np.array(f["T_cam_world"], float) for f in fr]
    T_co = [np.array(f["T_cam_obj"], float) for f in fr]
    R_c0w = T_cw[0][:3, :3]
    T_wo = [np.linalg.inv(a) @ b for a, b in zip(T_cw, T_co)]
    p0 = T_co[0][:3, 3]
    src = {"dataset": "HOT3D-Clips", "track_id": tid, "clip": g["source"]["clip"] if isinstance(g["source"], dict) else None,
           "frames": len(fr), "frame_dt_s": float(fr[1]["t_s"] - fr[0]["t_s"])}
    C, D, chk = [], [], 0.0
    for k in range(len(fr)):
        R_rel = np.array(fr[k]["R_rel_cam"], float)
        C.append({"R_obj_c0": R_rel.tolist()})
        T_c0_ck = T_cw[0] @ np.linalg.inv(T_cw[k])
        dR = R_c0w @ (T_wo[k][:3, :3] @ T_wo[0][:3, :3].T) @ R_c0w.T
        dp = R_c0w @ (T_wo[k][:3, 3] - T_wo[0][:3, 3])
        D.append({"R_obj_c0": dR.tolist(), "dp_obj_c0": dp.tolist(), "R_c0_ck": T_c0_ck[:3, :3].tolist(),
                  "t_c0_ck": T_c0_ck[:3, 3].tolist()})
        # self-check: camera-relative rotation and object position in camera k are those of HOT3D
        R_ck_c0 = T_c0_ck[:3, :3].T
        chk = max(chk, angle_deg((R_ck_c0 @ dR).T @ R_rel),
                  1e3 * float(np.linalg.norm(R_ck_c0 @ (p0 + dp - T_c0_ck[:3, 3]) - T_co[k][:3, 3])))
    assert chk < 1e-4, f"{tid}: path self-check {chk}"  # deg and mm (arccos near 1 limits precision)
    pc = {"source": dict(src, motion="object rotation relative to the camera (HOT3D R_rel_cam), still camera"),
          "frames": C}
    pd = {"source": dict(src, motion="HOT3D head-camera motion and object motion in the world, relative to camera 0"),
          "d0_m": float(np.linalg.norm(p0)), "u0_cam": (p0 / np.linalg.norm(p0)).tolist(), "frames": D}
    return pc, pd


def build(write=True):
    grips = json.load(open(GRIPS))["objects"]
    tracks = sorted(hot3d_tracks(), key=lambda t: (t["turn_median_deg"], t["track_id"]))
    n = len(tracks)
    twins = [tracks[int((i + 0.5) * n / N_CLIPS)] for i in range(N_CLIPS)]
    fx, wid = twins[0]["fx"], twins[0]["width"]
    fovy = float(np.degrees(2 * np.arctan((wid / 2) / fx)))
    if write:
        os.makedirs(os.path.join(PLAN_DIR, "paths"), exist_ok=True)
    plan = []
    for i, tw in enumerate(twins):
        obj = OBJECTS[i % len(OBJECTS)]
        gr = grips[obj]["clip"]["30"]
        cid = f"c{i:02d}_{obj}"
        base = dict(BASE, object=obj, seed=i, curl=gr["curl"], grip_shift=gr["grip_shift"], phase=gr["phase"])
        pc, pd = hot3d_paths(tw["track_id"])
        fc = os.path.join("sim", "out", "g0", "_plan", "paths", f"C_{tw['track_id']}.json")
        fd = os.path.join("sim", "out", "g0", "_plan", "paths", f"D_{tw['track_id']}.json")
        if write:
            json.dump(pc, open(os.path.join(P, fc), "w"))
            json.dump(pd, open(os.path.join(P, fd), "w"))
        common = {"clip_index": i, "clip_id": cid, "object": obj, "twin": tw["track_id"],
                  "twin_turn_median_deg": tw["turn_median_deg"], "target_px": tw["object_px_median"]}
        path_args = {"fovy": fovy, "fps": FPS, "gyro_rate": PATH_GYRO_RATE}
        plan.append(dict(common, arm="A", args=dict(base), tune=False))
        plan.append(dict(common, arm="B", args=dict(base, fovy=fovy), tune=True))
        plan.append(dict(common, arm="C", args=dict(base, path=fc, **path_args), tune=True))
        plan.append(dict(common, arm="D", args=dict(base, path=fd, **path_args), tune=True))
        plan.append(dict(common, arm="E", args=dict(base, path=fd, **path_args), tune="D", backdrop=True))
    meta = {"arms": ARMS, "n_clips": N_CLIPS, "n_frames": N_FRAMES, "fps": FPS, "hot3d_fovy_deg": fovy,
            "hot3d_tracks_available": n, "twins": [t["track_id"] for t in twins],
            "twin_rule": "HOT3D tracks sorted by median true turn (frames 1..49); clip i takes rank int((i+0.5)*n/30)",
            "objects": OBJECTS, "grip": "sweep_v1 grips.json objects[obj].clip['30'] (curl, grip_shift, phase)",
            "size_rule": "B, C, D: camera distance set so the median visible object px (518 px model input, label 2, "
                         "over frames 0,5,..,45,49) is within 5 % of the twin's HOT3D median; E uses D's distance"}
    if write:
        json.dump({"meta": meta, "plan": plan}, open(os.path.join(PLAN_DIR, "plan.json"), "w"), indent=1)
    return meta, plan


def argv_for(entry, out, cam_dist=None, marker_r=None, backdrop=None):
    """make_scan argv for one plan entry (paths are relative to the project root = cwd on the runtime)."""
    a = dict(entry["args"])
    if cam_dist is not None:
        a["cam_dist"] = cam_dist
    if marker_r is not None:
        a["marker_r"] = marker_r
    if backdrop is not None:
        a["backdrop"] = backdrop
    argv = []
    for k, v in a.items():
        argv += [f"--{k}", str(v)]
    return argv + ["--out", out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true")
    o = ap.parse_args()
    meta, plan = build(write=not o.dry)
    print(json.dumps(meta, indent=1))
    for p in plan[:10]:
        print(p["arm"], p["clip_id"], p["twin"], round(p["target_px"]), p["tune"], argv_for(p, "OUT"))
    print(f"{len(plan)} entries")


if __name__ == "__main__":
    main()
