"""G0b arm 4 (true in-plane rotation removed), Mac CPU: per-frame angles a_k and the checks that must pass
before any GPU time. Stored files only.

  .venv-sim/bin/python track/results_g0b/_scripts/plan_angles.py

For track frame k (stored re-aimed crop of the HOT3D dev run):
  Rt_k  = R_cam_obj[k] R_cam_obj[0]^T                 truth, original camera
  V_k   = V_virtual_from_orig[k]                      stored re-aimed virtual camera
  Et_k  = V_k Rt_k V_0^T, phi_k = atan2(Et[1,0]-Et[0,1], Et[0,0]+Et[1,1])   true roll in the re-aimed cameras
  V'_k  = Rz(a_k) V_k, a_0 = 0, a_k chosen so that E't_k = V'_k Rt_k V'_0^T has zero roll.
Writes track/results_g0b/roll_removed/_plan/angles.json (a_k, stored V and K_v per track: the runtime driver
uses exactly these) and _checks/cpu_checks.json, _checks/amodal_sheet.png:
  (i)  round trip through run_vggt's own conversion with truth in place of the prediction (float64)
  (ii) roll needed after removal
  (iii a) the object's gt sample points projected into the crop before / after: share outside the crop
  (the image contact sheet (iii b) is rendered on the runtime from the real frames and masks).
"""
import csv, json, os, sys

import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(P, "track"))
import common as C  # noqa: E402
import run_vggt as RV  # noqa: E402

DEV = os.path.join(P, "track", "results_hot3d")
SCANS = os.path.join(P, "data", "hot3d_scans")
OUT = os.path.join(P, "track", "results_g0b", "roll_removed")
CROP = 518
SHEET_FRAMES = [0, 10, 20, 30, 40, 49]


def roll(E):
    return np.arctan2(E[..., 1, 0] - E[..., 0, 1], E[..., 0, 0] + E[..., 1, 1])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1], R[..., 2, 2] = c, -s, s, c, 1.0
    return R


def tracks():
    return [r["track_id"] for r in csv.DictReader(open(os.path.join(DEV, "selection.csv"))) if r["status"] == "used"]


def project(pts_cam, V, Kv):
    q = pts_cam @ V.T @ Kv.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def main():
    tids = tracks()
    plan, chk = {}, {}
    worst = {"i_roundtrip_deg": 0.0, "i_roundtrip_f32_deg": 0.0, "ii_roll_after_deg": 0.0,
             "gt_Rrel_vs_Tcamobj_max_abs": 0.0, "sign_check_other_sign_max_deg": 0.0}
    rng = np.random.default_rng(0)
    for tid in tids:
        z = np.load(os.path.join(DEV, "object_crop", tid, "vggt_object_crop_white", "raw_outputs_slim.npz"))
        V, Kv = z["V_virtual_from_orig"].astype(np.float64), z["K_prepared"].astype(np.float64)
        gt = C.load_gt(os.path.join(SCANS, tid))
        F = gt["frames"]
        Rco = np.array([np.array(f["T_cam_obj"], float)[:3, :3] for f in F])
        Rt = np.einsum("kij,lj->kil", Rco, Rco[0])  # R_cam_obj[k] R_cam_obj[0]^T
        worst["gt_Rrel_vs_Tcamobj_max_abs"] = max(worst["gt_Rrel_vs_Tcamobj_max_abs"],
                                                  float(np.abs(Rt - np.array([f["R_rel_cam"] for f in F])).max()))
        Et = np.einsum("kij,kjl,ml->kim", V, Rt, V[0])  # V_k Rt_k V_0^T
        phi = roll(Et)
        # sign: roll(Rz(a) E) = a + roll(E), so a_k = -phi_k; check both signs numerically
        a = -phi
        a[0] = 0.0
        Vp = np.einsum("kij,kjl->kil", Rz(a), V)
        Ep = np.einsum("kij,kjl,ml->kim", Vp, Rt, Vp[0])
        after = np.degrees(np.abs(roll(Ep)))
        Vbad = np.einsum("kij,kjl->kil", Rz(-a), V)
        bad = np.degrees(np.abs(roll(np.einsum("kij,kjl,ml->kim", Vbad, Rt, Vbad[0]))))
        worst["ii_roll_after_deg"] = max(worst["ii_roll_after_deg"], float(after.max()))
        worst["sign_check_other_sign_max_deg"] = max(worst["sign_check_other_sign_max_deg"], float(bad.max()))
        # (i) round trip through run_vggt's conversion: truth as VGGT would output it (frame 0 not identity:
        # random gauge on the model world), then back with V'
        G = C.exp(C.random_unit(rng) * np.radians(5.0))
        Rext = RV.R_rel_cam_to_extrinsic_rot(Rt, Vp) @ G  # camera-from-world of each virtual camera
        ext = np.concatenate([Rext, np.zeros((len(F), 3, 1))], -1)
        back = RV.extrinsics_to_R_rel_cam(ext, Vp)
        rt = max(float(C.angle_between_deg(back[k], Rt[k])) for k in range(len(F)))
        back32 = RV.extrinsics_to_R_rel_cam(ext.astype(np.float32), Vp)
        rt32 = max(float(C.angle_between_deg(back32[k], Rt[k])) for k in range(len(F)))
        worst["i_roundtrip_deg"] = max(worst["i_roundtrip_deg"], rt)
        worst["i_roundtrip_f32_deg"] = max(worst["i_roundtrip_f32_deg"], rt32)
        # (iii a) amodal: gt sample points of the object, projected into the crop with V and with V'
        S = np.array(gt["object"]["sample_points_obj"], float)
        out_b, out_a, rad_b = [], [], []
        for k, f in enumerate(F):
            T = np.array(f["T_cam_obj"], float)
            pc = S @ T[:3, :3].T + T[:3, 3]
            ub, zb = project(pc, V[k], Kv[k])
            ua, za = project(pc, Vp[k], Kv[k])
            ins = lambda u, zz: (zz > 0) & (u[:, 0] >= 0) & (u[:, 0] <= CROP) & (u[:, 1] >= 0) & (u[:, 1] <= CROP)
            out_b.append(float(1 - ins(ub, zb).mean()))
            out_a.append(float(1 - ins(ua, za).mean()))
            rad_b.append(float(np.max(np.linalg.norm(ub - CROP / 2, axis=1)) / (CROP / 2)))
        plan[tid] = {"a_rad": a.tolist(), "a_deg": np.degrees(a).tolist(), "phi_deg": np.degrees(phi).tolist(),
                     "V_stored": V.tolist(), "Kv_stored": Kv.tolist(),
                     "T_cam_obj_ref": [f["T_cam_obj"] for f in F], "stored_R_rel_cam_pred": z["R_rel_cam_pred"].tolist()}
        chk[tid] = {"object": gt["source"]["object_name"], "recording": gt["source"].get("sequence_id"),
                    "median_abs_roll_deg": float(np.median(np.degrees(np.abs(phi[1:])))),
                    "max_abs_roll_deg": float(np.degrees(np.abs(phi)).max()),
                    "roll_after_max_deg": float(after.max()), "roundtrip_max_deg": rt, "roundtrip_f32_max_deg": rt32,
                    "amodal_out_share_before_max": max(out_b), "amodal_out_share_after_max": max(out_a),
                    "amodal_frames_cut_before": int(sum(x > 0 for x in out_b)),
                    "amodal_frames_cut_after": int(sum(x > 0 for x in out_a)),
                    "amodal_max_radius_over_half_width": max(rad_b)}
    # three tracks for the contact sheet and the plumbing check: turn mostly in-plane (median |roll| / turn >= 0.85),
    # median |roll| 30-90 deg (clearly visible, not a near-180 deg turn), no amodal cut, distinct objects
    for t in tids:
        F = C.load_gt(os.path.join(SCANS, t))["frames"]
        Rco = np.array([np.array(f["T_cam_obj"], float)[:3, :3] for f in F])
        Vt = np.array(plan[t]["V_stored"])
        turn = np.array([C.angle_deg(Vt[k] @ Rco[k] @ Rco[0].T @ Vt[0].T) for k in range(1, len(F))])
        chk[t]["median_roll_share_of_turn"] = float(np.median(np.abs(np.array(plan[t]["phi_deg"][1:])) / np.maximum(turn, 1e-9)))
    order = sorted(chk, key=lambda t: -chk[t]["median_roll_share_of_turn"])
    pick, objs = [], set()
    for t in order:
        c = chk[t]
        if c["object"] not in objs and 30 <= c["median_abs_roll_deg"] <= 90 and c["median_roll_share_of_turn"] >= 0.85 \
                and c["amodal_frames_cut_after"] == 0:
            pick.append(t)
            objs.add(chk[t]["object"])
        if len(pick) == 3:
            break
    os.makedirs(os.path.join(OUT, "_plan"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "_checks"), exist_ok=True)
    json.dump({"tracks": tids, "sheet_tracks": pick, "sheet_frames": SHEET_FRAMES, "plan": plan},
              open(os.path.join(OUT, "_plan", "angles.json"), "w"))
    allv = lambda key: [chk[t][key] for t in tids]
    summ = {"n_tracks": len(tids), "n_frames": sum(len(plan[t]["a_rad"]) for t in tids), "worst": worst,
            "pass_i": worst["i_roundtrip_deg"] < 1e-6, "pass_ii": worst["ii_roll_after_deg"] < 0.01,
            "median_abs_roll_needed_deg_frames1plus": float(np.median(np.abs(np.concatenate(
                [np.array(plan[t]["phi_deg"][1:]) for t in tids])))),
            "amodal_tracks_cut_before": int(sum(x > 0 for x in allv("amodal_frames_cut_before"))),
            "amodal_tracks_cut_after": int(sum(x > 0 for x in allv("amodal_frames_cut_after"))),
            "amodal_frames_cut_before": int(sum(allv("amodal_frames_cut_before"))),
            "amodal_frames_cut_after": int(sum(allv("amodal_frames_cut_after"))),
            "amodal_out_share_after_max": max(allv("amodal_out_share_after_max")),
            "sheet_tracks": pick, "per_track": chk}
    json.dump(summ, open(os.path.join(OUT, "_checks", "cpu_checks.json"), "w"), indent=1)
    sheet(pick, plan)
    print(json.dumps({k: v for k, v in summ.items() if k != "per_track"}, indent=1))
    for t in pick:
        print(t, {k: chk[t][k] for k in ("median_abs_roll_deg", "amodal_frames_cut_before", "amodal_frames_cut_after")})


def sheet(pick, plan):
    """Amodal silhouettes (gt sample points) in the 518 px crop, before (V) and after (V') for 6 frames."""
    from PIL import Image, ImageDraw
    T = 160
    im = Image.new("RGB", (len(SHEET_FRAMES) * T, len(pick) * 2 * (T + 14) + 16), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((3, 2), "amodal object points in the crop (gt mesh samples): rows = before (stored V) / after (V' = Rz(a) V)",
           fill=(0, 0, 0))
    y = 16
    for tid in pick:
        gt = C.load_gt(os.path.join(SCANS, tid))
        S = np.array(gt["object"]["sample_points_obj"], float)
        V, Kv, a = np.array(plan[tid]["V_stored"]), np.array(plan[tid]["Kv_stored"]), np.array(plan[tid]["a_rad"])
        for lab, Vs in (("before", V), ("after", np.einsum("kij,kjl->kil", Rz(a), V))):
            d.text((3, y), f"{tid} {lab}", fill=(0, 0, 0))
            for j, k in enumerate(SHEET_FRAMES):
                x0, y0 = j * T, y + 14
                d.rectangle([x0 + 1, y0 + 1, x0 + T - 2, y0 + T - 2], outline=(150, 150, 150))
                Tco = np.array(gt["frames"][k]["T_cam_obj"], float)
                u, _ = project(S @ Tco[:3, :3].T + Tco[:3, 3], Vs[k], Kv[k])
                for (px, py) in u * (T / CROP):
                    d.point((x0 + px, y0 + py), fill=(200, 30, 30))
                d.text((x0 + 4, y0 + T - 14), f"k={k} a={np.degrees(a[k]) if lab == 'after' else 0:.0f}", fill=(0, 0, 160))
            y += T + 14
    im.save(os.path.join(OUT, "_checks", "amodal_sheet.png"))


if __name__ == "__main__":
    main()
