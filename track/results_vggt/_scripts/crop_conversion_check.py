"""Crop-mode conversion check across all scans (diagnostic only, no tracked code involved): for every
object_crop output, the median error of R_rel as written (V_k^T E_k V_0) against two alternatives: no V correction
(E_k) and V applied the other way round (V_k E_k V_0^T). Also VGGT's predicted focal length vs the true one of the
model input, per mode, and the predicted-vs-true relative angle ratio.
  .venv-sim/bin/python track/results_vggt/_scripts/crop_conversion_check.py"""
import glob, json, os, sys
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(P, "track"))
import common as C
R = os.path.join(P, "track", "results_vggt")
rows = {"as_written": [], "no_V": [], "V_reversed": []}
big = {"as_written": [], "no_V": [], "V_reversed": []}
focal, ratio = {}, {}
for mode in ["raw", "object", "object_hand", "object_crop"]:
    for f in sorted(glob.glob(os.path.join(R, mode, "*", f"vggt_{mode}*", "raw_outputs_slim.npz"))):
        sid = f.split(os.sep)[-3]
        gt = C.load_gt(os.path.join(P, "sim/out/sweep_v1_mj41", sid))
        Rt = np.array([fr["R_rel_cam"] for fr in gt["frames"]])
        z = np.load(f)
        Rm = np.array([C.nearest_rotation(r) for r in z["extrinsic"][:, :3, :3]])
        E = Rm @ Rm[0].T
        V = z["V_virtual_from_orig"]
        fp, fi = z["intrinsic"][:, 0, 0], z["K_model_input"][:, 0, 0]
        focal.setdefault(mode, []).append(float(np.median(fp / fi)))
        conv = np.einsum("nji,njk,kl->nil", V, E, V[0])
        a_t, a_p = C.angle_deg(Rt)[1:], C.angle_deg(conv)[1:]
        sel = (a_t > 5) & (a_t < 175)
        ratio.setdefault(mode, []).extend((a_p[sel] / a_t[sel]).tolist())
        if mode != "object_crop":
            continue
        alts = {"as_written": conv, "no_V": E, "V_reversed": np.einsum("nij,njk,lk->nil", V, E, V[0])}
        vmax = float(C.angle_deg(V).max())
        for k, X in alts.items():
            e = float(np.median(C.angle_between_deg(X, Rt)[1:]))
            rows[k].append(e)
            if vmax > 3:
                big[k].append(e)
out = {"object_crop_median_of_scan_median_err_deg": {k: float(np.median(v)) for k, v in rows.items()},
       "object_crop_scans": len(rows["as_written"]),
       "object_crop_scans_with_virtual_rotation_over_3deg": len(big["as_written"]),
       "those_scans_median_err_deg": {k: (float(np.median(v)) if v else None) for k, v in big.items()},
       "as_written_better_than_V_reversed_share": float(np.mean(np.array(rows["as_written"]) < np.array(rows["V_reversed"]))),
       "pred_focal_over_true_focal_median_by_mode": {k: float(np.median(v)) for k, v in focal.items()},
       "pred_angle_over_true_angle_median_by_mode": {k: float(np.median(v)) for k, v in ratio.items()}}
json.dump(out, open(os.path.join(R, "crop_conversion_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
