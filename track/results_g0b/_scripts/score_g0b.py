"""G0b arm 4 (true in-plane rotation removed), Mac CPU scoring. Stored records only.

  .venv-sim/bin/python track/results_g0b/_scripts/score_g0b.py

Scores track/results_g0b/roll_removed/<track>/pred.json with track/score.py (same metric as every other run) ->
roll_removed/scores_per_frame.jsonl, and compares on the same frames with the stored re-aimed crop run
(track/results_hot3d/object_crop/<track>/vggt_object_crop_white/pred.json, re-scored here with the same code).
Writes roll_removed/summary.md. Roll / in-depth split as track/results_hot3d_test/_scripts/extra_scores.py:
for a rotation E in a camera, roll = atan2(E[1,0]-E[0,1], E[0,0]+E[1,1]) (twist about the optical axis),
in-depth = arccos(E[2,2]) (tilt of the optical axis); roll ratio = median(give / need) on frames that need
> 15 deg of turn and > 10 deg of roll."""
import csv, json, os, sys

import numpy as np

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(P, "track"))
import common as C  # noqa: E402
import score as S  # noqa: E402

DEV = os.path.join(P, "track", "results_hot3d")
SCANS = os.path.join(P, "data", "hot3d_scans")
G = os.path.join(P, "track", "results_g0b")
RR = os.path.join(G, "roll_removed")
PL = os.path.join(G, "plumbing")
BINS = [(0, 15, "< 15 deg"), (15, 45, "15-45 deg"), (45, 90, "45-90 deg"), (90, 181, "> 90 deg")]


def ang(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def tw(R):
    return (float(np.degrees(np.arctan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1]))),
            float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))


def rel(p):
    return os.path.relpath(p, P)


def main():
    plan = json.load(open(os.path.join(RR, "_plan", "angles.json")))
    tids = plan["tracks"]
    done = [t for t in tids if os.path.exists(os.path.join(RR, t, "pred.json"))]
    new_lines, rows = [], []
    for t in done:
        scan = os.path.join(SCANS, t)
        ln = S.score_pred(os.path.join(RR, t, "pred.json"), scan)
        lo = S.score_pred(os.path.join(DEV, "object_crop", t, "vggt_object_crop_white", "pred.json"), scan)
        new_lines += ln
        gt = C.load_gt(scan)
        F = gt["frames"]
        V = np.array(plan["plan"][t]["V_stored"])
        a = np.array(json.load(open(os.path.join(RR, t, "angles.json")))["a_rad"])
        Vp = np.array([np.array([[np.cos(x), -np.sin(x), 0], [np.sin(x), np.cos(x), 0], [0, 0, 1]]) @ v for x, v in zip(a, V)])
        zV = np.load(os.path.join(RR, t, "raw_outputs_slim.npz"))["V_virtual_from_orig"]
        assert np.abs(zV - Vp).max() < 1e-9, t  # the run used exactly V' = Rz(a) V
        Rn = np.array([f["R_rel_cam"] for f in json.load(open(os.path.join(RR, t, "pred.json")))["frames"]], float)
        Ro = np.array([f["R_rel_cam"] for f in json.load(open(os.path.join(DEV, "object_crop", t, "vggt_object_crop_white",
                                                                              "pred.json")))["frames"]], float)
        R0 = np.array(F[0]["T_cam_obj"])[:3, :3]
        for k in range(1, len(F)):
            Rt = np.array(F[k]["T_cam_obj"])[:3, :3] @ R0.T
            An, Ao = Rn[k] @ Rn[0].T, Ro[k] @ Ro[0].T  # re-anchored at frame 0 (as score.py)
            need_V, depth_V = tw(V[k] @ Rt @ V[0].T)
            give_o_V, dgo_V = tw(V[k] @ Ao @ V[0].T)
            give_n_V, dgn_V = tw(V[k] @ An @ V[0].T)
            need_Vp, depth_Vp = tw(Vp[k] @ Rt @ Vp[0].T)
            give_n_Vp, dgn_Vp = tw(Vp[k] @ An @ Vp[0].T)
            rows.append(dict(t=t, obj=gt["source"]["object_name"], rec=gt["source"].get("sequence_id"), k=k,
                             err_new=ln[k]["err_deg"], err_old=lo[k]["err_deg"], turn=ang(Rt),
                             need_V=need_V, depth_V=depth_V, give_o_V=give_o_V, dgo_V=dgo_V, give_n_V=give_n_V, dgn_V=dgn_V,
                             need_Vp=need_Vp, depth_Vp=depth_Vp, give_n_Vp=give_n_Vp, dgn_Vp=dgn_Vp))
    S.write_lines(new_lines, os.path.join(RR, "scores_per_frame.jsonl"))
    A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ("t", "obj", "rec")}
    obj, rec, trk = (np.array([r[x] for r in rows]) for x in ("obj", "rec", "t"))
    en, eo, turn = A["err_new"].astype(float), A["err_old"].astype(float), A["turn"]
    L = []
    w = L.append

    def stats(m):
        return np.median(en[m]), 100 * np.mean(en[m] > 30), np.median(eo[m]), 100 * np.mean(eo[m] > 30)

    mn, sn, mo, so = stats(np.ones(len(en), bool))
    # recording bootstrap (2000 resamples of recordings, seed 0)
    rng = np.random.default_rng(0)
    recs = sorted(set(rec))
    idx = {x: np.where(rec == x)[0] for x in recs}
    bs = []
    for _ in range(2000):
        ii = np.concatenate([idx[x] for x in rng.choice(recs, len(recs))])
        bs.append((np.median(en[ii]), 100 * np.mean(en[ii] > 30), np.median(eo[ii]), 100 * np.mean(eo[ii] > 30),
                   np.median(en[ii]) - np.median(eo[ii]), np.median(en[ii]) / np.median(turn[ii])))
    bs = np.array(bs)
    ci = lambda j: f"[{np.percentile(bs[:, j], 2.5):.1f}, {np.percentile(bs[:, j], 97.5):.1f}]"
    reading = ("roll is the bottleneck" if mn <= 15 else "not the bottleneck" if mn > 22 else "partial")
    w("# G0b arm 4: stock VGGT on the re-aimed crop with the true in-plane rotation removed (HOT3D dev)")
    w("")
    w(f"Reading (fixed in advance: <= 15 deg 'roll is the bottleneck', > 22 deg 'not the bottleneck', between = partial): "
      f"**{reading}** - median error {mn:.1f} deg with the true roll removed vs {mo:.1f} deg in the stored crop, same frames.")
    w("")
    w(f"Tracks {len(done)} of {len(tids)}; frames {len(en)} (frames 1..49 of each track); recordings {len(recs)}; "
      f"objects {len(set(obj))}. Stock VGGT-1B, bf16, 50 frames, re-aimed crop (white fill, 518 px, fill 0.8, one "
      "focal per track) exactly as the stored run, except each crop is rendered with V'_k = Rz(a_k) V_k (a_0 = 0) so the "
      "true twist about the optical axis since frame 0 is zero; the prediction is mapped back with V' and scored by "
      "track/score.py against the same truth.")
    w("")
    w("| run | tracks | frames | median error (deg) | 95% interval | frames > 30 deg | 95% interval | ratio to no-rotation median |")
    w("|---|---|---|---|---|---|---|---|")
    w(f"| stored re-aimed crop | {len(done)} | {len(en)} | {mo:.1f} | {ci(2)} | {so:.1f} % | {ci(3)} | {mo / np.median(turn):.2f} |")
    w(f"| true roll removed | {len(done)} | {len(en)} | {mn:.1f} | {ci(0)} | {sn:.1f} % | {ci(1)} | {mn / np.median(turn):.2f} |")
    w("")
    w(f"No-rotation median (error of answering 'no turn') on these frames: {np.median(turn):.1f} deg. Difference of medians "
      f"(removed - stored): {mn - mo:+.1f} deg, 95% interval {ci(4)}. Intervals: 2000 resamples of recordings (seed 0).")
    w("")
    # roll and in-depth split
    m = turn > 15
    rV = m & (np.abs(A["need_V"]) > 10)
    rr = lambda give, need, mask: (np.median(give[mask] / need[mask]), np.mean(np.sign(give[mask]) == np.sign(need[mask])))
    q_o, s_o = rr(A["give_o_V"], A["need_V"], rV)
    q_n, s_n = rr(A["give_n_V"], A["need_V"], rV)
    w("## Roll and in-depth turn (frames that need more than 15 deg of turn)")
    w("")
    w("| run | camera the split is taken in | frames | roll need / give (median abs, deg) | in-depth need / give (median, deg) | roll ratio (frames, same sign) |")
    w("|---|---|---|---|---|---|")
    w(f"| stored re-aimed crop | stored re-aimed camera V | {m.sum()} | {np.median(np.abs(A['need_V'][m])):.1f} / "
      f"{np.median(np.abs(A['give_o_V'][m])):.1f} | {np.median(A['depth_V'][m]):.1f} / {np.median(A['dgo_V'][m]):.1f} | "
      f"{q_o:.2f} ({rV.sum()}, {s_o:.2f}) |")
    w(f"| true roll removed | roll-removed camera V' (what VGGT saw) | {m.sum()} | {np.median(np.abs(A['need_Vp'][m])):.4f} / "
      f"{np.median(np.abs(A['give_n_Vp'][m])):.1f} | {np.median(A['depth_Vp'][m]):.1f} / {np.median(A['dgn_Vp'][m]):.1f} | "
      "- (no roll needed) |")
    w(f"| true roll removed | mapped back to V (roll added back exactly) | {m.sum()} | {np.median(np.abs(A['need_V'][m])):.1f} / "
      f"{np.median(np.abs(A['give_n_V'][m])):.1f} | {np.median(A['depth_V'][m]):.1f} / {np.median(A['dgn_V'][m]):.1f} | "
      f"{q_n:.2f} ({rV.sum()}, {s_n:.2f}) |")
    w("")
    w("In the roll-removed cameras the needed roll is zero by construction, so any roll VGGT outputs there is error; "
      "the in-depth columns show whether the out-of-plane turn is read. The in-depth need is the same in V and V' "
      "(a rotation about the optical axis does not change it).")
    w("")
    w("## Error by true turn since frame 0")
    w("")
    w("| true turn | frames | stored crop median (deg) | removed median (deg) | stored > 30 deg | removed > 30 deg |")
    w("|---|---|---|---|---|---|")
    for lo, hi, lab in BINS:
        b = (turn >= lo) & (turn < hi)
        if b.sum():
            a1, a2, a3, a4 = stats(b)
            w(f"| {lab} | {b.sum()} | {a3:.1f} | {a1:.1f} | {a4:.1f} % | {a2:.1f} % |")
    w("")
    w("## Per object")
    w("")
    w("| object | tracks | frames | stored crop median (deg) | removed median (deg) | stored > 30 deg | removed > 30 deg | median roll needed in V (abs, deg) |")
    w("|---|---|---|---|---|---|---|---|")
    for ob in sorted(set(obj), key=lambda x: -np.sum(obj == x)):
        b = obj == ob
        a1, a2, a3, a4 = stats(b)
        w(f"| {ob} | {len(set(trk[b]))} | {b.sum()} | {a3:.1f} | {a1:.1f} | {a4:.1f} % | {a2:.1f} % | "
          f"{np.median(np.abs(A['need_V'][b])):.1f} |")
    w("")
    # checks
    cc = json.load(open(os.path.join(RR, "_checks", "cpu_checks.json")))
    wc = cc["worst"]
    w("## Checks")
    w("")
    w(f"CPU, before any GPU time (track/results_g0b/_scripts/plan_angles.py, all {cc['n_tracks']} tracks, {cc['n_frames']} frames):")
    w(f"- (i) round trip with truth in place of the prediction, through run_vggt's own conversion with a random 5 deg "
      f"gauge on the model world: max {wc['i_roundtrip_deg']:.1e} deg in float64 (pass < 1e-6); "
      f"{wc['i_roundtrip_f32_deg']:.1e} deg if the extrinsics are float32 as VGGT returns them.")
    w(f"- (ii) roll still needed after removal: max {wc['ii_roll_after_deg']:.1e} deg over all frames (pass < 0.01). "
      f"Sign: a_k = -phi_k; the other sign leaves up to {wc['sign_check_other_sign_max_deg']:.0f} deg.")
    w(f"- truth: R_cam_obj[k] R_cam_obj[0]^T equals gt R_rel_cam to {wc['gt_Rrel_vs_Tcamobj_max_abs']:.1e}.")
    w(f"- (iii) object kept inside the crop: gt mesh sample points (amodal, so hidden parts count) outside the crop in "
      f"{cc['amodal_frames_cut_before']} frames ({cc['amodal_tracks_cut_before']} tracks) before and "
      f"{cc['amodal_frames_cut_after']} frames ({cc['amodal_tracks_cut_after']} tracks) after removal; worst share of "
      f"points outside after: {100 * cc['amodal_out_share_after_max']:.1f} %.")
    pcp = os.path.join(G, "_runtime", "prep_checks.json")
    if os.path.exists(pcp):
        pc = json.load(open(pcp))["summary"]
        w(f"- (iii) on the runtime from the real masks of all {pc['tracks_checked']} tracks: object-mask pixels outside the "
          f"crop in {pc['frames_cut_before']} frames ({pc['tracks_cut_before']} tracks) before and {pc['frames_cut_after']} "
          f"frames ({pc['tracks_cut_after']} tracks) after; worst share after {100 * pc['mask_out_share_after_max']:.2f} %. "
          f"Re-converted truth vs the Mac copy: max abs difference {pc['truth_max_abs_diff']:.1e}; V and K_v recomputed "
          f"from the re-converted masks vs stored: {pc['V_recomputed_max_abs_diff']:.1e} / {pc['Kv_recomputed_max_abs_diff']:.1e}.")
        w("- (iii) contact sheet of 3 tracks whose turn is mostly in-plane (before / after, frames 0-49): "
          "_checks_runtime/contact_sheet_roll_removed.jpg. Carton (milk): after removal its in-plane orientation stays "
          "close to frame 0 in every shown frame (before, it turns by 38-57 deg). Flask: frames 10-49 stay aligned with "
          "each other (before, they lean by up to about 60 deg), but sit about 30 deg from frame 0, because between "
          "frames 0 and 10 the flask also tips toward the camera (frame 0 shows its top); zero twist about the optical "
          "axis does not keep the silhouette's 2D angle when the turn has an out-of-plane part. Mustard bottle: stable "
          "for frames 0-30; at frames 40 and 49 the turn is near 180 deg, the twist is then +-170-180 deg and the image "
          "comes out flipped (the twist is ill-conditioned near 180 deg turns). No object is cut by the corners. Sheet tracks chosen in advance by plan_angles.py (median |roll| 30-90 deg, roll >= 0.85 of "
          "the turn, distinct objects).")
    plp = os.path.join(G, "_runtime", "plumbing_check.json")
    if os.path.exists(plp):
        pl = json.load(open(plp))
        mac = plumbing_mac(plan["sheet_tracks"])
        w(f"- GPU plumbing check (a_k = 0 on {pl['tracks']} tracks, {pl['frames']} frames): angle between the new and the "
          f"stored crop predictions median {pl['median_deg']:.2f} deg, p90 {pl['p90_deg']:.2f}, max {pl['max_deg']:.2f} "
          f"(pass < 1 deg median); recomputed on the Mac from the pulled files: median {mac['median_deg']:.2f} deg; "
          f"error vs truth median {mac['err_new']:.1f} (rerun) vs {mac['err_old']:.1f} (stored).")
    w("")
    w(f"Files: roll_removed/<track>/pred.json, raw_outputs_slim.npz, angles.json (a_k used and the V / K_v "
      "reproduction check); roll_removed/_strips/<track>__roll_removed.jpg (6 model inputs); roll_removed/scores_per_frame.jsonl; "
      "scripts track/results_g0b/_scripts/, tools/colab/g0b_driver.py.")
    open(os.path.join(RR, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def plumbing_mac(tids):
    d, en, eo = [], [], []
    for t in tids:
        pj = os.path.join(PL, t, "pred.json")
        if not os.path.exists(pj):
            continue
        so = os.path.join(DEV, "object_crop", t, "vggt_object_crop_white", "pred.json")
        R = np.array([f["R_rel_cam"] for f in json.load(open(pj))["frames"]], float)
        Ro = np.array([f["R_rel_cam"] for f in json.load(open(so))["frames"]], float)
        d += [float(C.angle_between_deg(R[k], Ro[k])) for k in range(1, len(R))]
        en += [x["err_deg"] for x in S.score_pred(pj, os.path.join(SCANS, t))[1:]]
        eo += [x["err_deg"] for x in S.score_pred(so, os.path.join(SCANS, t))[1:]]
    return {"median_deg": float(np.median(d)), "max_deg": float(np.max(d)), "frames": len(d),
            "err_new": float(np.median(en)), "err_old": float(np.median(eo))}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plumbing":
        print(plumbing_mac(json.load(open(os.path.join(RR, "_plan", "angles.json")))["sheet_tracks"]))
    else:
        main()
