"""Checks of the R1-pilot generator (results in sim/out/pilot_v1/_checks/).

  .venv-sim/bin/python sim/check_pilot.py labels train_0000 train_0001 val_0000 val_0001   # needs render --debug_dir
  .venv-sim/bin/python sim/check_pilot.py parity train_0000
  .venv-sim/bin/python sim/check_pilot.py dist [--n 500]
  .venv-sim/bin/python sim/check_pilot.py sheet train_0000 train_0001 val_0000 val_0001
  .venv-sim/bin/python sim/check_pilot.py leak [--clip train_0010]
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
import argparse
import contextlib
import glob
import hashlib
import io
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation as Rot

SIM = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(SIM)
sys.path[:0] = [SIM, os.path.join(P, "track")]
import make_pilot as MP  # noqa: E402

CHK = os.path.join(MP.OUT, "_checks")
SCANS = os.path.join(CHK, "scans")


def deg(R):
    return float(np.degrees(Rot.from_matrix(R).magnitude()))


def split_of(cid):
    sp, i = cid.rsplit("_", 1)
    return sp, int(i)


def load_clip(cid):
    sp, _ = split_of(cid)
    d = os.path.join(MP.OUT, sp, cid)
    return d, json.load(open(os.path.join(d, "clip.json")))


def put(name, doc):
    os.makedirs(CHK, exist_ok=True)
    json.dump(doc, open(os.path.join(CHK, name), "w"), indent=1)
    print(json.dumps(doc, indent=1)[:4000])


# ------------------------------------------------------------------------------------------------ 1. labels
def cmd_labels(o):
    import check_scan as CK
    import run_vggt as RV
    out = {}
    for cid in o.clips:
        d, cj = load_clip(cid)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = CK.main(os.path.join(SCANS, cid))
        pl = MP.plan_clip(*split_of(cid))
        T = [np.array(f["T_cam_obj"]) for f in cj["frames"]]
        R_rel = np.array([t[:3, :3] @ T[0][:3, :3].T for t in T])
        cmd = max(deg(R_rel[k].T @ pl["R_rel_cam_cmd"][k]) for k in range(len(T)))
        V = np.array([f["V_virtual_from_orig"] for f in cj["frames"]])
        G = Rot.random(random_state=1).as_matrix()  # arbitrary model world: the conversion must not see it
        E = np.einsum("kij,kjl,ml->kim", V, R_rel, V[0]) @ G
        back = RV.extrinsics_to_R_rel_cam(np.concatenate([E, np.zeros((len(E), 3, 1))], 2), V)
        sc = max(deg(back[k].T @ R_rel[k]) for k in range(len(T)))
        P_ = np.array(cj["sample_points_obj"])
        n_in = n_all = 0
        import inputs as I
        Kf = np.array(cj["K_full_518"])
        for k, f in enumerate(cj["frames"]):  # hand-free silhouette (debug scan) taken into the crop with K_336 V K^-1
            pc = P_ @ T[k][:3, :3].T + T[k][:3, 3]
            H = np.array(f["K_336"]) @ V[k] @ np.linalg.inv(Kf)
            uv = (pc @ V[k].T) @ np.array(f["K_336"]).T
            uv = uv[:, :2] / uv[:, 2:]
            free = np.asarray(Image.open(os.path.join(SCANS, cid, "mask_objfree", f"{k:03d}.png"))) > 0
            mag = int(np.ceil(f["K_336"][0][0] / Kf[0, 0]))  # 1 full-frame px (check_scan's tolerance) in crop px
            m = binary_dilation(I.warp(free.astype(np.uint8), np.linalg.inv(H), (336, 336), order=0) > 0, iterations=mag)
            ij = np.floor(uv).astype(int)
            uvf = pc @ Kf.T
            uvf = uvf[:, :2] / uvf[:, 2:]   # points outside the full frame have no silhouette to fall in
            ok = (ij >= 0).all(1) & (ij < 336).all(1) & (uvf >= 0).all(1) & (uvf < 518).all(1)
            n_all += int(ok.sum()); n_in += int(m[ij[ok, 1], ij[ok, 0]].sum())
        lines = buf.getvalue().splitlines()
        out[cid] = {"check_scan_rc": rc, "check_scan": [l[:200] for l in lines if l[:3] in ("(a)", "(b)", "(c)")],
                    "commanded_vs_saved_max_deg": cmd, "scoring_roundtrip_max_deg": sc,
                    "points_in_handfree_silhouette_336_share": n_in / max(n_all, 1), "points_checked": n_all,
                    "pass_labels": lines[0].startswith("(a) PASS") and cmd < 0.01 and sc < 1e-6 and n_in / max(n_all, 1) >= 0.99}
    put("labels.json", out)


# ------------------------------------------------------------------------------------------------ 2. parity
def res_driver_336(img_u8):
    """Verbatim replica from tools/colab/res_driver.py install_patches (VGGT's square loader, target 336)."""
    h, w = img_u8.shape[:2]
    A = np.diag([336 / w, 336 / h, 1.0])
    im = Image.fromarray(img_u8).convert("RGB").resize((336, 336), Image.Resampling.BICUBIC)
    return np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0, A


def cmd_parity(o):
    import inputs as I
    import run_vggt as RV
    cid = o.clips[0]
    d, cj = load_clip(cid)
    sd = os.path.join(SCANS, cid)
    gt = json.load(open(os.path.join(sd, "gt.json")))
    orig = I.vggt_preprocess_np
    I.vggt_preprocess_np = lambda img, mode="crop": res_driver_336(img)
    try:
        geo = RV.prepare_scan(sd, gt, "object_crop", "white", "crop", 518, 0.8, "scan", I.SimMaskSegmenter(sd, gt["frames"]))
    finally:
        I.vggt_preprocess_np = orig
    saved = [np.asarray(Image.open(os.path.join(d, "crops_336", f"{k:03d}.png"))) for k in range(50)]
    masks = [np.asarray(Image.open(os.path.join(d, "masks_336", f"{k:03d}.png"))) > 0 for k in range(50)]
    r = {"clip": cid,
         "eval_path_vs_saved_crop_max_abs_float": max(float(np.abs(geo["model_arrays"][k] - saved[k].transpose(2, 0, 1)
                                                                   .astype(np.float32) / 255).max()) for k in range(50)),
         "eval_path_vs_saved_mask_pixels_differing": int(sum(((geo["labels_model"][k] == 2) != masks[k]).sum() for k in range(50))),
         "V_max_abs": max(float(np.abs(np.array(geo["V"][k]) - np.array(cj["frames"][k]["V_virtual_from_orig"])).max()) for k in range(50)),
         "K336_max_abs": max(float(np.abs(np.array(geo["K_model"][k]) - np.array(cj["frames"][k]["K_336"])).max()) for k in range(50))}
    # production path (in memory, no full frames on disk) rendered again from scratch
    pl = MP.plan_clip(*split_of(cid))
    tmp = os.path.join(CHK, "_parity_tmp")
    os.makedirs(tmp, exist_ok=True)
    rgbs, labs, hid, Ts = MP.render_full(pl, tmp)
    _, crops = MP.crop_clip(rgbs, labs)
    r["fresh_inmemory_render_vs_saved_crop_max_abs_u8"] = max(int(np.abs(crops[k][0].astype(int) - saved[k]).max()) for k in range(50))
    r["fresh_inmemory_vs_debug_full_frame_max_abs_u8"] = max(int(np.abs(rgbs[k].astype(int) - np.asarray(
        Image.open(os.path.join(sd, "rgb", f"{k:03d}.png")).convert("RGB")).astype(int)).max()) for k in range(50))
    r["pass"] = r["eval_path_vs_saved_crop_max_abs_float"] == 0 and r["eval_path_vs_saved_mask_pixels_differing"] == 0
    put("parity.json", r)


# ------------------------------------------------------------------------------------------------ 3. distribution
def tw(R):  # research/loop/lit/tick_008_diag/roll.py
    q = Rot.from_matrix(R).as_quat()
    t = (2 * np.degrees(np.arctan2(q[2], q[3])) + 180) % 360 - 180
    return t, deg(R @ Rot.from_euler("z", t, degrees=True).as_matrix().T)


def cmd_dist(o):
    import inputs as I
    st = json.load(open(MP.STATS_FILE))
    G = np.array(st["grid"])
    K = np.array([[MP.FOCAL, 0, 259], [0, MP.FOCAL, 259], [0, 0, 1.0]])
    clips = [("train", i) for i in range(o.n - 100)] + [("val", i) for i in range(100)]
    turn, hr, ht, side, dist, rolls, ncl, nsh, tex, hrolls = [], [], [], [], [], [], 0, 0, 0, []
    for sp, i in clips:
        pl = MP.plan_clip(sp, i)
        th = pl["turn_deg_cmd"]
        turn.append([th[k] for k in MP.KN[1:]])
        hr.append(pl["head_rot_deg_cmd"][49]); ht.append(pl["head_trans_m_cmd"][49])
        side.append(pl["side_est_px"]); dist.append(float(np.median(pl["distance_m"])))
        ncl += pl["scale_clamped"]; nsh += pl["dir_shrink"] < 1; tex += pl["texture_mismatch"]
        hrolls += [(abs(t), w) for t, w in (tw(R) for R in pl["R_c0_ck_cmd"][1:] if deg(R) > 5)]
        V = [I.reaim_rotation(K, (K @ u)[:2] / (K @ u)[2]) for u in pl["object_dir"]]
        for k in range(1, 50):
            Et = V[k] @ pl["R_rel_cam_cmd"][k] @ V[0].T
            if deg(Et) > 15:
                rolls.append(tw(Et))
    turn, rolls = np.array(turn), np.array(rolls)
    pq = [0.1, 0.25, 0.5, 0.75, 0.9]
    hq = lambda qs: [round(float(np.interp(p, G, qs)), 3) for p in pq]
    sq = lambda x: [round(float(np.quantile(x, p)), 3) for p in pq]
    rows = {f"turn at frame {k} (deg)": {"sim": sq(turn[:, j]), "HOT3D": hq(st["turn_deg"]["quantiles"][j])}
            for j, k in enumerate(MP.KN[1:])}
    rows["head rotation over the clip, frame 49 (deg)"] = {"sim": sq(hr), "HOT3D": hq(st["head_rot_deg"]["quantiles"][4])}
    rows["head translation over the clip, frame 49 (m)"] = {"sim": sq(ht), "HOT3D": hq(st["head_trans_m"]["quantiles"][4])}
    rows["object side px, clip median (sim: hull estimate, no hand)"] = {
        "sim": sq(side), "HOT3D": hq(st["object_side_px"]["per_track_median_quantiles"])}
    rows["object distance, clip median (m)"] = {"sim": sq(dist), "HOT3D": hq(st["distance_m"]["per_track_median_quantiles"])}
    import pilot_stats as PS
    hrolls = np.array(hrolls)
    cdirs = sorted(glob.glob(os.path.join(MP.OUT, "*", "*", "clip.json")))
    meas = [json.load(open(p)) for p in cdirs]
    tone = []
    for p in cdirs:  # 6 frames per clip, measured exactly as the HOT3D strips (pilot_stats.object_tone)
        tc = [PS.object_tone(PS.sim_tile(Image.open(os.path.join(os.path.dirname(p), "crops_336", f"{k:03d}.png"))))
              for k in (0, 10, 20, 30, 40, 49)]
        tone.append([t for t in tc if t])
    tf = np.array([t for c in tone for t in c])
    tt = np.array([np.median(np.array(c), 0) for c in tone if c])
    T3 = st["object_tone"]
    hs = np.array([f["hidden_share"] for c in meas for f in c["frames"] if f["hidden_share"] is not None])
    sd = [float(np.median(np.sqrt([f["object_px_visible_518"] for f in c["frames"]]))) for c in meas]
    r = {"n_clips_planned": len(clips), "quantiles": "p10 / p25 / p50 / p75 / p90", "rows": rows,
         "roll_split_turn_gt_15": {"sim_roll_median_deg": round(float(np.median(np.abs(rolls[:, 0]))), 2),
                                   "sim_in_depth_median_deg": round(float(np.median(rolls[:, 1])), 2),
                                   "sim_frames": int(len(rolls)), "HOT3D": st["roll_split"]},
         "measured_on_rendered_clips": {"n_clips": len(meas), "n_frames": int(len(hs)),
                                        "hidden_under_0.1": round(float((hs < 0.1).mean()), 3),
                                        "hidden_over_0.5": round(float((hs > 0.5).mean()), 3),
                                        "hidden_quantiles": sq(hs), "side_px_clip_median_quantiles": sq(sd),
                                        "HOT3D_hidden_under_0.1": st["hidden_share"]["share_under_0.1"],
                                        "HOT3D_hidden_over_0.5": st["hidden_share"]["share_over_0.5"],
                                        "HOT3D_hidden_quantiles": hq(st["hidden_share"]["per_frame_quantiles"])},
         "head_roll_split": {"sim_roll_median_deg": round(float(np.median(hrolls[:, 0])), 2),
                             "sim_swing_median_deg": round(float(np.median(hrolls[:, 1])), 2), "HOT3D": st["head_roll_split"]},
         "object_tone_rendered": {"n_clips": len(tt), "brightness_per_frame": sq(tf[:, 0]),
                                  "HOT3D_brightness_per_frame": hq(T3["brightness_per_frame_quantiles"]),
                                  "brightness_per_clip_median": sq(tt[:, 0]),
                                  "HOT3D_brightness_per_track_median": hq(T3["brightness_per_track_median_quantiles"]),
                                  "contrast_per_frame": sq(tf[:, 1]), "HOT3D_contrast_per_frame": hq(T3["contrast_per_frame_quantiles"]),
                                  "share_clips_outside_HOT3D_p5_p95": float(np.mean((tt[:, 0] < T3["brightness_p5_p95_per_track"][0])
                                                                                     | (tt[:, 0] > T3["brightness_p5_p95_per_track"][1])))},
         "share_scale_clamped": ncl / len(clips), "share_image_motion_shrunk": nsh / len(clips),
         "share_texture_mismatch": tex / len(clips)}
    put("dist.json", r)


# ------------------------------------------------------------------------------------------------ 4. sheet
def cmd_sheet(o):
    T, ks = 160, [int(round(x)) for x in np.linspace(0, 49, 12)]
    im = Image.new("RGB", (12 * T, len(o.clips) * (2 * T + 18)), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for r, cid in enumerate(o.clips):
        d, cj = load_clip(cid)
        y = r * (2 * T + 18)
        dr.text((3, y + 3), f"{cid}  {cj['object']}  texture: {cj['texture_from'] if cj['texture_mismatch'] else 'own'}"
                            f"  backdrop {cj['backdrop_id']}  top: full 518 frame, bottom: 336 crop", fill=(0, 0, 0))
        for j, k in enumerate(ks):
            fr = cj["frames"][k]
            full = Image.open(os.path.join(SCANS, cid, "rgb", f"{k:03d}.png")).convert("RGB").resize((T, T))
            crop = Image.open(os.path.join(d, "crops_336", f"{k:03d}.png")).convert("RGB").resize((T, T))
            im.paste(full, (j * T, y + 18)); im.paste(crop, (j * T, y + 18 + T))
            dr.rectangle([j * T, y + 18, j * T + T - 1, y + 30], fill=(0, 0, 0))
            dr.text((j * T + 2, y + 19), f"#{k} turn {fr['turn_deg']:.0f} hid {fr['hidden_share'] or 0:.2f}", fill=(255, 255, 255))
    os.makedirs(CHK, exist_ok=True)
    im.save(os.path.join(CHK, "contact_sheet.jpg"), quality=88)
    print(os.path.join(CHK, "contact_sheet.jpg"))


# ------------------------------------------------------------------------------------------------ 5. leak
HOOK = r"""
import sys, os, json, runpy
ROOT = sys.argv[1]; LOG = sys.argv[2]; seen = set()
def hook(ev, args):
    if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        seen.add(os.path.abspath(os.fsdecode(args[0])))
sys.addaudithook(hook)
sys.argv = [os.path.join(ROOT, "sim", "make_pilot.py")] + sys.argv[3:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    json.dump(sorted(seen), open(LOG, "w"), indent=0)
"""


def cmd_leak(o):
    log = os.path.join(CHK, "leak_opened_files.json")
    os.makedirs(CHK, exist_ok=True)
    sp, i = split_of(o.clip)
    cd = os.path.join(MP.OUT, sp, o.clip)
    if os.path.exists(cd):
        import shutil
        shutil.rmtree(cd)
    subprocess.run([sys.executable, "-c", HOOK, P, log, "render", "--only", o.clip], check=True)
    opened = json.load(open(log))
    allowed = os.path.abspath(MP.STATS_FILE)
    bad = [p for p in opened if p != allowed and (p.startswith(os.path.join(P, "data") + os.sep) or "hot3d" in p.lower()
                                                   or p.startswith(os.path.join(P, "track", "results")))]
    # content: no file under the output (or the generator's assets) equals any file under data/
    def hashes(root, cap=300 << 20):
        h = {}
        for dp, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(dp, f)
                if os.path.getsize(p) <= cap:
                    h[hashlib.sha256(open(p, "rb").read()).hexdigest()] = p
        return h
    hd = hashes(os.path.join(P, "data"))
    ho = hashes(MP.OUT)
    hs = hashes(os.path.join(MP.S.ASSETS, "gso", "models"))
    hs.update(hashes(MP.BG_DIR))
    same = sorted(set(hd) & (set(ho) | set(hs)))
    st = json.load(open(MP.STATS_FILE))
    def longest(x):
        return max([len(x)] + [longest(v) for v in x]) if isinstance(x, list) else (
            max([0] + [longest(v) for v in x.values()]) if isinstance(x, dict) else 0)
    import re
    import make_scan as M
    pl = MP.plan_clip(sp, i)
    tmpd = os.path.join(CHK, "_leak_tmp")
    os.makedirs(tmpd, exist_ok=True)
    cfg = MP.make_cfg(pl, tmpd)
    sc = M.Scan(cfg)  # the MuJoCo model of the clip: every file MuJoCo's own C loader opens is named in its XML
    xml_files = sorted({f if os.path.isabs(f) else os.path.join(MP.S.HAND_DIR, "assets", f)  # meshdir of the hand
                        for f in re.findall(r'file="([^"]+)"', MP.S.build_xml(cfg, sc.rig, cfg.object))})
    bad += [f for f in xml_files if not os.path.abspath(f).startswith(MP.S.ASSETS + os.sep)]
    r = {"clip_rendered_under_audit_hook": o.clip, "files_opened": len(opened),
         "mujoco_xml_files": len(xml_files), "mujoco_xml_files_outside_sim_assets": [f for f in xml_files if not
                                                                                     os.path.abspath(f).startswith(MP.S.ASSETS + os.sep)],
         "opened_from_data_or_hot3d_other_than_pilot_stats": bad,
         "opened_pilot_stats": allowed in opened,
         "files_hashed": {"data": len(hd), "pilot_output": len(ho), "generator_assets": len(hs)},
         "identical_files_between_data_and_output_or_assets": [hd[x] for x in same],
         "pilot_stats_longest_list": longest(st), "pilot_stats_bytes": os.path.getsize(MP.STATS_FILE),
         "pass": not bad and not same and longest(st) <= 21}
    put("leak.json", r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["labels", "parity", "dist", "sheet", "leak"])
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--clip", default="train_0010")
    o = ap.parse_args()
    {"labels": cmd_labels, "parity": cmd_parity, "dist": cmd_dist, "sheet": cmd_sheet, "leak": cmd_leak}[o.cmd](o)


if __name__ == "__main__":
    main()
