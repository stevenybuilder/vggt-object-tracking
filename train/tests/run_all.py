"""CPU tests for the pilot code. One command:  .venv-train/bin/python train/tests/run_all.py
Tiny random VGGT-shaped model only (never VGGT-1B). Writes fake clips to a temporary folder."""
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.dirname(HERE)
ROOT = os.path.dirname(TRAIN)
sys.path[:0] = [TRAIN, os.path.join(ROOT, "track")]
import torch  # noqa: E402

import data as D  # noqa: E402
import labels as L  # noqa: E402
import model as M  # noqa: E402
import run_vggt as RV  # noqa: E402  (the evaluation's own conversion)
import common as C  # noqa: E402
from inputs import reaim_rotation, virtual_K  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from vggt.utils.pose_enc import extri_intri_to_pose_encoding, pose_encoding_to_extri_intri  # noqa: E402

RES = []


def check(name, ok, detail=""):
    RES.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def rand_poses(rng, n, turn_deg=180):
    """Object poses in an original camera: smooth random rotation, object 0.3-0.6 m ahead."""
    ax = rng.normal(size=3)
    R0 = Rotation.random(random_state=int(rng.integers(1 << 30))).as_matrix()
    T = np.zeros((n, 4, 4))
    for k in range(n):
        w = Rotation.from_rotvec(ax / np.linalg.norm(ax) * np.deg2rad(turn_deg) * k / (n - 1)
                                 + rng.normal(0, 0.05, 3)).as_matrix()
        T[k, :3, :3] = w @ R0
        T[k, :3, 3] = [rng.uniform(-.1, .1), rng.uniform(-.1, .1), rng.uniform(.3, .6)]
        T[k, 3, 3] = 1
    return T


def virtual_cams(rng, T, K0):
    """V per frame = the re-aim rotation toward the object's projected centre (track/inputs.reaim_rotation)."""
    out = []
    for k in range(len(T)):
        p = K0 @ T[k, :3, 3]
        out.append(reaim_rotation(K0, p[:2] / p[2] + rng.normal(0, 30, 2)))
    return np.array(out)


def label_roundtrip(rng, roll=None):
    n = 50
    K0 = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
    T = rand_poses(rng, n)
    V = virtual_cams(rng, T, K0)
    Kc = virtual_K(700.0, 336)
    ext, Vp, s = L.camera_labels(T, V, roll)
    enc = extri_intri_to_pose_encoding(torch.from_numpy(ext)[None].float(), torch.from_numpy(np.repeat(Kc[None], n, 0))[None].float(), (336, 336))
    ext2, _ = pose_encoding_to_extri_intri(enc, (336, 336), build_intrinsics=False)
    Rh = RV.extrinsics_to_R_rel_cam(ext2[0].double().numpy(), Vp)
    Rt = L.r_rel_cam(T)
    err = max(C.angle_between_deg(Rh[k], Rt[k]) for k in range(n))
    return err, ext, T, Vp, s


def test_labels():
    rng = np.random.default_rng(1)
    worst = max(label_roundtrip(rng)[0] for _ in range(20))
    check("labels: pose encoding -> eval conversion reproduces R_rel_cam (20 clips x 50 frames, re-aimed V)",
          worst < 1e-4, f"max {worst:.2e} deg")
    worst = max(label_roundtrip(rng, np.deg2rad(rng.uniform(-45, 45, 50)))[0] for _ in range(20))
    check("labels with in-plane rotation: V' = Rz(a) V, eval conversion with V' reproduces R_rel_cam", worst < 1e-4,
          f"max {worst:.2e} deg")
    _, ext, T, Vp, s = label_roundtrip(rng)
    check("labels: frame 0 = identity, zero translation", np.abs(ext[0] - np.hstack([np.eye(3), np.zeros((3, 1))])).max() < 1e-12)
    X = rng.normal(0, 0.03, (5, 3))  # object-frame points; camera-k coords must equal E_k (camera-0 coords)
    pc = [Vp[k] @ (T[k, :3, :3] @ X.T + T[k, :3, 3:]) / s for k in range(len(T))]
    e = max(np.abs(ext[k, :, :3] @ pc[0] + ext[k, :, 3:] - pc[k]).max() for k in range(len(T)))
    check("labels: translation maps camera-0 points to camera-k points (scale = |t_0|)", e < 1e-10, f"{e:.1e}")


def test_roll_image():
    """The image warp and the label agree: a projected 3-D point lands where the warped image puts it."""
    rng = np.random.default_rng(2)
    K = virtual_K(500.0, 336)
    ok = True
    for _ in range(10):
        X = np.array([rng.uniform(-.05, .05), rng.uniform(-.05, .05), 0.5])
        p = K @ X
        p = p[:2] / p[2]
        img = np.zeros((336, 336, 3), np.uint8)
        u, v = int(p[0]), int(p[1])
        img[v - 2:v + 3, u - 2:u + 3] = 255
        out, th = D.augment_clip(rng, img[None], None, K[None], {"roll": {"on": True, "max_deg": 45.0}})
        q = K @ (L.rz(th[0]) @ np.array([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], 1.0]))
        q = q[:2] / q[2]
        gy, gx = np.mgrid[0:336, 0:336]
        yy, xx = np.nonzero((out[0][..., 0] > 0.5) & ((gx - 168) ** 2 + (gy - 168) ** 2 < 140 ** 2))  # corners are white fill
        c = np.array([xx.mean() + 0.5, yy.mean() + 0.5])
        ok &= np.linalg.norm(c - q) < 1.0 and abs(th[0]) > 0
    check("in-plane rotation: warped image matches the rotated camera Rz(a) used in the label (10 angles)", ok)


def write_fake_clips(root, n_train=4, n_val=2, n=50, size=336):
    rng = np.random.default_rng(3)
    from PIL import Image
    K0 = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
    man = []
    for split, cnt in (("train", n_train), ("val", n_val)):
        for i in range(cnt):
            cid = f"{split}_{i:04d}"
            d = os.path.join(root, split, cid)
            for sub in ("crops_336", "masks_336", "full_518"):
                os.makedirs(os.path.join(d, sub))
            T = rand_poses(rng, n)
            V = virtual_cams(rng, T, K0)
            Kc = virtual_K(700.0, size)
            for k in range(n):
                m = np.zeros((size, size), np.uint8)
                m[100:236, 110:226] = 255
                im = np.full((size, size, 3), 255, np.uint8)
                im[m > 0] = rng.integers(0, 255, (int((m > 0).sum()), 3))
                Image.fromarray(im).save(os.path.join(d, "crops_336", f"{k:03d}.png"))
                Image.fromarray(m).save(os.path.join(d, "masks_336", f"{k:03d}.png"))
            for k in range(0, n, 7)[:8]:
                Image.fromarray(rng.integers(0, 255, (336, 560, 3), dtype=np.uint8)).save(
                    os.path.join(d, "full_518", f"{k:03d}.png"))
            json.dump({"fps": 30, "sample_points_obj": rng.normal(0, 0.03, (300, 3)).tolist(), "frames": [{"T_cam_obj": T[k].tolist(), "V_virtual_from_orig": V[k].tolist(), "K_336": Kc.tolist(),
                                   "hidden_share": 0.0, "turn_deg": 0.0} for k in range(n)]},
                      open(os.path.join(d, "clip.json"), "w"))
            man.append({"clip_id": cid, "split": split})
    with open(os.path.join(root, "manifest.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in man)


def test_loader(root):
    clips = [D.Clip(d) for d in D.list_clips(root, "train")]
    rng = np.random.default_rng(0)
    aug = json.load(open(os.path.join(TRAIN, "configs", "arm_a.json")))["aug"]
    ims, ext, Ks, info = D.training_sample(clips[0], rng, 12, aug)
    fr = info["frames"]
    check("loader: shapes (12,336,336,3) images, (12,3,4) labels, (12,3,3) K; frame 0 first; 12 distinct frames",
          ims.shape == (12, 336, 336, 3) and ext.shape == (12, 3, 4) and Ks.shape == (12, 3, 3) and fr[0] == 0
          and len(set(fr)) == 12 and max(fr) <= 49 and ims.dtype == np.float32, f"frames {fr}")
    sel = np.array([D.select_frames(np.random.default_rng(s)) for s in range(2000)])
    gaps = np.diff(sel, axis=1)
    check("frame selection (2,000 draws): frame 0 always, then 11 frames strided 49/11 apart from a random start in 1-5",
          (sel[:, 0] == 0).all() and sel[:, 1].min() == 1 and sel[:, 1].max() == 5 and gaps[:, 1:].min() >= 4
          and gaps[:, 1:].max() <= 5 and sel[:, -1].min() >= 45 and sel[:, -1].max() == 49)
    full = clips[0].full_frames()
    check("loader: 8 whole frames for replay", full.shape[0] == 8, str(full.shape))
    Rl = ext[:, :, :3]
    Rh = RV.extrinsics_to_R_rel_cam(Rl, info["Vp"])
    Rt = L.r_rel_cam(clips[0].T[fr])
    e = max(C.angle_between_deg(Rh[k], Rt[k]) for k in range(12))
    check("loader + augmentation (roll on): labels convert back to the true R_rel_cam", e < 1e-6, f"{e:.1e} deg")


def disc_clip(rng, n=50, f=700.0, z0=0.4, R=0.05, d=None):
    """A flat disc (radius R m, z0 m ahead, V = I) turning 90 deg in the image plane; sample points on an annulus, so
    every point moves and stays visible. Returns T, K, points, masks; with d, also writes it as a clip folder."""
    K = np.array([[f, 0, 168], [0, f, 168], [0, 0, 1.0]])
    ang = rng.uniform(0, 2 * np.pi, 300)
    rad = rng.uniform(0.6 * R, 0.9 * R, 300)
    pts = np.stack([rad * np.cos(ang), rad * np.sin(ang), np.zeros(300)], 1)
    T = np.zeros((n, 4, 4))
    for k in range(n):
        T[k, :3, :3] = Rotation.from_euler("z", 90 * k / (n - 1), degrees=True).as_matrix()
        T[k, :3, 3], T[k, 3, 3] = [0, 0, z0], 1
    gy, gx = np.mgrid[0:336, 0:336]
    disc = np.repeat(((gx + 0.5 - 168) ** 2 + (gy + 0.5 - 168) ** 2 < (f * R / z0) ** 2)[None], n, 0)
    if d:
        from PIL import Image
        for sub in ("crops_336", "masks_336"):
            os.makedirs(os.path.join(d, sub))
        for k in range(n):
            im = np.full((336, 336, 3), 255, np.uint8)
            im[disc[k]] = rng.integers(0, 200, (int(disc[k].sum()), 3))
            Image.fromarray(im).save(os.path.join(d, "crops_336", f"{k:03d}.png"))
            Image.fromarray(disc[k].astype(np.uint8) * 255).save(os.path.join(d, "masks_336", f"{k:03d}.png"))
        json.dump({"fps": 30, "sample_points_obj": pts.tolist(), "frames": [
            {"T_cam_obj": T[k].tolist(), "V_virtual_from_orig": np.eye(3).tolist(), "K_336": K.tolist(),
             "hidden_share": 0.0, "turn_deg": 0.0} for k in range(n)]}, open(os.path.join(d, "clip.json"), "w"))
    return T, K, pts, disc


def _occ_aug(**kw):
    """Only the white in-mask erasing on (unless kw switches others on): isolates it in the checks below."""
    aug = {"occlusion": dict(D.OCC_DEFAULTS, on=True)}
    aug.update(kw)
    return aug


def test_occlusion(root):
    from scipy.ndimage import binary_dilation
    from inputs import warp
    clips = [D.Clip(d) for d in D.list_clips(root, "train")]
    c = clips[0]
    cfg = json.load(open(os.path.join(TRAIN, "configs", "arm_a.json")))
    on = cfg["aug"]
    nobl = {k: v for k, v in on.items() if k != "occlusion"}
    off = dict(nobl, occlusion=dict(on["occlusion"], on=False))
    outs = []
    for aug, key, p in ((nobl, None, None), (off, (0, 0, 1), 0.5), (on, (0, 0, 1), 0.0)):
        r = np.random.default_rng(5)
        ims, ext, _, inf = D.training_sample(c, r, 12, aug, occ_key=key, occ_p=p)
        outs.append((ims, ext, r.bit_generator.state["state"]["state"]))
    check("occlusion off: no block, on: false, and on with p = 0 give identical images, labels and main-stream state",
          all(np.array_equal(outs[0][0], o[0]) and np.array_equal(outs[0][1], o[1]) and outs[0][2] == o[2]
              for o in outs[1:]))

    idx = np.arange(50)
    imgs = np.stack([c.crop(k) for k in idx])
    masks = np.stack([c.mask(k) for k in idx])

    def run(aug, key, p=1.0, seed=7, st=None):
        occ = D.occ_inputs(c, idx, key, p) if key is not None else None
        r = np.random.default_rng(seed)
        out, roll = D.augment_clip(r, imgs, masks, c.K, aug, occ, st)
        return out, roll, r.bit_generator.state["state"]["state"]

    s1, s2, s3 = {}, {}, {}
    a1, a2, a3 = run(on, (0, 3, 1), st=s1), run(on, (0, 3, 1), st=s2), run(on, (0, 3, 2), st=s3)
    h1, h3 = [np.stack([~m for m in s["masks"]]) for s in (s1, s3)]
    check("occlusion deterministic per (seed, clip, view): same key -> identical images and holes; another view -> "
          "other holes", np.array_equal(a1[0], a2[0]) and s1["hidden_realised"] == s2["hidden_realised"]
          and not np.array_equal(h1, h3), f"realised mean {np.mean(s1['hidden_realised']):.2f} vs "
          f"{np.mean(s3['hidden_realised']):.2f}")

    aug_n = dict(roll={"on": True, "max_deg": 45.0}, noise={"on": True, "p": 1.0, "max_std": 0.03})
    s_off, s_on = {}, {}
    b0 = run(dict(aug_n, occlusion=dict(D.OCC_DEFAULTS, on=False)), None, st=s_off)
    b1 = run(dict(aug_n, occlusion=dict(D.OCC_DEFAULTS, on=True)), (0, 3, 1), st=s_on)
    hole = np.stack([binary_dilation(m0 & ~m1, iterations=2) for m0, m1 in zip(s_off["masks"], s_on["masks"])])
    check("occlusion on leaves the other augmentations' draws unchanged (rolls, noise; pixels away from holes equal)",
          np.array_equal(b0[1], b1[1]) and b0[2] == b1[2] and hole.any() and np.array_equal(b0[0][~hole], b1[0][~hole]),
          f"{hole.mean():.3f} of pixels near holes")

    s = {}
    out, _, _ = run(_occ_aug(), (0, 3, 1), st=s)
    holes = masks & ~np.stack(s["masks"])
    ok = np.all(out[holes] == 1.0) and np.array_equal(np.stack(s["masks"]), masks & ~holes) and holes.any()
    ok &= np.array_equal(out[~holes], (imgs[~holes] / 255.0).astype(np.float32))
    s, aug_r = {}, _occ_aug(roll={"on": True, "max_deg": 45.0})
    out, roll, _ = run(aug_r, (0, 3, 1), st=s)
    hz, _ = D.occlusion_holes(D.occ_inputs(c, idx, (0, 3, 1), 1.0), masks, c.K, aug_r["occlusion"])
    for i in range(50):  # the rotation is applied to the holed crop and the holed mask
        Hinv = L.roll_homography(c.K[i], -roll[i])
        mw = warp((masks[i] & ~hz[i]).astype(float), Hinv, (336, 336), order=0) > 0.5
        im = imgs[i] / 255.0
        im[D.hole_white(hz[i], masks[i] & ~hz[i])] = 1.0
        ok &= np.array_equal(s["masks"][i], mw) and np.array_equal(out[i], np.clip(
            warp(im, Hinv, (336, 336), order=1, cval=1.0), 0, 1).astype(np.float32))
    ok &= hz.any()
    check("occlusion: erased pixels are white in the crop and gone from the mask; nothing else changes; with roll the "
          "holes turn with the image", ok, f"{holes.sum() / masks.sum():.2f} of visible pixels erased (no roll)")

    rng = np.random.default_rng(11)
    gap, worst, n_occ = [], -1.0, 0
    for v in range(150):
        occ = D.occ_inputs(c, idx, (1, 0, v), 1.0)
        h0 = rng.choice([0.0, 0.05, 0.2, 0.45, 0.65, 0.75, 0.9], 50)
        occ["hidden"] = list(h0)
        hz, info = D.occlusion_holes(occ, masks, c.K, D.OCC_DEFAULTS)
        if hz is None:
            continue
        n_occ += 1
        re = np.array(info["hidden_realised"])
        a_free = masks.sum((1, 2)) / (1 - h0)
        worst = max(worst, float(np.max(re - np.maximum(h0, 0.7))))
        ok = np.all(hz <= masks) and np.allclose(re - h0, hz.sum((1, 2)) / a_free) and np.all(re >= h0 - 1e-12)
        if not ok:
            break
        gap += list(re - np.maximum(np.array(info["target"]), h0))
    gap = np.abs(np.array(gap))
    check("occlusion amount: total hidden share never above max(existing, 0.7); holes only on visible pixels; "
          "realised = existing + erased / hand-free area; hits target within 0.01 on most frames",
          ok and n_occ == 150 and worst <= 1e-9 and np.mean(gap < 0.01) > 0.9,
          f"150 views x 50 frames, existing shares 0-0.9; max over cap {worst:+.3f}; within 0.01 of target "
          f"{np.mean(gap < 0.01):.2f}")

    # a flat disc turning 90 deg in the image plane: one capsule must follow its anchor point
    n = 50
    T, K, pts, disc = disc_clip(rng)
    o = dict(D.OCC_DEFAULTS, n_capsules=[1, 1], p_blob=0.0, h_range=[0.3, 0.3], drift=0.0)
    ok, moves = True, []
    for v in range(10):
        occ = {"rng": np.random.default_rng([2, v, D.OCC_TAG]), "p": 1.0, "T": T, "V": np.repeat(np.eye(3)[None], n, 0),
               "hidden": [0.0] * n, "pts": pts, "frames": np.arange(n)}
        hz, info = D.occlusion_holes(occ, disc, np.repeat(K[None], n, 0), o)
        P, d, hw = info["anchor_px"][:, 0], info["dir"][:, 0], info["half_width_px"][0]
        for k in range(n):
            yy, xx = np.nonzero(hz[k])
            q = np.stack([xx + 0.5, yy + 0.5], 1) - P[k]
            ok &= np.min(np.linalg.norm(q, axis=1)) <= hw + 1  # the anchor is under (or at the edge of) the hole
            ok &= np.max(np.abs(q[:, 0] * d[k, 1] - q[:, 1] * d[k, 0])) <= hw + 1  # and the hole is its finger
        moves.append(np.linalg.norm(P[-1] - P[0]) / (2 * hw))
    check("occlusion anchored: as the object turns 90 deg, each frame's capsule lies on the line through the projected "
          "anchor point and covers it (10 views)", ok and min(moves) > 1.5,
          f"anchor moved {min(moves):.1f}-{max(moves):.1f} capsule widths over the clip")

    cfgs = [json.load(open(os.path.join(TRAIN, "configs", f"{n}.json"))) for n in ("arm_a", "arm_b_small", "arm_b_full")]
    oc = [x["aug"]["occlusion"] for x in cfgs]
    K_views = cfgs[1]["cache_views"]
    pB = D.occlusion_p(cfgs[1]["aug"], 1 / K_views)
    check("configs: arms A, B small, B full carry the same erasing block (on, spec values); half of sampled views get "
          "holes in both arms", oc[0] == oc[1] == oc[2] == dict(D.OCC_DEFAULTS, on=True)
          and D.occlusion_p(cfgs[0]["aug"]) == 0.5 and abs((K_views - 1) / K_views * pB - 0.5) < 1e-12,
          f"arm A p {D.occlusion_p(cfgs[0]['aug'])}; arm B p {pB} on views 1..{K_views - 1}, view 0 clean")


def test_hole_edges():
    """Rendered crops have anti-aliased silhouette pixels just outside the binary mask; a hole must not leave the
    hidden part's outline behind. Erasing only (no blur, noise, jitter, roll), 4 rendered clips x 2 views x 50 frames."""
    from scipy.ndimage import binary_dilation
    pr = os.path.join(ROOT, "sim", "out", "pilot_v1")
    dirs = (D.list_clips(pr, "train") + D.list_clips(pr, "val")) if os.path.exists(pr) else []
    if not dirs:
        print("SKIP  hole edges: no rendered clips in sim/out/pilot_v1")
        return
    pick = [d for d in dirs if os.path.basename(d) in ("train_0012", "val_0005", "train_0000", "train_0007")] or dirs[:4]
    yy, xx = np.mgrid[-3:4, -3:4]
    disk3 = xx ** 2 + yy ** 2 <= 9
    aug = _occ_aug()
    nw = zone_n = 0
    vis_kept = True
    for d in pick:
        c, ci = D.Clip(d), dirs.index(d)
        idx = np.arange(c.n)
        imgs = np.stack([c.crop(k) for k in idx])
        masks = np.stack([c.mask(k) for k in idx])
        for v in (1, 2):
            st = {}
            out, _ = D.augment_clip(np.random.default_rng([0, ci, v]), imgs, masks, c.K, aug,
                                    D.occ_inputs(c, idx, (0, ci, v), 1.0), st)
            for i in range(c.n):
                vis = st["masks"][i]
                hole = masks[i] & ~vis
                vis_kept &= np.array_equal(out[i][vis], (imgs[i][vis] / 255.0).astype(np.float32))
                if hole.any():
                    zone = binary_dilation(hole, disk3) & ~vis
                    nw += int(((out[i] * 255 < 245).any(-1) & zone).sum())
                    zone_n += int(zone.sum())
    share = nw / max(zone_n, 1)
    check("occlusion holes on rendered crops: within 3 px of a hole and outside the visible mask, < 0.3% of pixels "
          "are not white (no outline of the hidden part); visible pixels unchanged", share < 0.003 and vis_kept
          and zone_n > 0, f"{100 * share:.3f}% of {zone_n:,} pixels have a channel < 245")


def test_cache_occlusion(root, tmp):
    """Arm B's views come from cache_tokens.view_images = augment_clip with the cache key; the cache stores them."""
    import cache_tokens as CT
    import train as TR
    cfg = tiny_cfg(root, "B_full", os.path.join(tmp, "cache"))
    cfg["cache_views"] = 2
    clip = D.Clip(D.list_clips(root, "train")[0])
    idx = np.arange(clip.n)
    imgs = np.stack([clip.crop(k) for k in idx])
    masks = np.stack([clip.mask(k) for k in idx])
    z = np.load(os.path.join(tmp, "cache", "train_0000.npz"))
    ims1, _, st = CT.view_images(clip, 0, 1, cfg, imgs, masks)
    occ = D.occ_inputs(clip, idx, (cfg["seed"], 0, 1), D.occlusion_p(cfg["aug"], 1 / cfg["cache_views"]))
    ims_a, _ = D.augment_clip(np.random.default_rng([cfg["seed"], 0, 1]), imgs, masks, clip.K, cfg["aug"], occ)
    torch.manual_seed(0)
    m = M.tiny_model(**cfg["tiny"]).eval()
    zz = CT.cache_clip(m, clip, 0, cfg, "cpu", False)
    tok1 = CT.forward(m, torch.from_numpy(ims1).permute(0, 3, 1, 2)[None], False)[1]
    check("arm B cache: view 1 = augment_clip with key (seed, clip, view), holes included; its tokens are what is "
          "cached; view 0 clean; per-view realised hidden share stored", np.array_equal(ims1, ims_a)
          and np.array_equal(zz["tok"][1], tok1) and bool(z["occluded"][1]) == st["occluded"] and not z["occluded"][0]
          and np.allclose(z["hidden_realised"][1], st["hidden_realised"]) and np.allclose(z["hidden_realised"][0], 0)
          and json.loads(str(z["aug_json"])) == cfg["aug"],
          f"view 1 holes: {st['occluded']}, mean realised {np.mean(st['hidden_realised']):.2f}")
    off = json.loads(json.dumps(cfg["aug"]))
    off["occlusion"]["on"] = False
    try:
        TR.TokenCache(os.path.join(tmp, "cache"), ["train_0000"], off)
        refused = False
    except AssertionError:
        refused = True
    check("arm B: training refuses a token cache made with another augmentation recipe", refused)


def tiny_cfg(root, arm, out_cache=None):
    cfg = json.load(open(os.path.join(TRAIN, "configs", {"A": "arm_a.json", "B_full": "arm_b_full.json",
                                                            "B_small": "arm_b_small.json"}[arm])))
    cfg.update(data_root=root, n_clips=0, updates=6, ckpt_every=3, tiny={"embed_dim": 32, "depth": 24, "heads": 4,
               "img_size": 336, "patch": 56}, frames_per_clip=4)
    cfg["replay"]["p"] = 0.5
    if out_cache:
        cfg["cache_dir"] = out_cache
    return cfg


def test_lora():
    import train as TR
    torch.manual_seed(0)
    m = M.tiny_model(img_size=56)
    ref = M.tiny_model(img_size=56)
    m.requires_grad_(False)
    names = M.inject_lora(m.aggregator, 8, 32.0)
    for n, p in m.aggregator.named_parameters():
        p.requires_grad_(n in names)
    tr = [n for n, p in m.named_parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    check("LoRA: only adapter parameters require grad; 24 blocks x (qkv, proj) x (A, B)", len(tr) == 96 and
          all("lora_" in n and ".global_blocks." in n for n in tr), f"{len(tr)} tensors, {n_tr:,} params (tiny, dim 32)")
    d, r = 1024, 8
    full = 24 * (r * (d + 3 * d) + r * (d + d))
    print(f"      VGGT-1B arm A trainable parameters: {full:,} (rank 8 on qkv 1024->3072 and proj 1024->1024, 24 blocks)")
    x = torch.rand(1, 3, 3, 56, 56)
    m.eval(), ref.eval()
    with torch.no_grad():
        y0, yr = m(x)[-1], ref(x)[-1]
    check("LoRA: output unchanged at initialisation (B = 0)", torch.equal(y0, yr), f"max diff {(y0 - yr).abs().max():.1e}")
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    loss = m(x)[-1].pow(2).mean()
    loss.backward()
    opt.step()
    m.eval()
    with torch.no_grad():
        y1 = m(x)[-1]
    check("LoRA: one optimisation step changes the output", (y1 - y0).abs().max() > 1e-6, f"max change {(y1 - y0).abs().max():.1e}")
    TR  # noqa: B018


def test_head_lora():
    m = M.tiny_model(img_size=56)
    ref = M.tiny_model(img_size=56)
    m.requires_grad_(False)
    names = M.inject_lora(m.camera_head, 8, 32.0, blocks="trunk")
    for n, p in m.camera_head.named_parameters():
        p.requires_grad_(n in names)
    tr = [n for n, p in m.named_parameters() if p.requires_grad]
    check("arm B small: only the head-trunk adapters require grad (2 trunk blocks x qkv, proj x A, B in the tiny head)",
          len(tr) == 8 and all(n.startswith("camera_head.trunk.") and "lora_" in n for n in tr), f"{len(tr)} tensors")
    d, r = 2048, 8
    print(f"      VGGT-1B arm B small trainable parameters: {4 * (r * (d + 3 * d) + r * (d + d)):,} "
          f"(rank 8 on qkv 2048->6144 and proj 2048->2048, 4 trunk blocks)")
    t = torch.randn(1, 6, 1, 64)
    with torch.no_grad():
        y0, yr = m.camera_head([t])[-1], ref.camera_head([t])[-1]
    check("arm B small: head output unchanged at initialisation (B = 0)", torch.equal(y0, yr))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    m.camera_head([t])[-1].pow(2).mean().backward()
    opt.step()
    with torch.no_grad():
        y1 = m.camera_head([t])[-1]
    check("arm B small: one optimisation step changes the head output", (y1 - y0).abs().max() > 1e-6,
          f"max change {(y1 - y0).abs().max():.1e}")


def run_train(cfg, out, extra=()):
    import train as TR
    p = os.path.join(out, "cfg.json")
    os.makedirs(out, exist_ok=True)
    json.dump(cfg, open(p, "w"))
    return TR.main(["--config", p, "--out", out, "--device", "cpu", *extra])


def test_resume(root, tmp, arm):
    cfg = tiny_cfg(root, arm, os.path.join(tmp, "cache") if arm.startswith("B") else None)
    if arm.startswith("B") and not os.path.exists(os.path.join(tmp, "cache", "train_0000.npz")):
        import cache_tokens as CT
        cfg["cache_views"] = 2
        json.dump(cfg, open(os.path.join(tmp, "cache_cfg.json"), "w"))
        CT.main(["--config", os.path.join(tmp, "cache_cfg.json"), "--device", "cpu"])
        z = np.load(os.path.join(tmp, "cache", "train_0000.npz"))
        check("arm B cache: tok (views, 50, 2*dim) float32 + labels + whole-frame tokens + stock replay target",
              z["tok"].shape == (2, 50, 64) and z["tok"].dtype == np.float32 and z["ext"].shape == (2, 50, 3, 4)
              and z["full_tok"].shape == (8, 64) and z["full_pose"].shape == (8, 9), str(z["tok"].shape))
    a, b = os.path.join(tmp, f"{arm}_straight"), os.path.join(tmp, f"{arm}_resumed")
    run_train(cfg, a)
    run_train(cfg, b, ["--stop_after", "3"])
    assert sorted(os.listdir(os.path.join(b, "ckpt")))[-1] == "step_000003.pt"
    run_train(cfg, b)
    sa = torch.load(os.path.join(a, "ckpt", "step_000006.pt"))["trainable"]
    sb = torch.load(os.path.join(b, "ckpt", "step_000006.pt"))["trainable"]
    diff = max((sa[k] - sb[k]).abs().max().item() for k in sa)
    la = [json.loads(l)["loss"] for l in open(os.path.join(a, "train_log.jsonl"))]
    lb = [json.loads(l)["loss"] for l in open(os.path.join(b, "train_log.jsonl"))]
    check(f"arm {arm}: stop at 3 + resume reproduces a straight 6-update run bit-for-bit (weights and losses)",
          diff == 0 and la == lb, f"max weight diff {diff:.1e}; replay updates {sum(json.loads(l)['replay'] for l in open(os.path.join(a, 'train_log.jsonl')))}")
    ck = os.path.join(a, "ckpt", "step_000006.pt")
    want = {"A": lambda k: "lora_" in k and k.startswith("aggregator.global_blocks."),
            "B_full": lambda k: k.startswith("camera_head."),
            "B_small": lambda k: "lora_" in k and k.startswith("camera_head.trunk.")}[arm]
    check(f"arm {arm}: checkpoint holds only trained parameters", all(want(k) for k in sa),
          f"{len(sa)} tensors, {sum(v.numel() for v in sa.values()):,} params, {os.path.getsize(ck) / 1e6:.2f} MB (tiny)")
    run_train(cfg, os.path.join(tmp, f"{arm}_measure"), ["--measure", "4"])
    check(f"arm {arm}: --measure writes measure.json", os.path.exists(os.path.join(tmp, f"{arm}_measure", "measure.json")))


def test_eval(root, tmp):
    import evaluate as EV
    m = M.tiny_model(img_size=336, patch=56).eval()
    sm = EV.eval_val(m, os.path.join(tmp, "ev"), "cpu", root)
    pj = json.load(open(os.path.join(tmp, "ev", "val", "val_0000", "pred.json")))
    check("evaluate: val clips -> pred.json (track-pred/1) scored by track/score.py unchanged; summary keys",
          pj["format"] == "track-pred/1" and pj["n_frames"] == 50 and sm["frames"] == 2 * 49
          and set(sm) >= {"median", "over30", "ratio", "roll_ratio"}, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in sm.items()}))
    sh = EV.eval_val(m, os.path.join(tmp, "ev"), "cpu", root, holes=True)
    dd = os.path.join(tmp, "disc", "val", "val_disc")
    disc_clip(np.random.default_rng(4), d=dd)  # anchor projections fall on the mask, as in rendered clips
    clip = D.Clip(dd)
    (i1, c1), (i2, c2) = EV.val_holes(clip), EV.val_holes(clip)
    clean = np.stack([clip.crop(k) for k in range(clip.n)]) / 255.0
    c1 = np.array(c1)
    inr = np.mean((c1 >= 0.3 - 1e-3) & (c1 <= 0.6 + 1e-3))
    check("evaluate val_holes (positive control): same holes on every call; white capsule holes on every frame at "
          "total hidden share 0.3-0.6; scored like val", np.array_equal(i1, i2) and c1.tolist() == list(c2)
          and np.all((i1 == 1.0).sum((1, 2, 3)) > (clean == 1.0).sum((1, 2, 3))) and inr >= 0.9
          and sh["frames"] == 2 * 49 and os.path.exists(os.path.join(tmp, "ev", "val_holes", "val_0000", "pred.json")),
          f"disc clip: share of frames at 0.3-0.6 {inr:.2f}, median {np.median(c1):.2f}")
    for d, med in (("stock", sm["median"]), ("run/eval", 0.6 * sm["median"])):
        os.makedirs(os.path.join(tmp, "sr", d), exist_ok=True)
        json.dump({"val": dict(sm, median=med)}, open(os.path.join(tmp, "sr", d, "summary.json"), "w"))
    os.makedirs(os.path.join(tmp, "sr", "run_measure"))
    json.dump({"frames_per_update": 24, "peak_gpu_mib": 9000.0}, open(os.path.join(tmp, "sr", "run_measure", "measure.json"), "w"))
    rows = EV.stop_rules(os.path.join(tmp, "sr", "stock"), os.path.join(tmp, "sr", "run"))
    check("evaluate: stop-rule table prints pass/fail next to stock", rows[0][3] == "PASS" and len(rows) == 2)
    rng = np.random.default_rng(0)
    st = [{"track": f"t{t}", "frame": k, "group": f"rec{t % 6}", "err": float(rng.gamma(2, 12)), "turn": 40.0,
           "need": float(rng.normal(30, 5)), "give": float(rng.normal(9, 3))} for t in range(30) for k in range(1, 50)]
    better = [dict(r, err=r["err"] * 0.7, give=r["need"] * 0.8) for r in st]
    worse = [dict(r, err=r["err"] + 10) for r in st]
    pb, pw, p0 = EV.paired(st, better, 500), EV.paired(st, worse, 500), EV.paired(st, st, 200)
    check("paired stop rule (i): better model -> intervals below 0; worse -> median interval above 0 (FAIL); same -> 0",
          pb["median_err_diff_deg"]["hi"] < 0 and pw["median_err_diff_deg"]["lo"] > 0 and pw["over30_diff_points"]["lo"] > 0
          and p0["median_err_diff_deg"]["point"] == 0 and pb["roll_ratio_diff"]["lo"] > 0 and pb["groups"] == 6,
          f"better {pb['median_err_diff_deg']}, worse {pw['median_err_diff_deg']}")


def main():
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="pilot_tests_")
    try:
        test_labels()
        test_roll_image()
        root = os.path.join(tmp, "clips")
        write_fake_clips(root)
        test_loader(root)
        test_occlusion(root)
        test_hole_edges()
        test_lora()
        test_resume(root, tmp, "A")
        test_resume(root, tmp, "B_full")
        test_cache_occlusion(root, tmp)
        test_head_lora()
        test_resume(root, tmp, "B_small")
        test_eval(root, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n_fail = sum(not ok for _, ok, _ in RES)
    print(f"\n{len(RES) - n_fail}/{len(RES)} passed in {time.time() - t0:.0f} s")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
