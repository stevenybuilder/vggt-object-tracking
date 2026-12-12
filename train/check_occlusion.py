"""Realised hidden share of the white in-mask erasing on rendered pilot clips, and a contact sheet (CPU, Mac).

  .venv-train/bin/python train/check_occlusion.py [--root sim/out/pilot_v1] [--draws 60]

Draws views exactly as training does: arm B cache views (view 0 clean, views 1..K-1 erased with p = 0.5 K/(K-1), all
50 frames) and arm A samples (p = 0.5, 12 frames from select_frames). Bins the per-frame total hidden share at
<10 / 10-50 / >50% among views with holes and over all sampled views (target, tick 013: about 49 / 46 / 6; HOT3D
dev 71 / 27 / 2). Writes <root>/_checks/occlusion_mix.json and occlusion_sheet.jpg.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402


def bins(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [round(100 * float(np.mean(x < 0.1)), 1), round(100 * float(np.mean((x >= 0.1) & (x <= 0.5))), 1),
            round(100 * float(np.mean(x > 0.5)), 1), len(x)]


def measure(clips, masks, aug, K_views, draws):
    o = aug["occlusion"]
    pB, pA = D.occlusion_p(aug, 1.0 / K_views), D.occlusion_p(aug)
    B_holes, B_all, A_holes, A_all, tgt_gap, n_views = [], [], [], [], [], {"B": [0, 0], "A": [0, 0]}
    over_cap = -1.0  # erasing never lifts a frame above max(existing share, cap)
    for r in range(draws):
        for ci, (c, m) in enumerate(zip(clips, masks)):
            idx = np.arange(c.n)
            base = [np.nan if h is None else h for h in c.hidden]
            B_all.append(base)  # view 0: clean
            for v in range(1, K_views):
                _, info = D.occlusion_holes(D.occ_inputs(c, idx, (r, ci, v), pB), m, c.K, o)
                B_all.append(info["hidden_realised"])
                n_views["B"][0] += 1
                if info["occluded"]:
                    n_views["B"][1] += 1
                    B_holes.append(info["hidden_realised"])
                    t, h0 = np.array(info["target"]), np.array(base)
                    tgt_gap.append(np.array(info["hidden_realised"]) - np.maximum(t, h0))
                    over_cap = max(over_cap, float(np.nanmax(info["hidden_realised"] - np.maximum(h0, o["cap"]))))
            idx = D.select_frames(np.random.default_rng([r, ci]), c.n, 12)
            _, info = D.occlusion_holes(D.occ_inputs(c, idx, (r, 10**6, ci), pA), m[idx], c.K[idx], o)
            A_all.append(info["hidden_realised"])
            n_views["A"][0] += 1
            if info["occluded"]:
                n_views["A"][1] += 1
                A_holes.append(info["hidden_realised"])
    gap = np.concatenate(tgt_gap)
    gap = gap[np.isfinite(gap)]
    return {"draws_per_clip": draws, "clips": len(clips),
            "p_views_1_to_K_arm_B": pB, "p_arm_A": pA,
            "share_of_views_with_holes": {k: v[1] / v[0] for k, v in n_views.items()},
            "bins_pct_lt10_10to50_gt50_nframes": {
                "sim_no_erasing": bins(np.concatenate([np.array(b, float) for b in B_all[::K_views]])),
                "arm_B_views_with_holes": bins(np.concatenate(B_holes)),
                "arm_B_all_sampled_views": bins(np.concatenate(B_all)),
                "arm_A_views_with_holes": bins(np.concatenate(A_holes)),
                "arm_A_all_sampled_views": bins(np.concatenate(A_all))},
            "views_with_holes_realised_minus_target": {
                "median": float(np.median(gap)), "share_within_0.01": float(np.mean(np.abs(gap) < 0.01)),
                "share_short_by_over_0.05": float(np.mean(gap < -0.05))},
            "max_realised_minus_max_existing_and_cap": over_cap,
            "spec_target_all_sampled": [49, 46, 6], "hot3d_dev": [71, 27, 2]}


def tile(img, size, text):
    t = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    d = ImageDraw.Draw(t)
    d.rectangle([0, 0, size - 1, size - 1], outline=(180, 180, 180))
    d.text((4, 3), text, fill=(0, 0, 0))
    return t


def sheet(clips, masks, aug, path, picks=(0, 7, 14, 22, 33), frames=(0, 10, 20, 30, 40, 49), size=168, seed=0):
    """Per clip three rows over the same frames: augmented without holes; the same view with holes (what the model
    sees); the holes in red on the first row. Same view seed, so roll, jitter, blur and noise match across rows."""
    off = json.loads(json.dumps(aug))
    off["occlusion"]["on"] = False
    rows = []
    for j, ci in enumerate(picks):
        c, m = clips[ci], masks[ci]
        idx = np.array(frames)
        imgs = np.stack([c.crop(k) for k in idx])
        key, r = (seed, ci, 1), [seed, ci, 1]
        st0, st = {}, {}
        a, _ = D.augment_clip(np.random.default_rng(r), imgs, m[idx], c.K[idx], off, None, st0)
        occ = D.occ_inputs(c, idx, key, 1.0)  # p = 1: every sheet view has holes
        b, _ = D.augment_clip(np.random.default_rng(r), imgs, m[idx], c.K[idx], aug, occ, st)
        hid0 = [0.0 if h is None else h for h in (c.hidden[k] for k in idx)]
        shp = f"{st['n_capsules']} capsule(s)" + (" + blob" if st["blob"] else "")
        r1 = [tile(a[i], size, f"{c.id} f{k} no holes {100 * hid0[i]:.0f}%") for i, k in enumerate(idx)]
        r2 = [tile(b[i], size, f"with holes {100 * st['hidden_realised'][i]:.0f}% (t {100 * st['target'][i]:.0f}%)")
              for i in range(len(idx))]
        r3 = []
        for i in range(len(idx)):
            ov = a[i].copy()
            hole = st0["masks"][i] & ~st["masks"][i]
            ov[hole] = 0.6 * ov[hole] + 0.4 * np.array([1.0, 0, 0])
            r3.append(tile(ov, size, f"holes in red; {shp}" if i == 0 else "holes in red"))
        rows += [r1, r2, r3]
    W, H = size * len(frames), size * len(rows) + 6 * len(picks)
    out = Image.new("RGB", (W, H), (255, 255, 255))
    y = 0
    for n, row in enumerate(rows):
        for i, t in enumerate(row):
            out.paste(t, (i * size, y))
        y += size + (6 if n % 3 == 2 else 0)
    out.save(path, quality=90)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(D.ROOT, "sim", "out", "pilot_v1"))
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "arm_b_full.json"))
    ap.add_argument("--draws", type=int, default=60)
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    dirs = D.list_clips(a.root, "train") + D.list_clips(a.root, "val")
    clips = [D.Clip(d) for d in dirs]
    masks = [np.stack([c.mask(k) for k in range(c.n)]) for c in clips]
    res = measure(clips, masks, cfg["aug"], cfg["cache_views"], a.draws)
    res["occlusion"] = cfg["aug"]["occlusion"]
    od = os.path.join(a.root, "_checks")
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, "occlusion_mix.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "occlusion"}, indent=1))
    sheet(clips, masks, cfg["aug"], os.path.join(od, "occlusion_sheet.jpg"))
    print("sheet:", os.path.join(od, "occlusion_sheet.jpg"))
    return res


if __name__ == "__main__":
    main()
