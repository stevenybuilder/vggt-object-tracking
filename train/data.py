"""Pilot clip reader, frame selection and training-time augmentation (numpy only; train.py makes tensors).

Clip layout: sim/PILOT_FORMAT.md (checked 2026-12-12; written before it existed, then matched to it):
  <root>/manifest.jsonl                     one JSON line per clip; keys "clip_id", "split" ("train"/"val")
  <root>/<split>/<clip_id>/crops_336/NNN.png  50 re-aimed crops, 336 x 336, white outside the object
  <root>/<split>/<clip_id>/masks_336/NNN.png  object mask (nonzero = object)
  <root>/<split>/<clip_id>/full_518/NNN.png   8 whole frames (NNN = frame index), used only for replay
  <root>/<split>/<clip_id>/clip.json          {"frames": [{"T_cam_obj": 4x4, "V_virtual_from_orig": 3x3,
                                              "K": 3x3 crop intrinsics, "hidden_share": f, "turn_deg": f}, ...]}
Per-frame key aliases accepted: V_virtual_from_orig | V, K | K_crop | K_336.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "track"))
from inputs import warp  # noqa: E402  (same sampling code as the crop maker)

from labels import camera_labels, roll_homography  # noqa: E402

N_FRAMES = 50

# White in-mask erasing (research/loop/lit/tick_013_occlusion_augmentation.md, EXPERIMENT DECISIONS, Pilot).
# Configs carry the same block under aug["occlusion"]; keys missing there fall back to these values.
OCC_DEFAULTS = {
    "on": False,
    "sampled_share": 0.5,          # share of the views training samples that carry added holes
    "h_range": [0.05, 0.55],       # per view: target total hidden share h ~ U(h_range)
    "drift": 0.05,                 # per frame: target = h + drift * sin(2 pi k / P + phase), P ~ U(25, 100) frames
    "cap": 0.7,                    # never hide more than this share of the hand-free object
    "n_capsules": [1, 3],          # finger capsules per occluded view, each anchored to its own object point
    "width_frac": [0.12, 0.25],    # capsule width / side of the visible object's bounding box
    "p_blob": 0.3,                 # per occluded view: one ellipse/blob (palm or other object) ...
    "p_blob_only": 0.5,            # ... which replaces the capsules with this probability (else adds to them)
    "blob_width_frac": [0.5, 0.9],
    "blob_aspect": [0.6, 1.5],     # blob end: half-length / half-width of its elliptic cap
    "max_reach": 1.0,              # a shape's tip goes at most this many object sides past its anchor
}
OCC_TAG = 13  # erasing draws come from rng(key + [OCC_TAG]); the main augmentation stream is never touched
OCC_EDGE_PX = 2  # also whiten pixels this close to a hole outside the visible mask (the hidden part's anti-aliased edge)


def _box(m, pad):
    """Row and column slices of m's bounding box grown by pad pixels, clipped to the image."""
    r, c = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    return (slice(max(r[0] - pad, 0), r[-1] + pad + 1), slice(max(c[0] - pad, 0), c[-1] + pad + 1))


def hole_white(hole, visible, r=OCC_EDGE_PX):
    """Pixels to paint white for one frame's hole: the hole and every pixel within r px of it that lies outside the
    mask that stays visible. The rendered crop's anti-aliased silhouette edge sits just outside the binary mask, so
    without this the outline of the hidden part would show through the hole; a real crop never shows it."""
    from scipy.ndimage import binary_dilation
    out = np.zeros_like(hole)
    if hole.any():
        b = _box(hole, r + 1)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        out[b] = binary_dilation(hole[b], xx ** 2 + yy ** 2 <= r * r + r) & ~visible[b]
    return out


def _get(fr, *keys):
    for k in keys:
        if k in fr:
            return np.asarray(fr[k], np.float64)
    raise KeyError(f"none of {keys} in clip.json frame")


class Clip:
    def __init__(self, d):
        self.dir, self.id = d, os.path.basename(d.rstrip("/"))
        doc = json.load(open(os.path.join(d, "clip.json")))
        fr = doc["frames"]
        self.T = np.stack([_get(f, "T_cam_obj") for f in fr])
        self.V = np.stack([_get(f, "V_virtual_from_orig", "V") for f in fr])
        self.K = np.stack([_get(f, "K", "K_crop", "K_336") for f in fr])
        self.n = len(fr)
        self.hidden = [f.get("hidden_share") for f in fr]
        self.t_s = [k / float(doc.get("fps", 30)) for k in range(len(fr))]
        self.pts = np.asarray(doc["sample_points_obj"], np.float64) if "sample_points_obj" in doc else None
        self.full = sorted(glob.glob(os.path.join(d, "full_518", "*.png")))

    def crop(self, k):
        return np.asarray(Image.open(os.path.join(self.dir, "crops_336", f"{k:03d}.png")).convert("RGB"))

    def mask(self, k):
        p = os.path.join(self.dir, "masks_336", f"{k:03d}.png")
        return (np.asarray(Image.open(p).convert("L")) > 0) if os.path.exists(p) else None

    def full_frames(self):
        return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in self.full])


def list_clips(root, split):
    man = os.path.join(root, "manifest.jsonl")
    if os.path.exists(man):
        ids = [json.loads(l) for l in open(man) if l.strip()]
        ids = [r["clip_id"] for r in ids if r.get("split", split) == split]
        dirs = [os.path.join(root, split, i) for i in ids]
    else:
        dirs = sorted(glob.glob(os.path.join(root, split, "*", "clip.json")))
        dirs = [os.path.dirname(p) for p in dirs]
    return [d for d in dirs if os.path.exists(os.path.join(d, "clip.json"))]


def select_frames(rng, n_total=N_FRAMES, n_pick=12):
    """Frame 0 always; the other n_pick-1 strided over 1..n_total-1 with one random offset."""
    stride = (n_total - 1) / (n_pick - 1)
    o = rng.uniform(0, stride)
    return np.array([0] + [1 + int(np.floor(o + j * stride)) for j in range(n_pick - 1)])


def _blur(img, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, sigma=(sigma, sigma, 0)) if sigma > 0 else img


def occlusion_p(aug, clean_share=0.0):
    """Per-view hole probability giving `sampled_share` of SAMPLED views holes when a share `clean_share` of sampled
    views is never augmented (arm B cache view 0: 1/K, so p = 0.5 K / (K - 1); arm A: none, so p = 0.5)."""
    o = {**OCC_DEFAULTS, **aug.get("occlusion", {})}
    return min(1.0, o["sampled_share"] / (1.0 - clean_share))


def occ_inputs(clip, idx, key, p):
    """What the erasing needs for frames idx of a clip. key = (seed, clip, view) integers: its own random stream."""
    idx = np.asarray(idx)
    return {"rng": np.random.default_rng([int(k) for k in key] + [OCC_TAG]), "p": p, "T": clip.T[idx],
            "V": clip.V[idx], "hidden": [clip.hidden[k] for k in idx], "pts": clip.pts, "frames": idx}


def _project(K, V, T, X):
    """Object-frame points X (N,3) -> crop pixels (N,2), continuous convention: K_336 V (R X + t)."""
    q = (K @ V) @ (T[:3, :3] @ X.T + T[:3, 3:])
    return (q[:2] / q[2]).T


def occlusion_holes(occ, masks, Ks, o):
    """White in-mask erasing for one view: per-frame hole masks (S,H,W) bool, or None if the view gets no holes.

    Shapes: 1-3 finger capsules (width_frac x the visible object's bounding-box side), each anchored to an object
    sample point projected per frame with T_cam_obj, V and K_336, and, with p_blob, one wider elliptic blob. Each shape
    is a stroke from its tip outward toward the hand side (a per-view image direction, bent by the anchor's offset from
    the object centre), so it enters from the visible-mask boundary. The tip slides along the anchored axis: tip(s) =
    anchor + (1 - s) * 1.5 side * dir, s = 1 puts the fingertip on the anchor. Per frame, the hand-free object area is
    A_free = visible / (1 - hidden_share) (crop pixels) and the target total share t_k = h + drift; exactly
    floor(max(0, t_k - hidden_share) * A_free) visible pixels are erased, those covered first as s grows (the tips
    advance together), never beyond max_reach, never above `cap` in total.
    Thin strips cannot carry a large target, so a view whose drawn shapes fall short (by > 1 point of hidden share on
    > 5% of its frames) steps up within the spec's ranges, once for the whole view: more capsules (up to the range's
    top), then every capsule at the widest width (a blob-only view: the widest blob). The blob draw is never changed."""
    o = {**OCC_DEFAULTS, **o}
    rng, S = occ["rng"], len(masks)
    hid = np.array([0.0 if h is None else float(h) for h in occ["hidden"]])
    info = {"occluded": False, "hidden_realised": hid.tolist()}
    # every draw is made, used or not, so each parameter has a fixed place in the view's stream
    occluded = rng.uniform() < occ["p"]
    h = rng.uniform(*o["h_range"])
    period, phase, psi = rng.uniform(25, 100), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    blob, blob_only = rng.uniform() < o["p_blob"], rng.uniform() < o["p_blob_only"]
    n_cap = int(rng.integers(o["n_capsules"][0], o["n_capsules"][1] + 1))
    pts = occ["pts"]
    if not occluded or pts is None or len(pts) < 4:
        return None, info
    n_top = o["n_capsules"][1]
    anchors = rng.choice(len(pts), n_top + 1, replace=False)  # capsule points, then the blob's
    wf = rng.uniform(*o["width_frac"], n_top)
    bwf, bar = rng.uniform(*o["blob_width_frac"]), rng.uniform(*o["blob_aspect"])
    # shape = (anchor slot, half-width / side, cap a / b); slot n_top is the blob's point
    caps = [(j, wf[j] / 2, 1.0) for j in range(n_top)]
    wide = [(j, o["width_frac"][1] / 2, 1.0) for j in range(n_top)]
    bl = [(n_top, bwf / 2, bar)] if blob else []
    if blob and blob_only:
        ladder = [bl, [(n_top, o["blob_width_frac"][1] / 2, bar)]]
    else:
        ladder = [caps[:n] + bl for n in range(n_cap, n_top + 1)] + [wide + bl]
    sides = []
    for m in masks:
        r, c = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        if len(r):
            sides.append(np.sqrt((r[-1] - r[0] + 1.0) * (c[-1] - c[0] + 1.0)))
    if not sides:
        return None, info
    side = float(np.median(sides))
    ell = 1.5 * side
    s_max = 1 + o["max_reach"] * side / ell
    hand = np.array([np.cos(psi), np.sin(psi)])
    X = np.vstack([pts[anchors], pts.mean(0, keepdims=True)])
    lo, hi = o.get("h_clamp", (0.0, o["cap"]))
    tgt, E, a_free = np.full(S, np.nan), np.zeros(S, int), np.ones(S)
    anc, dirs = np.full((S, n_top + 1, 2), np.nan), np.full((S, n_top + 1, 2), np.nan)
    for i in range(S):  # per frame: anchor pixels, stroke directions, pixels to erase
        P = _project(Ks[i], occ["V"][i], occ["T"][i], X)
        for j in range(n_top + 1):
            dv = hand + 0.5 * (P[j] - P[-1]) / (0.5 * side)
            n = np.linalg.norm(dv)
            anc[i, j], dirs[i, j] = P[j], (dv / n if n > 0.2 else hand)
        t = h + o["drift"] * np.sin(2 * np.pi * float(occ["frames"][i]) / period + phase)
        tgt[i] = t = min(float(np.clip(t, lo, hi)), o["cap"])
        n_vis = int(masks[i].sum())
        if n_vis and hid[i] < 1:
            a_free[i] = n_vis / (1.0 - hid[i])
            E[i] = min(int(np.floor(max(0.0, t - hid[i]) * a_free[i])), n_vis)
    work = [i for i in range(S) if E[i] > 0]
    pix = {i: np.nonzero(masks[i]) for i in work}

    def s_first(i, shapes):  # per visible pixel of frame i: the tip advance s at which a shape first covers it
        ys, xs = pix[i]
        x, y = xs + 0.5, ys + 0.5
        s_pix = np.full(len(xs), np.inf)
        for j, hw, ar in shapes:
            b = hw * side
            dx, dy = x - anc[i, j, 0], y - anc[i, j, 1]
            d0, d1 = dirs[i, j]
            u0, v = dx * d0 + dy * d1, -dx * d1 + dy * d0
            sj = (ell - u0 - ar * b * np.sqrt(np.clip(1 - (v / b) ** 2, 0, 1))) / ell
            sj[np.abs(v) > b] = np.inf
            np.minimum(s_pix, sj, out=s_pix)
        return s_pix

    from scipy.ndimage import binary_closing
    step = 0
    for step, shapes in enumerate(ladder):  # first shape set that carries the target on >= 95% of frames
        short = sum(int((s_first(i, shapes) <= s_max).sum()) < E[i] - 0.01 * a_free[i] for i in work)
        if short <= 0.05 * len(work):
            break
    shapes = ladder[step]
    holes, real = np.zeros(masks.shape, bool), hid.copy()
    for i in work:
        s_pix = s_first(i, shapes)
        cand = np.nonzero(s_pix <= s_max)[0]
        if len(cand) > E[i]:
            cand = cand[np.argpartition(s_pix[cand], E[i] - 1)[:E[i]]]
        holes[i, pix[i][0][cand], pix[i][1][cand]] = True
        if len(cand):  # close 1-2 px strips of object left between neighbouring shapes (they join the hole)
            b = _box(holes[i], 2)
            closed = (holes[i][b] | binary_closing(holes[i][b], np.ones((3, 3), bool))) & masks[i][b]
            if hid[i] + (holes[i].sum() - holes[i][b].sum() + closed.sum()) / a_free[i] <= o["cap"]:
                holes[i][b] = closed
        real[i] = hid[i] + holes[i].sum() / a_free[i]
    used = [j for j, _, _ in shapes]
    info.update(occluded=True, hidden_realised=real.tolist(), target=tgt.tolist(), side=side, anchor_px=anc[:, used],
                dir=dirs[:, used], half_width_px=[hw * side for _, hw, _ in shapes], blob=bool(blob),
                n_capsules=sum(j < n_top for j in used), n_capsules_drawn=0 if (blob and blob_only) else n_cap,
                stepped_up=step)
    return holes, info


def augment_clip(rng, imgs, masks, Ks, aug, occ=None, stats=None):
    """imgs uint8 (S,H,W,3), masks bool (S,H,W) or None. Returns float32 [0,1] images, roll angles (rad).
    Order: white in-mask erasing (per view, aug["occlusion"], needs masks and occ = occ_inputs(...)) -> in-plane
    rotation (per frame, white fill) -> colour jitter (per clip, object pixels) -> blur (per frame) -> noise (per
    frame, object pixels). Erased pixels become white and leave the mask before the rotation, so holes turn with the
    image. The erasing draws only from occ["rng"]; the noise draw count is taken from the hole-free mask, so with the
    erasing on, every other augmentation gets the same random values as with it off. stats (dict, optional) receives
    the erasing info and the final per-frame masks."""
    S = len(imgs)
    holes = None
    if occ is not None and masks is not None and aug.get("occlusion", {}).get("on", False):
        holes, oi = occlusion_holes(occ, masks, Ks, aug["occlusion"])
        if stats is not None:
            stats.update(oi)
    if stats is not None:
        stats["masks"] = []
    roll = np.zeros(S)
    if aug.get("roll", {}).get("on", False):
        roll = np.deg2rad(rng.uniform(-aug["roll"]["max_deg"], aug["roll"]["max_deg"], S))
    cj = aug.get("color_jitter", {})
    if cj.get("on", False):
        b = 1 + rng.uniform(-cj["brightness"], cj["brightness"])
        c = 1 + rng.uniform(-cj["contrast"], cj["contrast"])
        sat = 1 + rng.uniform(-cj["saturation"], cj["saturation"])
    out = np.empty((S,) + imgs.shape[1:], np.float32)
    for i in range(S):
        im = imgs[i].astype(np.float64) / 255.0
        m = masks[i] if masks is not None else np.ones(im.shape[:2], bool)
        hole = holes is not None and holes[i].any()
        if hole:
            m_ref, m = m, m & ~holes[i]
            im[hole_white(holes[i], m)] = 1.0  # the hole and the hidden part's edge pixels; visible pixels never
        if roll[i] != 0:
            Hinv = roll_homography(Ks[i], -roll[i])  # new pixel -> original pixel
            im = warp(im, Hinv, im.shape[:2], order=1, cval=1.0)
            m = warp(m.astype(float), Hinv, im.shape[:2], order=0, cval=0.0) > 0.5
            if hole:
                m_ref = warp(m_ref.astype(float), Hinv, im.shape[:2], order=0, cval=0.0) > 0.5
        if cj.get("on", False):
            x = im[m]
            g = x.mean(-1, keepdims=True)
            x = (x - x.mean()) * c + x.mean()
            x = (x - g) * sat + g
            im[m] = x * b
        bl = aug.get("blur", {})
        if bl.get("on", False) and rng.uniform() < bl["p"]:
            im = _blur(im, rng.uniform(0, bl["max_sigma"]))
        nz = aug.get("noise", {})
        if nz.get("on", False) and rng.uniform() < nz["p"]:
            if hole:  # same draw count as without holes; hole pixels get none of it
                z = rng.normal(0, rng.uniform(0, nz["max_std"]), im[m_ref].shape)
                im[m_ref] += z * m[m_ref][:, None]
            else:
                im[m] += rng.normal(0, rng.uniform(0, nz["max_std"]), im[m].shape)
        out[i] = np.clip(im, 0, 1)
        if stats is not None:
            stats["masks"].append(m)
    return out, roll


def training_sample(clip, rng, n_pick, aug, idx=None, occ_key=None, occ_p=None):
    """One clip's training sample: images (S,H,W,3) float32, extrinsic labels (S,3,4), crop K (S,3,3), info.
    occ_key = (seed, clip, view) integers seeds the white in-mask erasing when aug["occlusion"] is on (p = occ_p)."""
    idx = select_frames(rng, clip.n, n_pick) if idx is None else np.asarray(idx)
    imgs = np.stack([clip.crop(k) for k in idx])
    ms = [clip.mask(k) for k in idx]
    masks = None if any(m is None for m in ms) else np.stack(ms)
    on = occ_key is not None and aug.get("occlusion", {}).get("on", False)
    occ, st = (occ_inputs(clip, idx, occ_key, occ_p), {}) if on else (None, None)
    ims, roll = augment_clip(rng, imgs, masks, clip.K[idx], aug, occ, st)
    ext, Vp, s = camera_labels(clip.T[idx], clip.V[idx], roll if np.any(roll) else None, clip.pts)
    info = {"clip": clip.id, "frames": idx.tolist(), "roll": roll.tolist(), "Vp": Vp, "scale": s}
    if on:
        info.update(occluded=st.get("occluded", False), hidden=st.get("hidden_realised"))
    return ims, ext, clip.K[idx], info
