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


def augment_clip(rng, imgs, masks, Ks, aug):
    """imgs uint8 (S,H,W,3), masks bool (S,H,W) or None. Returns float32 [0,1] images, roll angles (rad).
    Order: in-plane rotation (per frame, white fill) -> colour jitter (per clip, object pixels) -> blur (per frame)
    -> noise (per frame, object pixels)."""
    S = len(imgs)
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
        if roll[i] != 0:
            Hinv = roll_homography(Ks[i], -roll[i])  # new pixel -> original pixel
            im = warp(im, Hinv, im.shape[:2], order=1, cval=1.0)
            m = warp(m.astype(float), Hinv, im.shape[:2], order=0, cval=0.0) > 0.5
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
            im[m] += rng.normal(0, rng.uniform(0, nz["max_std"]), im[m].shape)
        out[i] = np.clip(im, 0, 1)
    return out, roll


def training_sample(clip, rng, n_pick, aug, idx=None):
    """One clip's training sample: images (S,H,W,3) float32, extrinsic labels (S,3,4), crop K (S,3,3), info."""
    idx = select_frames(rng, clip.n, n_pick) if idx is None else np.asarray(idx)
    imgs = np.stack([clip.crop(k) for k in idx])
    ms = [clip.mask(k) for k in idx]
    masks = None if any(m is None for m in ms) else np.stack(ms)
    ims, roll = augment_clip(rng, imgs, masks, clip.K[idx], aug)
    ext, Vp, s = camera_labels(clip.T[idx], clip.V[idx], roll if np.any(roll) else None, clip.pts)
    return ims, ext, clip.K[idx], {"clip": clip.id, "frames": idx.tolist(), "roll": roll.tolist(), "Vp": Vp, "scale": s}
