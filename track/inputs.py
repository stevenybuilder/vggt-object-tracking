"""Build the images VGGT sees, and the geometry that maps its answer back to the original camera.

numpy + scipy + pillow only (no torch).

Pixel convention (same as sim/README.md): continuous coordinates, pixel (i, j) spans [i, i+1) x [j, j+1),
so the centre of the top-left pixel is (0.5, 0.5) and the image centre is (W/2, H/2).

Input modes
  raw          the frame as captured
  object       object pixels only; hand and background filled with a flat colour
  object_hand  object and hand kept; background filled
  object_crop  as `object`, then re-aimed: a virtual camera rotated about the camera centre so its optical
               axis passes through the object's centre. The image is warped by the homography
               H = K_v V K^-1 (V = virtual-from-original rotation, K_v = virtual intrinsics with the
               principal point at the crop centre).
"""
import os

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

MODES = ("raw", "object", "object_hand", "object_crop")
VGGT_TARGET = 518  # load_fn.py: target_size = 518


# ----------------------------------------------------------------------------- segmentation interface
class Segmenter:
    """Interface: return boolean masks {'object': HxW, 'hand': HxW} for one frame.
    A learned segmenter replaces SimMaskSegmenter by implementing __call__ with the same signature."""
    name = "base"

    def __call__(self, frame_index, rgb):
        raise NotImplementedError


class SimMaskSegmenter(Segmenter):
    """Reads the simulator's label masks (mask/NNN.png: 0 background, 1 hand, 2 object)."""
    name = "sim_masks"

    def __init__(self, scan_dir, frames):
        self.scan_dir, self.frames = scan_dir, frames

    def __call__(self, frame_index, rgb=None):
        lab = np.asarray(Image.open(os.path.join(self.scan_dir, self.frames[frame_index]["mask"])))
        return {"object": lab == 2, "hand": lab == 1}


# ----------------------------------------------------------------------------- fill
def fill_colour(spec, rgb, obj_mask):
    """spec: white | black | gray | mean (mean colour of the visible object) | 'R,G,B' (0-255)."""
    named = {"white": (255, 255, 255), "black": (0, 0, 0), "gray": (128, 128, 128)}
    if spec in named:
        return np.array(named[spec], np.uint8)
    if spec == "mean":
        return (rgb[obj_mask].mean(0).round().astype(np.uint8) if obj_mask.any()
                else np.array([128, 128, 128], np.uint8))
    vals = [int(v) for v in spec.split(",")]
    if len(vals) != 3:
        raise ValueError(f"bad fill colour {spec!r}")
    return np.array(vals, np.uint8)


def keep_only(rgb, keep, colour):
    out = rgb.copy()
    out[~keep] = colour
    return out


# ----------------------------------------------------------------------------- re-aimed virtual camera
def centroid_px(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean() + 0.5, ys.mean() + 0.5])


def reaim_rotation(K, uv):
    """V (virtual-from-original camera rotation) whose optical axis passes through pixel uv; the virtual
    y axis stays as close as possible to the original y axis (no roll)."""
    d = np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
    z = d / np.linalg.norm(d)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def virtual_K(f, size):
    return np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])


def reaim_focal(K, V, mask, size, fill_frac, max_pts=20000):
    """Focal length of the virtual camera so the visible object's angular extent spans fill_frac of the crop."""
    ys, xs = np.nonzero(mask)
    if len(xs) > max_pts:
        sel = np.linspace(0, len(xs) - 1, max_pts).astype(int)
        xs, ys = xs[sel], ys[sel]
    # use pixel corners so the extent covers whole pixels
    pts = np.concatenate([np.stack([xs + dx, ys + dy], 1) for dx in (0, 1) for dy in (0, 1)])
    rays = np.linalg.solve(K, np.c_[pts, np.ones(len(pts))].T)
    q = V @ rays
    tmax = np.max(np.abs(q[:2] / q[2]))
    return (size / 2) * fill_frac / tmax


def warp(img, H_src_from_dst, out_hw, order=1, cval=0.0):
    """Sample img (HxW or HxWxC) at H_src_from_dst @ (dst pixel centre). Continuous pixel coordinates."""
    Ho, Wo = out_hw
    xx, yy = np.meshgrid(np.arange(Wo) + 0.5, np.arange(Ho) + 0.5)
    src = H_src_from_dst @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    zs = src[2]
    x, y = src[0] / zs, src[1] / zs
    x[zs <= 0], y[zs <= 0] = -1e6, -1e6
    coords = np.stack([y - 0.5, x - 0.5])
    img = np.asarray(img)
    if img.ndim == 2:
        return map_coordinates(img.astype(float), coords, order=order, mode="constant", cval=cval).reshape(Ho, Wo)
    cv = np.broadcast_to(np.asarray(cval, float), (img.shape[2],))
    return np.stack([map_coordinates(img[..., c].astype(float), coords, order=order, mode="constant",
                                     cval=cv[c]).reshape(Ho, Wo) for c in range(img.shape[2])], -1)


# ----------------------------------------------------------------------------- VGGT preprocessing (replica)
def vggt_preprocess_geometry(width, height, mode="crop"):
    """Replicates vggt/utils/load_fn.py::load_and_preprocess_images sizes for one image.
    Returns (new_w, new_h, out_h, out_w, A) where A maps continuous pixel coords of the input image to the
    model-input image (scale, then centre crop or pad)."""
    t = VGGT_TARGET
    if mode == "pad":
        if width >= height:
            new_w, new_h = t, round(height * (t / width) / 14) * 14
        else:
            new_h, new_w = t, round(width * (t / height) / 14) * 14
    elif mode == "crop":
        new_w, new_h = t, round(height * (t / width) / 14) * 14
    else:
        raise ValueError(mode)
    A = np.diag([new_w / width, new_h / height, 1.0])
    out_h, out_w = new_h, new_w
    if mode == "crop" and new_h > t:
        start_y = (new_h - t) // 2
        A[1, 2] -= start_y
        out_h = t
    if mode == "pad":
        hp, wp = t - new_h, t - new_w
        if hp > 0 or wp > 0:
            A[0, 2] += wp // 2
            A[1, 2] += hp // 2
            out_h, out_w = t, t
    return new_w, new_h, out_h, out_w, A


def vggt_preprocess_np(img_u8, mode="crop"):
    """Array replica of load_and_preprocess_images for one RGB uint8 image: (3, H', W') float32 in [0, 1]."""
    h, w = img_u8.shape[:2]
    new_w, new_h, out_h, out_w, A = vggt_preprocess_geometry(w, h, mode)
    im = Image.fromarray(img_u8).convert("RGB").resize((new_w, new_h), Image.Resampling.BICUBIC)
    a = np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0
    if mode == "crop" and new_h > VGGT_TARGET:
        s = (new_h - VGGT_TARGET) // 2
        a = a[:, s:s + VGGT_TARGET]
    if mode == "pad" and (out_h, out_w) != (new_h, new_w):
        hp, wp = VGGT_TARGET - new_h, VGGT_TARGET - new_w
        a = np.pad(a, ((0, 0), (hp // 2, hp - hp // 2), (wp // 2, wp - wp // 2)), constant_values=1.0)
    return a, A


def resample_labels(lab, A, out_hw):
    """Nearest-neighbour label map in model-input coordinates (A: input -> model-input)."""
    return warp(lab, np.linalg.inv(A), out_hw, order=0, cval=0).astype(lab.dtype)


# ----------------------------------------------------------------------------- one frame
def prepare_frame(rgb, seg, K, mode, fill="white", V=None, Kv=None, crop_size=VGGT_TARGET):
    """Returns (image uint8, labels uint8 [0 bg, 1 hand, 2 object] in the same pixels, K of the image,
    V virtual-from-original rotation (I unless object_crop), H image-from-original homography)."""
    obj, hand = seg["object"], seg["hand"]
    lab = np.zeros(obj.shape, np.uint8)
    lab[hand] = 1
    lab[obj] = 2
    col = fill_colour(fill, rgb, obj)
    if mode == "raw":
        return rgb.copy(), lab, K.copy(), np.eye(3), np.eye(3), col
    if mode == "object":
        return keep_only(rgb, obj, col), lab, K.copy(), np.eye(3), np.eye(3), col
    if mode == "object_hand":
        return keep_only(rgb, obj | hand, col), lab, K.copy(), np.eye(3), np.eye(3), col
    if mode == "object_crop":
        src = keep_only(rgb, obj, col)
        H = Kv @ V @ np.linalg.inv(K)  # original pixels -> virtual pixels
        Hi = np.linalg.inv(H)
        im = warp(src, Hi, (crop_size, crop_size), order=1, cval=col.astype(float))
        lw = warp(lab, Hi, (crop_size, crop_size), order=0, cval=0).astype(np.uint8)
        im = np.clip(np.round(im), 0, 255).astype(np.uint8)
        im[lw != 2] = col  # re-fill: bilinear edges and out-of-frame pixels
        return im, lw, Kv.copy(), V.copy(), H, col
    raise ValueError(mode)


def plan_reaim(K, masks, crop_size=VGGT_TARGET, fill_frac=0.8, zoom="scan"):
    """Per-frame V and K_v for object_crop. masks: list of visible-object masks. zoom='scan' uses one focal
    length for the whole scan (the smallest over frames, so the largest view fits)."""
    Vs, fs, notes = [], [], []
    last = np.array([K[0, 2], K[1, 2]])
    for m in masks:
        if m.any():
            c = centroid_px(m)
            last = c
            notes.append("")
        else:
            c = last
            notes.append("empty object mask: reused previous centre")
        V = reaim_rotation(K, c)
        Vs.append(V)
        fs.append(reaim_focal(K, V, m, crop_size, fill_frac) if m.any() else np.inf)
    fs = np.array(fs)
    if np.isinf(fs).all():
        fs[:] = K[0, 0]
    if zoom == "scan":
        fs[:] = fs[np.isfinite(fs)].min()
    else:
        fs[np.isinf(fs)] = fs[np.isfinite(fs)].min()
    return Vs, [virtual_K(f, crop_size) for f in fs], notes
