"""Run VGGT on scans and write pred.json + raw outputs (Linux GPU box). --dry_run runs everything except
the model call on any machine without torch.

  python track/run_vggt.py --scan sim/out/demo_scan --modes raw object object_hand object_crop \
      --weights weights/VGGT-1B-Commercial
  .venv-sim/bin/python track/run_vggt.py --scan sim/out/demo_scan --dry_run      # Mac, no torch

Per scan and input mode, writes <out_root>/<scan_id>/<tag>/:
  pred.json          object rotation since frame 0, camera frame (see track/README.md)
  raw_outputs.npz    VGGT outputs as returned (extrinsic, intrinsic, pose_enc, depth_conf, tracks if asked)
                     plus the geometry needed to undo the input preparation
  inputs/NNN.png     the exact images handed to VGGT's own loader

Conversion from VGGT output to the scored quantity (all rotations, camera frames OpenCV):
  R_k   = extrinsic[k, :3, :3]          camera-from-world of model-input camera k, world ~ camera 0
  E_k   = R_k R_0^T                     re-anchored at frame 0 (frame 0 is identity only by training)
  R_rel = V_k^T E_k V_0                 back to the original camera (V_k = virtual-from-original rotation,
                                        identity except for the re-aimed crop)
  t_rel = V_k^T (t_k - E_k t_0)         translation of the same transform, t_k = extrinsic[k, :3, 3]; VGGT's
                                        per-call units (no metric scale). The virtual camera shares the
                                        optical centre, so undoing the crop is the rotation V_k^T alone.
"""
import argparse
import os
import platform
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import inputs as I  # noqa: E402

VGGT_REPO = os.path.join(C.PROJECT_ROOT, "third_party", "vggt")
VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"  # the commit read for track/README.md
DRY_METHOD = "vggt_DRYRUN_fake_gt_plus_noise"


# ----------------------------------------------------------------------------- numpy ports of VGGT's conversion
def quat_to_mat_np(q):
    """Port of vggt/utils/rotation.py::quat_to_mat (XYZW, scalar last; unnormalised input allowed)."""
    q = np.asarray(q, np.float64)
    i, j, k, r = np.moveaxis(q, -1, 0)
    two_s = 2.0 / (q * q).sum(-1)
    o = np.stack([1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
                  two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
                  two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)], -1)
    return o.reshape(q.shape[:-1] + (3, 3))


def mat_to_quat_np(R):
    """XYZW quaternion with non-negative real part (same output convention as vggt mat_to_quat)."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(np.asarray(R).reshape(-1, 3, 3)).as_quat()
    q[q[:, 3] < 0] *= -1
    return q.reshape(np.shape(R)[:-2] + (4,))


def pose_encoding_to_extri_intri_np(pose_enc, image_size_hw):
    """Port of vggt/utils/pose_enc.py::pose_encoding_to_extri_intri (absT_quaR_FoV)."""
    pe = np.asarray(pose_enc, np.float64)
    T, quat, fov_h, fov_w = pe[..., :3], pe[..., 3:7], pe[..., 7], pe[..., 8]
    extr = np.concatenate([quat_to_mat_np(quat), T[..., None]], -1)
    H, W = image_size_hw
    intr = np.zeros(pe.shape[:-1] + (3, 3))
    intr[..., 0, 0] = (W / 2.0) / np.tan(fov_w / 2.0)
    intr[..., 1, 1] = (H / 2.0) / np.tan(fov_h / 2.0)
    intr[..., 0, 2], intr[..., 1, 2], intr[..., 2, 2] = W / 2, H / 2, 1.0
    return extr, intr


def extri_intri_to_pose_encoding_np(extr, intr, image_size_hw):
    """Port of vggt extri_intri_to_pose_encoding (used only by the dry-run fake)."""
    H, W = image_size_hw
    fov_h = 2 * np.arctan((H / 2) / intr[..., 1, 1])
    fov_w = 2 * np.arctan((W / 2) / intr[..., 0, 0])
    return np.concatenate([extr[..., :3, 3], mat_to_quat_np(extr[..., :3, :3]), fov_h[..., None],
                           fov_w[..., None]], -1).astype(np.float32)


# ----------------------------------------------------------------------------- conversion to the scored quantity
def extrinsics_to_R_rel_cam(extrinsic, Vs):
    R = np.asarray(extrinsic, np.float64)[:, :3, :3]
    R = np.array([C.nearest_rotation(r) for r in R])  # float32 output: re-orthonormalise
    E = R @ R[0].T
    V = np.asarray(Vs, np.float64)
    return np.einsum("nji,njk,kl->nil", V, E, V[0])  # V_k^T E_k V_0


def extrinsics_to_t_rel_cam(extrinsic, Vs):
    """t_rel_k = V_k^T (t_k - R_k R_0^T t_0), in the model's units. With the model world any similarity of
    virtual camera 0 (scale s, rotation, offset), t_k - R_k R_0^T t_0 = s V_k t_rel_k, so the world offset
    and rotation cancel and only s remains."""
    E = np.asarray(extrinsic, np.float64)
    R = np.array([C.nearest_rotation(r) for r in E[:, :3, :3]])
    t = E[:, :3, 3]
    d = t - (R @ R[0].T) @ t[0]
    return np.einsum("nji,nj->ni", np.asarray(Vs, np.float64), d)  # V_k^T d_k


def R_rel_cam_to_extrinsic_rot(R_rel, Vs):
    """Inverse of the above with frame 0 = identity (used by the dry-run fake and the round-trip test)."""
    V = np.asarray(Vs, np.float64)
    return np.einsum("nij,njk,lk->nil", V, R_rel, V[0])  # V_k R_rel V_0^T


# ----------------------------------------------------------------------------- models
class FakeVGGT:
    """Dry-run stand-in for the model call: ground truth plus noise, in VGGT's own output convention
    (pose_enc absT_quaR_FoV float32 -> extrinsic camera-from-world with world = model camera 0, rotated by a
    random gauge so frame 0 is NOT exactly identity; per-call scale; intrinsics from the field of view with
    the principal point at the image centre). Frames k >= 1 get a rotation error of exactly noise_deg about
    a random axis, so the scored error must come out at noise_deg. Translation: the fake keeps the object
    centre where it truly is in each original camera frame plus an offset of exactly pos_noise_mm in a random
    direction (frames k >= 1, own random stream), as a model consistent with the images would; so the
    position error is the injected offset and does not depend on the injected rotation error."""
    name = "fake"

    def __init__(self, noise_deg=1.0, gauge_deg=5.0, seed=0, pos_noise_mm=0.0):
        self.noise_deg, self.gauge_deg, self.seed, self.pos_noise_mm = noise_deg, gauge_deg, seed, pos_noise_mm

    def __call__(self, batch):
        gt, geo = batch["gt"], batch["geometry"]
        rng = np.random.default_rng(self.seed)
        S = len(gt["frames"])
        Hm, Wm = batch["model_hw"]
        R_rel = np.array([f["R_rel_cam"] for f in gt["frames"]])
        Vs = geo["V"]
        R = R_rel_cam_to_extrinsic_rot(R_rel, Vs)
        scale = rng.uniform(0.5, 3.0)
        G = C.exp(C.random_unit(rng) * np.radians(self.gauge_deg))
        R = R @ G
        for k in range(1, S):
            R[k] = C.exp(C.random_unit(rng) * np.radians(self.noise_deg)) @ R[k]
        R_hat = extrinsics_to_R_rel_cam(R, Vs)  # the noisy rotation, original camera frame
        p = np.array([np.array(f["T_cam_obj"])[:3, 3] for f in gt["frames"]])
        rng_t = np.random.default_rng([self.seed, 1])
        n = np.array([np.zeros(3)] + [C.random_unit(rng_t) for _ in range(S - 1)]) * self.pos_noise_mm / 1e3
        t_hat = p + n - R_hat @ p[0]  # object centre at p_k + n_k given the noisy rotation
        t = np.einsum("nij,nj->ni", np.asarray(Vs), t_hat) * scale
        extr = np.concatenate([R, t[..., None]], -1)
        pose_enc = extri_intri_to_pose_encoding_np(extr, np.asarray(geo["K_model"]), (Hm, Wm))
        extrinsic, intrinsic = pose_encoding_to_extri_intri_np(pose_enc, (Hm, Wm))
        lab = np.asarray(geo["labels_model"])
        depth_conf = (1.0 + 4.0 * (lab == 2) + rng.uniform(0, 0.1, lab.shape)).astype(np.float32)
        out = {"pose_enc": pose_enc, "extrinsic": extrinsic.astype(np.float32),
               "intrinsic": intrinsic.astype(np.float32), "depth_conf": depth_conf}
        if batch.get("query_points") is not None:
            out.update(self._tracks(batch, gt, geo, rng))
        out["timing"] = {"model_wall_s": None, "peak_gpu_mem_mib": None, "peak_gpu_reserved_mib": None}
        return out

    def _tracks(self, batch, gt, geo, rng):
        """Fake tracks: each query point follows the nearest ground-truth sample point (model-input pixels,
        VGGT index convention = continuous - 0.5)."""
        P = np.array(gt["object"]["sample_points_obj"])
        uvs = []
        for k, f in enumerate(gt["frames"]):
            T = np.array(f["T_cam_obj"])
            pc = P @ T[:3, :3].T + T[:3, 3]
            q = pc @ np.asarray(geo["V"][k]).T
            uv = q @ np.asarray(geo["K_model"][k]).T
            uvs.append(uv[:, :2] / uv[:, 2:3])
        uvs = np.array(uvs)
        qp = batch["query_points"] + 0.5
        nn = np.argmin(((uvs[0][None] - qp[:, None]) ** 2).sum(-1), 1)
        tr = uvs[:, nn] - 0.5 + rng.normal(0, 0.5, (len(uvs), len(nn), 2))
        S = len(uvs)
        return {"track": tr.astype(np.float32), "vis": np.ones((S, len(nn)), np.float32),
                "track_conf": np.ones((S, len(nn)), np.float32)}


class VGGTModel:
    """The real model call. Only this class needs torch and the VGGT repo."""
    name = "vggt"

    def __init__(self, weights, device="cuda", dtype="auto", repo=VGGT_REPO):
        sys.path.insert(0, repo)
        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        self.torch, self.load, self.decode = torch, load_and_preprocess_images, pose_encoding_to_extri_intri
        self.device = device
        if dtype == "auto":
            cc = torch.cuda.get_device_capability()[0] if device.startswith("cuda") else 0
            self.dtype = torch.bfloat16 if cc >= 8 else torch.float16  # as in the VGGT README
        else:
            self.dtype = getattr(torch, dtype)
        t0 = time.perf_counter()
        if os.path.isfile(weights):  # a .pt / .safetensors state dict
            model = VGGT()
            if weights.endswith(".safetensors"):
                from safetensors.torch import load_file
                sd = load_file(weights)
            else:
                sd = torch.load(weights, map_location="cpu")
                if isinstance(sd, dict) and "model" in sd and not hasattr(sd["model"], "shape"):
                    sd = sd["model"]  # checkpoint wrapped as {"model": state_dict, ...}
            model.load_state_dict(sd, strict=True)
        else:  # a Hugging Face repo id or a local snapshot folder (config.json + model.safetensors)
            model = VGGT.from_pretrained(weights)
        self.model = model.to(device).eval()
        self.load_s = time.perf_counter() - t0
        self.weights = weights
        self.info = {"torch": torch.__version__, "cuda": torch.version.cuda,
                     "device_name": torch.cuda.get_device_name(0) if device.startswith("cuda") else device,
                     "dtype": str(self.dtype), "weights": weights, "model_load_s": self.load_s}

    def __call__(self, batch):
        torch = self.torch
        images = self.load(batch["image_paths"], mode=batch["preprocess"])
        check = float(np.abs(images.numpy() - batch["model_arrays"]).max())  # our replica vs VGGT's loader
        images = images.to(self.device)
        qp = None
        if batch.get("query_points") is not None:
            qp = torch.from_numpy(batch["query_points"].astype(np.float32)).to(self.device)
        cuda = self.device.startswith("cuda")
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=cuda):
                pred = self.model(images, query_points=qp)
        if cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        peak_r = torch.cuda.max_memory_reserved() / 2**20 if cuda else None
        extrinsic, intrinsic = self.decode(pred["pose_enc"], images.shape[-2:])
        f = lambda x: x.detach().float().cpu().numpy()[0]
        out = {"pose_enc": f(pred["pose_enc"]), "extrinsic": f(extrinsic), "intrinsic": f(intrinsic),
               "depth_conf": f(pred["depth_conf"])}
        if batch.get("save_depth"):
            out["depth"] = f(pred["depth"])[..., 0]
        if qp is not None:
            out.update({"track": f(pred["track"]), "vis": f(pred["vis"]), "track_conf": f(pred["conf"])})
        e_np, i_np = pose_encoding_to_extri_intri_np(out["pose_enc"][None], images.shape[-2:])
        out["checks"] = {"preprocess_replica_max_abs_diff": check,
                         "decode_port_max_abs_diff_extrinsic": float(np.abs(e_np[0] - out["extrinsic"]).max()),
                         "decode_port_max_abs_diff_intrinsic": float(np.abs(i_np[0] - out["intrinsic"]).max())}
        out["timing"] = {"model_wall_s": wall, "peak_gpu_mem_mib": peak, "peak_gpu_reserved_mib": peak_r}
        return out


# ----------------------------------------------------------------------------- per scan
def prepare_scan(scan_dir, gt, mode, fill, preprocess, crop_size, crop_fill, crop_zoom, segmenter):
    frames = gt["frames"]
    K = np.array(gt["intrinsics"]["K"], float)
    rgbs = [np.asarray(Image.open(os.path.join(scan_dir, f["rgb"])).convert("RGB")) for f in frames]
    segs = [segmenter(k, rgbs[k]) for k in range(len(frames))]
    if mode == "object_crop":
        Vs, Kvs, notes = I.plan_reaim(K, [s["object"] for s in segs], crop_size, crop_fill, crop_zoom)
    else:
        Vs, Kvs, notes = [None] * len(frames), [None] * len(frames), [""] * len(frames)
    geo = {k: [] for k in ("image", "labels", "K_img", "V", "H_img_from_orig", "fill_rgb", "A", "K_model",
                           "labels_model", "model_arrays", "notes")}
    for k in range(len(frames)):
        im, lab, Kimg, V, H, col = I.prepare_frame(rgbs[k], segs[k], K, mode, fill, Vs[k], Kvs[k], crop_size)
        arr, A = I.vggt_preprocess_np(im, preprocess)
        lab_m = I.resample_labels(lab, A, arr.shape[1:])
        for key, val in (("image", im), ("labels", lab), ("K_img", Kimg), ("V", V), ("H_img_from_orig", H),
                         ("fill_rgb", col), ("A", A), ("K_model", A @ Kimg), ("labels_model", lab_m),
                         ("model_arrays", arr), ("notes", notes[k])):
            geo[key].append(val)
    shapes = {a.shape for a in geo["model_arrays"]}
    if len(shapes) != 1:
        raise RuntimeError(f"model inputs differ in shape: {shapes}")
    geo["model_hw"] = geo["model_arrays"][0].shape[1:]
    return geo


def query_points(lab0, n):
    """n points on the frame-0 object (model-input pixels, VGGT index convention: centre of top-left = 0)."""
    ys, xs = np.nonzero(lab0 == 2)
    if len(xs) == 0:
        return None
    sel = np.linspace(0, len(xs) - 1, min(n, len(xs))).astype(int)
    return np.stack([xs[sel], ys[sel]], 1).astype(np.float64)


def make_segmenter(spec, scan_dir, frames):
    """'sim' = the simulator's masks; 'package.module:ClassName' = any inputs.Segmenter subclass, built as
    ClassName(scan_dir, frames) (the hook for a learned segmenter)."""
    if spec == "sim":
        return I.SimMaskSegmenter(scan_dir, frames)
    import importlib
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)(scan_dir, frames)


def default_tag(mode, fill, preprocess):
    tag = f"vggt_{mode}"
    if mode != "raw":
        tag += f"_{fill.replace(',', '-')}"
    if preprocess != "crop":
        tag += f"_{preprocess}"
    return tag


def run_one(scan_dir, mode, a, model, first_call):
    t_start = time.perf_counter()
    gt = C.load_gt(scan_dir)
    sid = C.scan_id_for(scan_dir, a.scan_root)
    seg = make_segmenter(a.segmenter, scan_dir, gt["frames"])
    geo = prepare_scan(scan_dir, gt, mode, a.fill, a.preprocess, a.crop_size, a.crop_fill, a.crop_zoom, seg)
    tag = a.tag or default_tag(mode, a.fill, a.preprocess)
    out_dir = os.path.join(a.out_root, sid, tag)
    in_dir = os.path.join(out_dir, "inputs")
    os.makedirs(in_dir, exist_ok=True)
    paths = []
    for k, im in enumerate(geo["image"]):
        p = os.path.join(in_dir, f"{k:03d}.png")
        Image.fromarray(im).save(p)
        paths.append(p)
    qp = query_points(geo["labels_model"][0], a.tracks) if a.tracks else None
    batch = {"image_paths": paths, "preprocess": a.preprocess, "model_arrays": np.stack(geo["model_arrays"]),
             "model_hw": geo["model_hw"], "query_points": qp, "save_depth": a.save_depth,
             # only the dry-run fake gets ground truth; the real path never touches gt poses
             "gt": gt if a.dry_run else None, "geometry": geo if a.dry_run else None}
    t_prep = time.perf_counter() - t_start
    out = model(batch)
    R_rel = extrinsics_to_R_rel_cam(out["extrinsic"], geo["V"])
    t_rel = extrinsics_to_t_rel_cam(out["extrinsic"], geo["V"])

    dc = out["depth_conf"]
    conf, extras = [], []
    for k in range(len(R_rel)):
        objm = geo["labels_model"][k] == 2
        c_obj = float(np.median(dc[k][objm])) if objm.any() else None
        conf.append(c_obj)
        fx = out["intrinsic"][k][0, 0]
        Hm, Wm = geo["model_hw"]
        extras.append({"conf_median_object": c_obj, "conf_median_all": float(np.median(dc[k])),
                       "fov_w_deg_pred": float(np.degrees(2 * np.arctan(Wm / 2 / fx))),
                       "fov_w_deg_input": float(np.degrees(2 * np.arctan(Wm / 2 / geo["K_model"][k][0, 0]))),
                       "virtual_rotation_deg": float(C.angle_deg(geo["V"][k])),
                       "note": geo["notes"][k] or None})
    t_total = time.perf_counter() - t_start
    timing = dict(out["timing"])
    timing.update({"prep_s": t_prep, "total_s": t_total, "first_model_call_in_process": first_call})
    settings = {"model": "fake" if a.dry_run else a.weights, "input_mode": mode,
                "fill": None if mode == "raw" else a.fill, "preprocess": a.preprocess, "segmenter": seg.name,
                "tracks": a.tracks}
    if mode == "object_crop":
        settings.update({"crop_size": a.crop_size, "crop_fill": a.crop_fill, "crop_zoom": a.crop_zoom})
    if a.dry_run:
        settings.update({"dry_noise_deg": a.dry_noise_deg, "dry_gauge_deg": a.dry_gauge_deg, "dry_seed": a.dry_seed})
        if a.dry_pos_noise_mm:
            settings["dry_pos_noise_mm"] = a.dry_pos_noise_mm
    meta = {"vggt_commit": VGGT_COMMIT, "model_input_hw": list(geo["model_hw"]), "timing": timing,
            "frame0_extrinsic_offset_deg": float(C.angle_deg(C.nearest_rotation(out["extrinsic"][0][:3, :3]))),
            "checks": out.get("checks"), "host": platform.node() if a.record_host else None,
            "model_info": getattr(model, "info", {"model": "fake"}),
            "confidence": "median VGGT depth_conf over the object's pixels (model-input image); a proxy, VGGT "
                          "has no per-camera confidence"}
    method = DRY_METHOD if a.dry_run else "vggt"
    pred = C.write_pred(os.path.join(out_dir, "pred.json"), scan_dir=scan_dir, scan_id=sid, method=method,
                        settings=settings, R_rel_cam=list(R_rel), confidence=conf, extras=extras, meta=meta,
                        t_rel_cam=list(t_rel), translation_units="VGGT model units (per-call normalised scale, "
                                                                 "unknown; one per file)")
    npz = {k: out[k] for k in ("pose_enc", "extrinsic", "intrinsic", "depth_conf", "depth", "track", "vis",
                               "track_conf") if k in out}
    npz["depth_conf"] = npz["depth_conf"].astype(np.float16)
    if qp is not None:
        npz["query_points_xy_index"] = qp
    npz.update({"V_virtual_from_orig": np.array(geo["V"]), "K_orig": np.array(gt["intrinsics"]["K"]),
                "K_prepared": np.array(geo["K_img"]), "A_model_from_prepared": np.array(geo["A"]),
                "K_model_input": np.array(geo["K_model"]),
                "H_model_from_orig": np.array([A @ H for A, H in zip(geo["A"], geo["H_img_from_orig"])]),
                "R_rel_cam_pred": R_rel, "t_rel_cam_pred": t_rel, "labels_model": np.array(geo["labels_model"], np.uint8),
                "model_wall_s": np.nan if timing["model_wall_s"] is None else timing["model_wall_s"],
                "peak_gpu_mem_mib": np.nan if timing["peak_gpu_mem_mib"] is None else timing["peak_gpu_mem_mib"],
                "total_wall_s": t_total})
    np.savez_compressed(os.path.join(out_dir, "raw_outputs.npz"), **npz)
    return pred, timing


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", nargs="+", required=True, help="scan folders")
    p.add_argument("--scan_root", default=None, help="root used for scan ids (default <project>/sim/out)")
    p.add_argument("--modes", nargs="+", default=list(I.MODES), choices=I.MODES)
    p.add_argument("--fill", default="white", help="white | black | gray | mean | R,G,B")
    p.add_argument("--preprocess", default="crop", choices=["crop", "pad"], help="VGGT loader mode")
    p.add_argument("--crop_size", type=int, default=518)
    p.add_argument("--crop_fill", type=float, default=0.8, help="object extent as a share of the re-aimed crop")
    p.add_argument("--crop_zoom", default="scan", choices=["scan", "frame"])
    p.add_argument("--segmenter", default="sim", help="'sim' (simulator masks) or 'module:Class'")
    p.add_argument("--tracks", type=int, default=0, help="number of point tracks to request (0 = none)")
    p.add_argument("--save_depth", action="store_true")
    p.add_argument("--weights", default=os.path.join(C.PROJECT_ROOT, "weights", "VGGT-1B-Commercial"),
                   help="HF repo id, local snapshot folder, or .pt/.safetensors file")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="auto", help="auto | bfloat16 | float16 | float32")
    p.add_argument("--no_warmup", action="store_true", help="skip the untimed warm-up call")
    p.add_argument("--out_root", default=None, help="default track/out (track/out_dryrun with --dry_run)")
    p.add_argument("--tag", default=None)
    p.add_argument("--record_host", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="replace the model call with ground truth + noise")
    p.add_argument("--dry_noise_deg", type=float, default=1.0)
    p.add_argument("--dry_gauge_deg", type=float, default=5.0)
    p.add_argument("--dry_seed", type=int, default=0)
    p.add_argument("--dry_pos_noise_mm", type=float, default=0.0, help="object-centre offset injected by the fake")
    a = p.parse_args(argv)
    a.out_root = a.out_root or os.path.join(C.PROJECT_ROOT, "track", "out_dryrun" if a.dry_run else "out")
    if a.dry_run:
        model = FakeVGGT(a.dry_noise_deg, a.dry_gauge_deg, a.dry_seed, a.dry_pos_noise_mm)
    else:
        model = VGGTModel(a.weights, a.device, a.dtype)
        print(f"[run_vggt] model loaded in {model.load_s:.1f} s: {model.info}")
    first = True
    written = []
    for scan in a.scan:
        for mode in a.modes:
            if first and not a.dry_run and not a.no_warmup:  # untimed warm-up on the first scan
                run_one(scan, mode, argparse.Namespace(**{**vars(a), "out_root": os.path.join(a.out_root, "_warmup")}),
                        model, True)
                first = False
            pred, timing = run_one(scan, mode, a, model, first)
            first = False
            written.append(pred)
            mw = timing["model_wall_s"]
            pk = timing["peak_gpu_mem_mib"]
            print(f"[run_vggt] {pred}  model {('-' if mw is None else f'{mw:.2f} s')}, peak GPU "
                  f"{('-' if pk is None else f'{pk:.0f} MiB')}, total {timing['total_s']:.2f} s")
    return written


if __name__ == "__main__":
    main()
