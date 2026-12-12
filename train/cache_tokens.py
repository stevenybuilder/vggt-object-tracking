"""Arm B token cache: run the frozen aggregator once per clip view and keep exactly what the camera head reads.

The camera head reads aggregated_tokens_list[-1][:, :, 0] (vggt/heads/camera_head.py line 89): the layer-23 camera
token, 2048 floats per frame (frame- and global-attention halves). It depends on every frame in the same forward
(global attention), so each view is one 50-frame forward, the same frame count as evaluation. Stored as float32:
8,192 bytes per frame. In-plane rotation cannot be applied after caching, so each clip is cached as K views:
view 0 un-augmented, views 1..K-1 with the full training augmentation (roll, jitter, blur, noise) drawn from
rng(seed, clip index, view). Also stored per clip: labels per view, crop K, the 8 whole frames' camera tokens and
stock VGGT's camera output for them (arm B's replay target), and stock's output on view 0.

  python train/cache_tokens.py --config train/configs/arm_b_full.json [--limit N]
One <cache_dir>/<clip_id>.npz per clip, written atomically; finished clips are skipped (resumable).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402
import model as M  # noqa: E402
from labels import camera_labels  # noqa: E402


def forward(model, x, amp):
    with torch.no_grad(), torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
        pose, tok = model(x, return_tokens=True)
    return pose[-1][0].float().cpu().numpy(), tok[0].cpu().numpy().astype(np.float32)


def cache_clip(model, clip, ci, cfg, device, amp):
    K_views = cfg["cache_views"]
    idx = np.arange(clip.n)
    imgs = np.stack([clip.crop(k) for k in idx])
    ms = [clip.mask(k) for k in idx]
    masks = None if any(m is None for m in ms) else np.stack(ms)
    toks, exts, stock0 = [], [], None
    for v in range(K_views):
        if v == 0:
            ims, roll = imgs.astype(np.float32) / 255.0, np.zeros(clip.n)
        else:
            ims, roll = D.augment_clip(np.random.default_rng([cfg["seed"], ci, v]), imgs, masks, clip.K, cfg["aug"])
        x = torch.from_numpy(ims).permute(0, 3, 1, 2)[None].to(device)
        pose, tok = forward(model, x, amp)
        stock0 = pose if v == 0 else stock0
        toks.append(tok)
        exts.append(camera_labels(clip.T, clip.V, roll if np.any(roll) else None, clip.pts)[0])
    out = {"tok": np.stack(toks), "ext": np.stack(exts).astype(np.float32), "K": clip.K.astype(np.float32),
           "hw": np.array(imgs.shape[1:3]), "stock_pose_view0": stock0}
    if clip.full:
        xf = torch.from_numpy(clip.full_frames()).float().div(255).permute(0, 3, 1, 2)[None]
        xf = xf[..., : xf.shape[-2] // 14 * 14, : xf.shape[-1] // 14 * 14].to(device)
        out["full_pose"], out["full_tok"] = forward(model, xf, amp)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--deadline_epoch", type=float, default=0, help="no new clip after this unix time")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    root = cfg["data_root"] if os.path.isabs(cfg["data_root"]) else os.path.join(M.ROOT, cfg["data_root"])
    out = cfg["cache_dir"] if os.path.isabs(cfg["cache_dir"]) else os.path.join(M.ROOT, cfg["cache_dir"])
    os.makedirs(out, exist_ok=True)
    dirs = D.list_clips(root, "train")[: cfg.get("n_clips") or None]
    dirs = dirs[: a.limit] if a.limit else dirs
    model = M.load_stock(a.device) if not cfg.get("tiny") else M.tiny_model(**cfg["tiny"]).to(a.device)
    model.eval()
    amp = a.device.startswith("cuda")
    t_start, n_done = time.perf_counter(), 0
    todo = [(ci, d) for ci, d in enumerate(dirs) if not os.path.exists(os.path.join(out, os.path.basename(d) + ".npz"))]
    print(f"{len(dirs)} clips, {len(dirs) - len(todo)} cached already, {cfg['cache_views']} views per clip", flush=True)
    for ci, d in todo:
        if a.deadline_epoch and time.time() > a.deadline_epoch:
            print("deadline reached; stopping", flush=True)
            break
        clip = D.Clip(d)
        z = cache_clip(model, clip, ci, cfg, a.device, amp)
        p = os.path.join(out, clip.id + ".npz")
        with open(p + ".tmp", "wb") as f:
            np.savez(f, **z)
        os.replace(p + ".tmp", p)
        n_done += 1
        if n_done in (5, 20) or n_done % 100 == 0:
            spc = (time.perf_counter() - t_start) / n_done
            print(f"{n_done} clips: {spc:.2f} s per clip, projected {spc * len(todo) / 3600:.2f} h for {len(todo)}; "
                  f"{z['tok'].nbytes / z['tok'].shape[0] / z['tok'].shape[1]:.0f} bytes per frame", flush=True)
    json.dump({"clips": len(dirs), "views": cfg["cache_views"], "bytes_per_frame": 2048 * 4, "dtype": "float32",
               "source": "aggregated_tokens_list[-1][:, :, 0]"}, open(os.path.join(out, "cache_info.json"), "w"))


if __name__ == "__main__":
    main()
