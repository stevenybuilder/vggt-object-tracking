"""R1-pilot training loop, one script for both arms (arm chosen by the config).

  python train/train.py --config train/configs/arm_a.json --out train/runs/arm_a            # train / resume
  python train/train.py --config train/configs/arm_a.json --out train/runs/arm_a_measure --measure 50
  python train/train.py --config train/configs/arm_b_small.json --out train/runs/arm_b_small   # needs the token cache (also arm_b_full)

Saves ONLY the trained parameters + AdamW state + step + RNG states every `ckpt_every` updates
(<out>/ckpt/step_XXXXXX.pt, atomic write, last `keep` kept) and resumes from the latest one. Batches are drawn from a
per-update generator seeded by (seed, step), so a resumed run sees the same clips, frames and augmentation as an
uninterrupted one. Log: <out>/train_log.jsonl, one line per update.
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402
import model as M  # noqa: E402


def lr_factor(step, total, warmup_frac, floor=0.0):
    """Linear warm-up over warmup_frac of the run, then cosine to `floor` (VGGT default.yaml schedule shape)."""
    w = max(1, int(round(warmup_frac * total)))
    if step < w:
        return (step + 1) / w
    p = (step - w) / max(1, total - w)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def rng_state():
    st = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def save_ckpt(out, step, model, opt, keep=2):
    d = os.path.join(out, "ckpt")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"step_{step:06d}.pt")
    torch.save({"step": step, "trainable": trainable_state(model), "opt": opt.state_dict(), "rng": rng_state()},
               p + ".tmp")
    os.replace(p + ".tmp", p)
    for old in sorted(glob.glob(os.path.join(d, "step_*.pt")))[:-keep]:
        os.remove(old)
    return p


def latest_ckpt(out):
    c = sorted(glob.glob(os.path.join(out, "ckpt", "step_*.pt")))
    return c[-1] if c else None


def load_trainable(model, sd):
    missing = [n for n, p in model.named_parameters() if p.requires_grad and n not in sd]
    assert not missing, f"checkpoint lacks trained parameters: {missing[:3]}"
    model.load_state_dict(sd, strict=False)


# ----------------------------------------------------------------------------- model setup per arm
def setup(cfg, device, model=None):
    """Returns (model, trainable param list, stock reference fn for replay or None)."""
    arm = cfg["arm"]
    if model is None:
        model = M.load_stock(device) if not cfg.get("tiny") else M.tiny_model(**cfg["tiny"]).to(device)
    model.requires_grad_(False)
    if arm == "A":
        names = M.inject_lora(model.aggregator, cfg["lora"]["rank"], cfg["lora"]["alpha"], tuple(cfg["lora"]["targets"]))
        model.to(device)
        params = [p for n, p in model.aggregator.named_parameters() if n in set(names)]
    elif arm == "B":
        model.aggregator = torch.nn.Identity()  # arm B trains from cached tokens; the backbone is never run here
        if cfg.get("head_lora"):  # arm B small: adapters on the camera head's trunk attention, rest of the head frozen
            L = cfg["head_lora"]
            names = set(M.inject_lora(model.camera_head, L["rank"], L["alpha"], tuple(L["targets"]), blocks="trunk"))
            model.to(device)
            params = [p for n, p in model.camera_head.named_parameters() if n in names]
        else:  # arm B full: the whole camera head
            model.camera_head.requires_grad_(True)
            params = list(model.camera_head.parameters())
    else:
        raise ValueError(arm)
    for p in params:
        p.requires_grad_(True)
    return model, params


# ----------------------------------------------------------------------------- batches
def batch_arm_a(cfg, clips, step):
    rng = np.random.default_rng([cfg["seed"], step])
    pick = rng.choice(len(clips), cfg["clips_per_update"], replace=False)
    ims, ext, Ks, info = [], [], [], []
    for i in pick:  # every arm A sample is an augmented view, so the erasing p is sampled_share itself
        a, e, k, inf = D.training_sample(clips[i], rng, cfg["frames_per_clip"], cfg["aug"],
                                         occ_key=(cfg["seed"], step, int(i)), occ_p=D.occlusion_p(cfg["aug"]))
        ims.append(a), ext.append(e), Ks.append(k), info.append(inf)
    replay = cfg["replay"]["on"] and rng.uniform() < cfg["replay"]["p"]
    full = clips[pick[0]].full_frames() if replay else None
    return np.stack(ims), np.stack(ext), np.stack(Ks), info, full


class TokenCache:
    """Arm B cache written by cache_tokens.py: <cache>/<clip_id>.npz with tok (K,50,C) f32, ext (K,50,3,4),
    K (50,3,3), hw (2,), full_tok (F,C), full_pose (F,9); with the erasing on also occluded (K,), hidden_realised
    (K,50) and aug_json, the aug block the views were made with (must equal the config's)."""
    def __init__(self, d, ids, aug=None):
        self.files = [os.path.join(d, f"{i}.npz") for i in ids]
        miss = [f for f in self.files if not os.path.exists(f)]
        assert not miss, f"{len(miss)} clips missing from the token cache, e.g. {miss[:2]}"
        if aug is not None and self.files:  # arm B's augmentation lives in the cache: refuse one made with another
            z = np.load(self.files[0])
            on = aug.get("occlusion", {}).get("on", False)
            got = json.loads(str(z["aug_json"])) if "aug_json" in z.files else None
            assert (got == aug) if on else not (got or {}).get("occlusion", {}).get("on", False), \
                f"token cache {d} was made with aug {got}, config has {aug}: rebuild the cache"

    def __len__(self):
        return len(self.files)

    def get(self, i):
        return np.load(self.files[i])


def batch_arm_b(cfg, cache, step):
    rng = np.random.default_rng([cfg["seed"], step])
    pick = rng.choice(len(cache), cfg["clips_per_update"], replace=False)
    tok, ext, Ks, hw, info = [], [], [], None, []
    for i in pick:
        z = cache.get(i)
        v = int(rng.integers(z["tok"].shape[0]))
        idx = D.select_frames(rng, z["tok"].shape[1], cfg["frames_per_clip"])
        tok.append(z["tok"][v, idx]), ext.append(z["ext"][v, idx]), Ks.append(z["K"][idx])
        hw = tuple(int(x) for x in z["hw"])
        info.append({"clip": os.path.basename(cache.files[i]), "view": v, "frames": idx.tolist()})
        if "hidden_realised" in z.files:
            info[-1].update(occluded=bool(z["occluded"][v]), hidden=z["hidden_realised"][v, idx].tolist())
    replay = None
    if cfg["replay"]["on"] and rng.uniform() < cfg["replay"]["p"]:
        z = cache.get(pick[0])
        replay = (z["full_tok"], z["full_pose"])
    return np.stack(tok), np.stack(ext), np.stack(Ks), hw, info, replay


# ----------------------------------------------------------------------------- one update
def update(cfg, model, opt, params, step, total, device, batch, amp):
    f = lr_factor(step, total, cfg["optim"]["warmup_frac"], cfg["optim"].get("lr_floor_frac", 0.0))
    for g in opt.param_groups:
        g["lr"] = cfg["optim"]["lr"] * f
    lw = cfg["loss"]
    torch.manual_seed(cfg["seed"] * 100003 + step)
    ac = dict(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=amp)
    logs = {}
    if cfg["arm"] == "A":
        ims, ext, Ks, info, full = batch
        x = torch.from_numpy(ims).permute(0, 1, 4, 2, 3).contiguous().to(device)
        gt = M.gt_encoding(torch.from_numpy(ext).float().to(device), torch.from_numpy(Ks).float().to(device),
                           x.shape[-2:])
        with torch.autocast(**ac):
            pose = model(x)
        loss, logs = M.camera_loss(pose, gt, **lw)
        if full is not None:
            xf = torch.from_numpy(full).float().div(255).permute(0, 3, 1, 2)[None].to(device)
            xf = xf[..., : xf.shape[-2] // 14 * 14, : xf.shape[-1] // 14 * 14]
            with torch.no_grad(), torch.autocast(**ac):
                M.set_lora(model, False)
                tgt = model(xf)[-1].detach()
                M.set_lora(model, True)
            with torch.autocast(**ac):
                pr = model(xf)
            rl, _ = M.camera_loss(pr, tgt, **lw)
            loss = loss + cfg["replay"]["weight"] * rl
            logs["loss_replay"] = float(rl)
    else:
        tok, ext, Ks, hw, info, rep = batch
        gt = M.gt_encoding(torch.from_numpy(ext).float().to(device), torch.from_numpy(Ks).float().to(device), hw)
        t = torch.from_numpy(tok).float().to(device)[:, :, None, :]
        loss, logs = M.camera_loss(model.camera_head([t]), gt, **lw)
        if rep is not None:
            ft = torch.from_numpy(rep[0]).float().to(device)[None, :, None, :]
            rl, _ = M.camera_loss(model.camera_head([ft]), torch.from_numpy(rep[1]).float().to(device)[None], **lw)
            loss = loss + cfg["replay"]["weight"] * rl
            logs["loss_replay"] = float(rl)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(params, cfg["optim"]["grad_clip"])
    opt.step()
    logs.update(loss=float(loss), grad_norm=float(gn), lr=opt.param_groups[0]["lr"], replay="loss_replay" in logs)
    return logs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--measure", type=int, default=0, help="run N updates from step 0, print speed, save nothing")
    ap.add_argument("--stop_after", type=int, default=0, help="stop (after a checkpoint) once this step is reached")
    ap.add_argument("--deadline_epoch", type=float, default=0,
                    help="unix time: save a checkpoint at the current step and exit before starting a later update")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    root = cfg["data_root"] if os.path.isabs(cfg["data_root"]) else os.path.join(M.ROOT, cfg["data_root"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    if cfg.get("deterministic", True):
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
    model, params = setup(cfg, a.device)
    n_tr = sum(p.numel() for p in params)
    print(f"arm {cfg['arm']}: trainable parameters {n_tr:,}", flush=True)
    opt = torch.optim.AdamW(params, lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"],
                            betas=tuple(cfg["optim"]["betas"]))
    total = cfg["updates"]
    start = 0
    ck = None if a.measure else latest_ckpt(a.out)
    if ck:
        st = torch.load(ck, map_location="cpu")
        load_trainable(model, st["trainable"])
        opt.load_state_dict(st["opt"])
        set_rng_state(st["rng"])
        start = st["step"]
        print(f"resumed from {ck} at step {start}", flush=True)
    model.train()  # aggregator checkpoints every block in train mode (aggregator.py); no dropout in VGGT
    if cfg["arm"] == "A":
        clips = [D.Clip(d) for d in D.list_clips(root, "train")][: cfg.get("n_clips") or None]
        source = lambda s: batch_arm_a(cfg, clips, s)  # noqa: E731
    else:
        ids = [os.path.basename(d) for d in D.list_clips(root, "train")][: cfg.get("n_clips") or None]
        cache = TokenCache(os.path.join(M.ROOT, cfg["cache_dir"]), ids, cfg["aug"])
        source = lambda s: batch_arm_b(cfg, cache, s)  # noqa: E731
    end = min(total, a.measure) if a.measure else total
    cuda = a.device.startswith("cuda")
    amp = cuda and cfg.get("bf16", True)
    log = open(os.path.join(a.out, "measure_log.jsonl" if a.measure else "train_log.jsonl"), "a")
    times, peaks = [], []
    for step in range(start, end):
        if a.deadline_epoch and not a.measure and time.time() > a.deadline_epoch:
            if step > start:
                print(f"deadline: saved {save_ckpt(a.out, step, model, opt, cfg.get('keep_ckpts', 2))}", flush=True)
            break
        t0 = time.perf_counter()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        b = source(step)
        t_data = time.perf_counter() - t0
        lg = update(cfg, model, opt, params, step, total, a.device, b, amp)
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        times.append(dt)
        lg.update(step=step + 1, s_update=round(dt, 4), s_data=round(t_data, 4), time=time.time(),
                  peak_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None)
        if cfg["aug"].get("occlusion", {}).get("on", False):  # realised hidden share per sample and frame
            inf = b[3] if cfg["arm"] == "A" else b[4]
            lg.update(occluded=[i.get("occluded") for i in inf],
                      hidden=[[None if h is None or h != h else round(h, 4) for h in i.get("hidden") or []] for i in inf])
        peaks.append(lg["peak_mib"])
        log.write(json.dumps(lg) + "\n")
        log.flush()
        s1 = step + 1
        if not a.measure and (s1 % cfg["ckpt_every"] == 0 or s1 == total):
            p = save_ckpt(a.out, s1, model, opt, cfg.get("keep_ckpts", 2))
            print(f"step {s1}: loss {lg['loss']:.4f}, {np.mean(times[-cfg['ckpt_every']:]):.2f} s/update, saved {p}",
                  flush=True)
            if a.stop_after and s1 >= a.stop_after:
                break
    if a.measure:
        w = times[3:] if len(times) > 6 else times
        spu = float(np.mean(w))
        peak = max(peaks) if cuda else None
        res = {"arm": cfg["arm"], "updates": len(times), "s_per_update_mean": spu, "s_per_update_median":
               float(np.median(w)), "peak_gpu_mib": peak, "projected_1000_updates_h": spu * 1000 / 3600,
               "projected_run_h": spu * total / 3600, "trainable_params": n_tr,
               "frames_per_update": cfg["clips_per_update"] * cfg["frames_per_clip"],
               "device": torch.cuda.get_device_name(0) if cuda else "cpu"}
        json.dump(res, open(os.path.join(a.out, "measure.json"), "w"), indent=1)
        print(json.dumps(res, indent=1), flush=True)
    return model


if __name__ == "__main__":
    main()
