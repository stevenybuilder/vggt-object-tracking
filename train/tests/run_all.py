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
        test_lora()
        test_resume(root, tmp, "A")
        test_resume(root, tmp, "B_full")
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
