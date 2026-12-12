"""Runtime (GPU): simulator gate G0. Renders the 5 arms x 30 clips of sim/out/g0/_plan/plan.json (MuJoCo 4.1, EGL,
process pool) and runs stock VGGT (run_vggt.py's own VGGTModel / run_one, bf16) in two input modes (object,
object_crop) on every clip, one forward at a time, two threads so one call's CPU preparation overlaps the other's
forward (as in hot3d_vggt_driver.py).

  python3 tools/colab/g0_driver.py       # settings in _xfer/g0/cfg.json: {"clip_end": N, "deadline_epoch": T}

Per clip index i (all 5 arms, in a pool worker): distance search for arms B, C, D (median visible object px over
frames 0,5,..,45,49 within 5 % of the HOT3D twin's), render, sim/check_scan.py, a small contact sheet
(sheet_g0.jpg) and _render.json (written last = completion marker). VGGT work is queued in clip order (clip, arm,
mode). Batches of 2 clip indices -> _xfer/g0/batch_XXX.tar.gz + .sha256 (arcnames relative to the project root):
gt.json, frame_times.csv, gyro.csv, _render.json, _check.txt, sheet_g0.jpg per clip, pred.json +
raw_outputs_slim.npz per call, logs, timings. raw_outputs.npz and inputs/ are deleted after each call.
Resumable: finished renders (_render.json) and calls (pred.json + slim npz) are skipped; batches listed in
_xfer/g0/skip_batches.json (already on the Mac, for a fresh runtime) are skipped entirely. No new call starts after
deadline_epoch or once _xfer/g0/STOP exists."""
import os, sys
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1", MUJOCO_GL="egl")
import argparse, contextlib, csv, glob, hashlib, io, json, multiprocessing as mp, queue, shutil, tarfile, threading
import time, traceback
import numpy as np

ROOT = "/content/vggt_run"
os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, "track"), os.path.join(ROOT, "sim")]
PLAN = "sim/out/g0/_plan/plan.json"
SIMD = "sim/out/g0"
OUTR = "track/results_g0"
XF = "_xfer/g0"
CFG = os.path.join(XF, "cfg.json")
MODES = ["object", "object_crop"]
ARMS = ["A", "B", "C", "D", "E"]
BATCH = 2
WEIGHTS = "weights/VGGT-1B"
BG_MAN = "sim/assets/backdrops/backgrounds_manifest.csv"
PROBE_FRAMES = list(range(0, 50, 5)) + [49]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def plan():
    return json.load(open(PLAN))["plan"]


def entry(pl, arm, i):
    return next(p for p in pl if p["arm"] == arm and p["clip_index"] == i)


def scan_dir(e):
    return os.path.join(SIMD, e["arm"], e["clip_id"])


# ------------------------------------------------------------------ rendering (pool workers)
def visible_px(argv, frames):
    import make_scan as M, mujoco
    cfg = M.parse_args(argv)
    sc = M.Scan(cfg)
    sc.schedule(); sc.pose(0); sc.close_hand()
    r = mujoco.Renderer(sc.model, cfg.height, cfg.width)
    opt = mujoco.MjvOption()
    px = []
    for k in frames:
        sc.pose(k)
        r.update_scene(sc.data, camera="cam", scene_option=opt)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        r.enable_segmentation_rendering()
        s = r.render()
        r.disable_segmentation_rendering()
        px.append(int(((s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (s[..., 0] == sc.obj_geom)).sum()))
    r.close()
    return float(np.median(px)), px


def focal(e):
    return (518 / 2) / np.tan(np.radians(e["args"]["fovy"]) / 2)


def tune(e, tmp):
    """Camera distance so the median visible object px equals the twin's; area ~ 1/d^2."""
    import make_g0 as G
    d, hist = 0.5, []
    for it in range(5):
        med, _ = visible_px(G.argv_for(e, tmp, cam_dist=d), PROBE_FRAMES)
        hist.append({"cam_dist": d, "px_median": med})
        if med > 0 and abs(med / e["target_px"] - 1) < 0.05:
            return d, hist
        d = float(np.clip(d * np.sqrt(max(med, 1.0) / e["target_px"]), 0.12, 4.0))
    return d, hist + [{"cam_dist": d, "note": "not within 5 % after 5 probes; final distance used as is"}]


def backdrops():
    rows = list(csv.DictReader(open(BG_MAN)))
    return [r["cube_png"] for r in rows]


def sheet(sd, gt, out_jpg, title):
    """6 frames: full frame / zoom on the object / object-only zoom (white fill), as a small JPEG."""
    from PIL import Image, ImageDraw
    ks = [0, 10, 20, 30, 40, 49]
    T = 300
    im = Image.new("RGB", (len(ks) * T, 3 * T + 24), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.text((4, 4), title, fill=(0, 0, 0))
    for j, k in enumerate(ks):
        fr = gt["frames"][k]
        rgb = np.asarray(Image.open(os.path.join(sd, fr["rgb"])).convert("RGB"))
        lab = np.asarray(Image.open(os.path.join(sd, fr["mask"])))
        obj = lab == 2
        im.paste(Image.fromarray(rgb).resize((T, T)), (j * T, 24))
        if obj.any():
            ys, xs = np.nonzero(obj)
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            side = max(64, 1.6 * max(np.ptp(xs), np.ptp(ys)))
        else:
            cx = cy = 259; side = 128
        box = tuple(int(round(v)) for v in (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2))
        im.paste(Image.fromarray(rgb).crop(box).resize((T, T), Image.NEAREST), (j * T, 24 + T))
        ob = rgb.copy(); ob[~obj] = 255
        im.paste(Image.fromarray(ob).crop(box).resize((T, T), Image.NEAREST), (j * T, 24 + 2 * T))
        cv = fr["hand_coverage"]
        dr.rectangle([j * T, 24, j * T + T - 1, 40], fill=(0, 0, 0))
        dr.text((j * T + 3, 27), f"#{k} turn {fr['turn_deg']:.0f} px {fr['object_px_visible']} "
                                 f"cov {'-' if cv is None else f'{cv:.2f}'}", fill=(255, 255, 255))
    im.save(out_jpg, quality=85)


def render_clip(i):
    import make_scan as M, check_scan as CK, make_g0 as G
    pl = plan()
    res, t_clip = {}, time.time()
    for arm in ARMS:
        e = entry(pl, arm, i)
        sd = scan_dir(e)
        done = os.path.join(sd, "_render.json")
        if os.path.exists(done):
            res[arm] = json.load(open(done))
            continue
        if os.path.exists(sd):
            shutil.rmtree(sd)
        t0 = time.time()
        try:
            hist = None
            if e["tune"] is True:
                d, hist = tune(e, sd)
            elif e["tune"] == "D":
                if "error" in res["D"]:
                    raise RuntimeError("arm D failed, E needs its distance")
                d = res["D"]["cam_dist"]
            else:
                d = e["args"]["cam_dist"]
            mr = max(0.004, 4.0 * d / focal(e))  # >= 4 px marker radius for check (a)
            bd = None
            if e.get("backdrop"):
                bgs = backdrops()
                bd = bgs[i % len(bgs)]
            with contextlib.redirect_stdout(io.StringIO()) as so:
                M.Scan(M.parse_args(G.argv_for(e, sd, cam_dist=d, marker_r=mr, backdrop=bd))).run()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = CK.main(sd)
            open(os.path.join(sd, "_check.txt"), "w").write(buf.getvalue())
            gt = json.load(open(os.path.join(sd, "gt.json")))
            fr = gt["frames"]
            vis = np.array([f["object_px_visible"] for f in fr], float)
            cov = np.array([np.nan if f["hand_coverage"] is None else f["hand_coverage"] for f in fr])
            fa = np.array([np.nan if f["forearm_coverage"] is None else f["forearm_coverage"] for f in fr])
            sheet(sd, gt, os.path.join(sd, "sheet_g0.jpg"),
                  f"G0 arm {arm} clip {e['clip_id']} twin {e['twin']} cam_dist {d:.3f} m target px {e['target_px']:.0f}")
            lines = buf.getvalue().splitlines()
            rec = {"arm": arm, "clip_index": i, "clip_id": e["clip_id"], "object": e["object"], "twin": e["twin"],
                   "cam_dist": d, "marker_r": mr, "backdrop": bd, "tune": hist, "target_px": e["target_px"],
                   "px_median_all_frames": float(np.median(vis)), "px_min": float(vis.min()),
                   "empty_object_frames": int((vis == 0).sum()), "hand_coverage_mean": float(np.nanmean(cov)),
                   "hand_coverage_max": float(np.nanmax(cov)), "forearm_coverage_max": float(np.nanmax(fa)),
                   "frames_forearm_cov_gt_10pct": int((fa > 0.1).sum()),
                   "true_turn_max_deg": float(max(f["turn_deg"] for f in fr)),
                   "check_rc": rc, "check_a": next((l for l in lines if l.startswith("(a)")), ""),
                   "check_b": next((l for l in lines if l.startswith("(b)")), ""),
                   "check_c": next((l for l in lines if l.startswith("(c)")), ""),
                   "render_s": time.time() - t0, "make_scan_log": so.getvalue()[-1500:]}
            json.dump(rec, open(done, "w"), indent=1)
            res[arm] = rec
        except Exception as ex:
            res[arm] = {"arm": arm, "clip_index": i, "error": repr(ex)[:400], "trace": traceback.format_exc()[-2500:]}
    return i, res, time.time() - t_clip


# ------------------------------------------------------------------ VGGT (main process)
def ns(mode):
    return argparse.Namespace(scan_root=SIMD, modes=MODES, fill="white", preprocess="crop", crop_size=518,
                              crop_fill=0.8, crop_zoom="scan", segmenter="sim", tracks=0, save_depth=False,
                              weights=WEIGHTS, device="cuda", dtype="auto", no_warmup=False,
                              out_root=os.path.join(OUTR, mode), tag=None, record_host=False, dry_run=False,
                              dry_noise_deg=1.0, dry_gauge_deg=5.0, dry_seed=0, dry_pos_noise_mm=0.0)


def out_dir(e, mode):
    import run_vggt as RV
    return os.path.join(OUTR, mode, e["arm"], e["clip_id"], RV.default_tag(mode, "white", "crop"))


def call_done(e, mode):
    od = out_dir(e, mode)
    return os.path.exists(os.path.join(od, "pred.json")) and os.path.exists(os.path.join(od, "raw_outputs_slim.npz"))


def slim(odir):
    z = np.load(os.path.join(odir, "raw_outputs.npz"))
    dc, lab = z["depth_conf"].astype(np.float32), z["labels_model"]
    keep = {k: z[k] for k in z.files if k not in ("depth_conf", "labels_model")}
    keep["conf_median_object"] = np.array([np.median(dc[k][lab[k] == 2]) if (lab[k] == 2).any() else np.nan
                                           for k in range(len(dc))])
    keep["conf_median_all"] = np.array([np.median(dc[k]) for k in range(len(dc))])
    keep["object_px_model_input"] = (lab == 2).reshape(len(lab), -1).sum(1)
    np.savez_compressed(os.path.join(odir, "raw_outputs_slim.npz"), **keep)
    os.remove(os.path.join(odir, "raw_outputs.npz"))


class LockedModel:
    def __init__(self, m):
        self.m, self.lock, self.info = m, threading.Lock(), m.info
        self.orig_load = m.load

    def __call__(self, batch):
        pre = self.orig_load(batch["image_paths"], mode=batch["preprocess"])
        with self.lock:
            self.m.load = lambda paths, mode="crop": pre
            try:
                return self.m(batch)
            finally:
                self.m.load = self.orig_load


def log(msg):
    print(f"[g0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_batch(b, idxs, pl):
    tar = os.path.join(XF, f"batch_{b:03d}.tar.gz")
    with tarfile.open(tar + ".part", "w:gz") as tf:
        for i in idxs:
            for arm in ARMS:
                e = entry(pl, arm, i)
                sd = scan_dir(e)
                for fn in ("gt.json", "frame_times.csv", "gyro.csv", "_render.json", "_check.txt", "sheet_g0.jpg"):
                    if os.path.exists(os.path.join(sd, fn)):
                        tf.add(os.path.join(sd, fn), arcname=os.path.join(sd, fn))
                for mode in MODES:
                    od = out_dir(e, mode)
                    for fn in ("pred.json", "raw_outputs_slim.npz"):
                        if os.path.exists(os.path.join(od, fn)):
                            tf.add(os.path.join(od, fn), arcname=os.path.join(od, fn))
        for p in [os.path.join(XF, f) for f in ("timings.jsonl", "failures.json", "model_info.json", "render_log.jsonl",
                                                "cfg.json")] + sorted(glob.glob("_logs/g0_*.log")) + [BG_MAN]:
            if os.path.exists(p):
                tf.add(p, arcname=os.path.join(OUTR, "_runtime_logs", os.path.basename(p)))
    os.replace(tar + ".part", tar)
    open(tar + ".sha256", "w").write(sha(tar))


def main():
    import torch
    import run_vggt as RV
    os.makedirs(XF, exist_ok=True)
    pl = plan()
    c = json.load(open(CFG))
    skip = set(json.load(open(os.path.join(XF, "skip_batches.json")))) if os.path.exists(
        os.path.join(XF, "skip_batches.json")) else set()
    n_end = min(c["clip_end"], 30)
    batches = [list(range(s, min(s + BATCH, 30))) for s in range(0, 30, BATCH)]
    todo = [i for b, idxs in enumerate(batches) if b not in skip for i in idxs if i < n_end]
    log(f"clips to do {todo}; skipped batches {sorted(skip)}; deadline in {(c['deadline_epoch'] - time.time()) / 60:.0f} min")
    t0 = time.time()
    failures = json.load(open(os.path.join(XF, "failures.json"))) if os.path.exists(os.path.join(XF, "failures.json")) else []
    flock = threading.Lock()
    model = LockedModel(RV.VGGTModel(WEIGHTS, "cuda", "auto"))
    json.dump(model.info, open(os.path.join(XF, "model_info.json"), "w"), indent=1)
    log(f"model loaded in {model.m.load_s:.1f} s: {model.info}")
    jobs, results = queue.Queue(), {}
    stop = threading.Event()

    def worker():
        while True:
            item = jobs.get()
            if item is None:
                return
            e, mode = item
            key = (e["clip_index"], e["arm"], mode)
            cfgc = json.load(open(CFG))
            if time.time() > cfgc["deadline_epoch"] or os.path.exists(os.path.join(XF, "STOP")):
                stop.set()
                with flock:
                    results[key] = False
                continue
            ts = time.time()
            ok = False
            try:
                pred, tm = RV.run_one(scan_dir(e), mode, ns(mode), model, False)
                od = out_dir(e, mode)
                slim(od)
                shutil.rmtree(os.path.join(od, "inputs"), ignore_errors=True)
                meta = json.load(open(pred))["meta"]
                rec = {"arm": e["arm"], "clip_index": e["clip_index"], "clip_id": e["clip_id"], "mode": mode,
                       "model_wall_s": tm["model_wall_s"], "peak_gpu_mem_mib": tm["peak_gpu_mem_mib"],
                       "peak_gpu_reserved_mib": tm["peak_gpu_reserved_mib"], "prep_s": tm["prep_s"],
                       "total_s": tm["total_s"], "checks": meta["checks"],
                       "frame0_offset_deg": meta["frame0_extrinsic_offset_deg"], "start_epoch": ts,
                       "end_epoch": time.time()}
                with flock:
                    open(os.path.join(XF, "timings.jsonl"), "a").write(json.dumps(rec) + "\n")
                log(f"{e['arm']} {e['clip_id']} {mode}: model {tm['model_wall_s']:.1f} s, prep {tm['prep_s']:.1f} s, "
                    f"peak {tm['peak_gpu_mem_mib']:.0f} MiB")
                ok = True
            except torch.cuda.OutOfMemoryError as ex:
                torch.cuda.empty_cache()
                with flock:
                    failures.append({"key": list(key), "error": "OOM", "detail": str(ex)[:400]})
                log(f"OOM {key}")
            except Exception as ex:
                with flock:
                    failures.append({"key": list(key), "error": repr(ex)[:300], "trace": traceback.format_exc()[-2000:]})
                log(f"FAIL {key}: {ex!r}")
            with flock:
                results[key] = ok
                json.dump(failures, open(os.path.join(XF, "failures.json"), "w"), indent=1)

    threads = []
    warmed = False
    written = {b for b in range(len(batches)) if os.path.exists(os.path.join(XF, f"batch_{b:03d}.tar.gz.sha256"))}
    rendered = set()

    def flush():
        for b, idxs in enumerate(batches):
            if b in skip or b in written or any(i >= n_end for i in idxs):
                continue
            if not all(i in rendered for i in idxs):
                continue
            with flock:
                fin = all((i, arm, m) in results for i in idxs for arm in ARMS for m in MODES)
            if fin:
                write_batch(b, idxs, pl)
                written.add(b)
                log(f"batch {b:03d} written (clips {idxs}) at {time.time() - t0:.0f} s")

    ctx = mp.get_context("spawn")
    nw = max(2, min(8, (os.cpu_count() or 4) - 3))
    log(f"render pool {nw} workers")
    with ctx.Pool(nw) as pool:
        for i, res, dt in pool.imap(render_clip, todo):
            rendered.add(i)
            with flock:
                open(os.path.join(XF, "render_log.jsonl"), "a").write(json.dumps({"clip_index": i, "wall_s": dt, "arms": res}) + "\n")
            errs = {a: r["error"] for a, r in res.items() if "error" in r}
            log(f"rendered clip {i} in {dt:.0f} s; " + ", ".join(
                f"{a}: d={r.get('cam_dist', 0) or 0:.3f} px={r.get('px_median_all_frames', -1):.0f} chk={r.get('check_rc')}"
                for a, r in res.items() if "error" not in r) + (f"; ERRORS {errs}" if errs else ""))
            if not warmed:
                e0 = entry(pl, "A", i)
                if "error" not in res["A"]:
                    w = ns("object"); w.out_root = os.path.join(OUTR, "_warmup")
                    RV.run_one(scan_dir(e0), "object", w, model, True)
                    shutil.rmtree(os.path.join(OUTR, "_warmup"), ignore_errors=True)
                    warmed = True
                    log("warm-up done")
                    threads = [threading.Thread(target=worker, daemon=True) for _ in range(2)]
                    for th in threads:
                        th.start()
            for arm in ARMS:
                e = entry(pl, arm, i)
                for m in MODES:
                    key = (i, arm, m)
                    if "error" in res[arm]:
                        with flock:
                            results[key] = False
                            failures.append({"key": list(key), "error": "render failed: " + res[arm]["error"]})
                    elif call_done(e, m):
                        with flock:
                            results[key] = True
                    else:
                        jobs.put((e, m))
            flush()
    log("all renders done; waiting for VGGT calls")
    while True:
        with flock:
            n_done = len(results)
        if n_done >= len(todo) * len(ARMS) * len(MODES):
            break
        flush()
        time.sleep(5)
    for _ in threads:
        jobs.put(None)
    for th in threads:
        th.join()
    flush()
    done = {"failures": len(failures), "wall_s": time.time() - t0, "clips": todo, "stopped_early": stop.is_set(),
            "batches_written": sorted(written)}
    open(os.path.join(XF, f"DONE_{n_end}"), "w").write(json.dumps(done))
    log(f"DONE {done}")


if __name__ == "__main__":
    main()
