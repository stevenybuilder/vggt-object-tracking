"""Runtime (GPU): E0 resolution sweep - stock VGGT-1B on the 83 HOT3D dev tracks in re-aimed-crop mode at two cheaper
input sizes (uses the dev clips converted by g0b_driver.py stage prep, data/hot3d_scans). Settings in
_xfer/res_gate/cfg.json: {"deadline_epoch": T}. Track list: track/results_g0b/roll_removed/_plan/angles.json "tracks".

  518x336  the stored 518x518 re-aimed crop (same virtual camera V, same focal), keeping only the central 336 rows
           (rows 91..426); K_img gets the cropped principal point (cy - 91). VGGT's own crop-mode loader then sees a
           518 x 336 image and leaves it as is. Per frame the object pixels inside / outside the strip are recorded
           (res_info.json "strip"), so the share of frames whose object box is cut can be reported.
  336x336  the stored 518x518 re-aimed crop resized to 336 x 336 by VGGT's own load_and_preprocess_images_square
           (target_size=336; bicubic, no padding for a square image); inputs.py's replica uses the same target so
           the preprocess check stays meaningful.
Everything else is run_vggt.run_one in object_crop mode as the stored run (white fill, crop 518, fill 0.8, zoom scan,
bf16, 50 frames); three threads (input preparation overlaps), one forward at a time. Per call -> track/results_hot3d/res_gate/<size>/<track>/
{pred.json, raw_outputs_slim.npz, res_info.json}; 6-frame strip of the model inputs in res_gate/_strips/.
Batches of 10 tracks (both sizes) -> _xfer/res_gate/batch_XXX.tar.gz as each finishes; DONE_res.
No new call after deadline_epoch or once _xfer/res_gate/STOP exists. Resumable (finished calls are skipped)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g0b_driver as GD  # noqa: E402  (chdir to the project root, uncompressed inputs/*.png, offline HF)
import glob, json, queue, shutil, threading, time, traceback  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

OUT = "track/results_hot3d/res_gate"
RT = os.path.join(OUT, "_runtime")
STRIPS = os.path.join(OUT, "_strips")
XF = "_xfer/res_gate"
CFG = os.path.join(XF, "cfg.json")
PLAN = GD.PLAN
SIZES = ["518x336", "336x336"]
ROW0 = (518 - 336) // 2  # 91
TL = threading.local()


def log(msg):
    print(f"[res {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def install_patches():
    import inputs as I
    orig_prepare, orig_np = I.prepare_frame, I.vggt_preprocess_np

    def prepare_frame(rgb, seg, K, mode, fill="white", V=None, Kv=None, crop_size=518):
        out = orig_prepare(rgb, seg, K, mode, fill, V, Kv, crop_size)
        if getattr(TL, "size", None) != "518x336" or mode != "object_crop":
            return out
        im, lw, Kimg, VV, H, col = out
        n_all, n_in = int((lw == 2).sum()), int((lw[ROW0:ROW0 + 336] == 2).sum())
        TL.strip.append({"obj_px_518": n_all, "obj_px_in_strip": n_in, "box_cut": n_in < n_all})
        T = np.array([[1.0, 0, 0], [0, 1.0, -ROW0], [0, 0, 1.0]])
        Kimg = Kimg.copy()
        Kimg[1, 2] -= ROW0
        return im[ROW0:ROW0 + 336].copy(), lw[ROW0:ROW0 + 336].copy(), Kimg, VV, T @ H, col

    def vggt_preprocess_np(img_u8, mode="crop"):
        if getattr(TL, "size", None) != "336x336":
            return orig_np(img_u8, mode)
        # replica of vggt load_and_preprocess_images_square(target_size=336) for a square image
        h, w = img_u8.shape[:2]
        assert h == w, (h, w)
        A = np.diag([336 / w, 336 / h, 1.0])
        im = Image.fromarray(img_u8).convert("RGB").resize((336, 336), Image.Resampling.BICUBIC)
        return np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0, A

    I.prepare_frame, I.vggt_preprocess_np = prepare_frame, vggt_preprocess_np


class LockedModel:
    """One forward at a time; the loader (VGGT's own) runs before the lock in the calling thread."""
    def __init__(self, m):
        from vggt.utils.load_fn import load_and_preprocess_images_square
        self.m, self.lock, self.info = m, threading.Lock(), m.info
        self.orig_load, self.square = m.load, load_and_preprocess_images_square

    def __call__(self, batch):
        if getattr(TL, "size", None) == "336x336":
            pre = self.square(batch["image_paths"], target_size=336)[0]
        else:
            pre = self.orig_load(batch["image_paths"], mode=batch["preprocess"])
        with self.lock:
            self.m.load = lambda paths, mode="crop": pre
            try:
                return self.m(batch)
            finally:
                self.m.load = self.orig_load


def strip(odir, tid, size):
    from PIL import ImageDraw
    Tw = 224
    im = Image.new("RGB", (len(GD.STRIP_FRAMES) * Tw, Tw + 16), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((3, 2), f"{tid} {size}: model inputs (as written for VGGT's loader), frames {GD.STRIP_FRAMES}", fill=(0, 0, 0))
    for j, k in enumerate(GD.STRIP_FRAMES):
        p = os.path.join(odir, "inputs", f"{k:03d}.png")
        if os.path.exists(p):
            x = Image.open(p).convert("RGB")
            x.thumbnail((Tw, Tw))
            im.paste(x, (j * Tw, 16))
    os.makedirs(STRIPS, exist_ok=True)
    im.save(os.path.join(STRIPS, f"{tid}__{size}.jpg"), quality=85)


def done(size, tid):
    return all(os.path.exists(os.path.join(OUT, size, tid, f)) for f in ("pred.json", "raw_outputs_slim.npz", "res_info.json"))


def run_call(model, tid, size):
    import common as C
    import run_vggt as RV
    TL.size, TL.strip = size, []
    root = os.path.join(OUT, size)
    pred, tm = RV.run_one(os.path.join(GD.D, tid), GD.MODE, GD.ns(root), model, False)
    tagdir = os.path.dirname(pred)
    strip(tagdir, tid, size)
    GD.slim(tagdir)
    shutil.rmtree(os.path.join(tagdir, "inputs"), ignore_errors=True)
    doc = json.load(open(pred))
    doc["settings"]["res_gate_size"] = size
    doc["settings_hash"] = C.settings_hash(doc["settings"])
    fd = os.path.join(root, tid)
    json.dump(doc, open(os.path.join(fd, "pred.json"), "w"), indent=1)
    os.replace(os.path.join(tagdir, "raw_outputs_slim.npz"), os.path.join(fd, "raw_outputs_slim.npz"))
    os.remove(pred)
    os.rmdir(tagdir)
    json.dump({"track_id": tid, "size": size, "model_input_hw": doc["meta"]["model_input_hw"],
               "model_wall_s": tm["model_wall_s"], "peak_gpu_mem_mib": tm["peak_gpu_mem_mib"],
               "peak_gpu_reserved_mib": tm["peak_gpu_reserved_mib"], "prep_s": tm["prep_s"],
               "checks": doc["meta"]["checks"], "strip": TL.strip if size == "518x336" else None},
              open(os.path.join(fd, "res_info.json"), "w"), indent=1)
    return doc, tm


def logs():
    return [p for p in [os.path.join(RT, f) for f in ("timings.jsonl", "failures.json", "model_info.json")]
            + sorted(glob.glob(os.path.join(RT, "logs", "*.log")))]


def snapshot_logs():
    os.makedirs(os.path.join(RT, "logs"), exist_ok=True)
    for p in glob.glob("_logs/res_*.log") + glob.glob("_logs/guard_res_*.log"):
        shutil.copy(p, os.path.join(RT, "logs", os.path.basename(p)))


def main():
    import torch
    import run_vggt as RV
    for d in (XF, RT, STRIPS):
        os.makedirs(d, exist_ok=True)
    tids = json.load(open(PLAN))["tracks"]
    log(f"{len(tids)} tracks x {SIZES}; deadline in {(json.load(open(CFG))['deadline_epoch'] - time.time()) / 60:.0f} min")
    install_patches()
    fpath = os.path.join(RT, "failures.json")
    failures = json.load(open(fpath)) if os.path.exists(fpath) else []
    lock = threading.Lock()
    model = LockedModel(RV.VGGTModel(GD.WEIGHTS, "cuda", "auto"))
    json.dump(model.info, open(os.path.join(RT, "model_info.json"), "w"), indent=1)
    log(f"model loaded in {model.m.load_s:.1f} s: {model.info}")
    TL.size, TL.strip = "518x336", []
    RV.run_one(os.path.join(GD.D, tids[0]), GD.MODE, GD.ns(os.path.join(OUT, "_warmup")), model, True)
    shutil.rmtree(os.path.join(OUT, "_warmup"), ignore_errors=True)
    log("warm-up done")
    q, res = queue.Queue(), {}
    for t in tids:
        for s in SIZES:
            q.put((t, s))

    def stopped():
        return time.time() > json.load(open(CFG))["deadline_epoch"] or os.path.exists(os.path.join(XF, "STOP"))

    def worker():
        while True:
            try:
                tid, size = q.get_nowait()
            except queue.Empty:
                return
            if done(size, tid):
                with lock:
                    res[(tid, size)] = True
                continue
            if stopped():
                with lock:
                    res[(tid, size)] = False
                continue
            ts = time.time()
            try:
                doc, tm = run_call(model, tid, size)
                rec = {"track_id": tid, "size": size, "model_input_hw": doc["meta"]["model_input_hw"],
                       "model_wall_s": tm["model_wall_s"], "peak_gpu_mem_mib": tm["peak_gpu_mem_mib"],
                       "peak_gpu_reserved_mib": tm["peak_gpu_reserved_mib"], "prep_s": tm["prep_s"],
                       "total_s": tm["total_s"], "checks": doc["meta"]["checks"], "start_epoch": ts, "end_epoch": time.time()}
                with lock:
                    open(os.path.join(RT, "timings.jsonl"), "a").write(json.dumps(rec) + "\n")
                    res[(tid, size)] = True
                log(f"{tid} {size}: input {doc['meta']['model_input_hw']}, model {tm['model_wall_s']:.2f} s, "
                    f"peak {tm['peak_gpu_mem_mib']:.0f} MiB, prep {tm['prep_s']:.1f} s")
            except Exception as ex:
                with lock:
                    failures.append({"track_id": tid, "size": size, "error": repr(ex)[:300],
                                     "trace": traceback.format_exc()[-2000:]})
                    json.dump(failures, open(fpath, "w"), indent=1)
                    res[(tid, size)] = False
                log(f"FAIL {tid} {size}: {ex!r}")
                if "OutOfMemory" in repr(ex):
                    torch.cuda.empty_cache()

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(3)]
    for th in ths:
        th.start()
    batches = [tids[s:s + GD.BATCH] for s in range(0, len(tids), GD.BATCH)]
    written, t0 = set(), time.time()
    while len(written) < len(batches):
        for b, tb in enumerate(batches):
            if b in written:
                continue
            with lock:
                fin = all((t, s) in res for t in tb for s in SIZES)
            if fin:
                snapshot_logs()
                mem = [os.path.join(OUT, s, t, f) for t in tb for s in SIZES
                       for f in ("pred.json", "raw_outputs_slim.npz", "res_info.json")] \
                    + [os.path.join(STRIPS, f"{t}__{s}.jpg") for t in tb for s in SIZES] + logs()
                GD.write_tar(os.path.join(XF, f"batch_{b:03d}.tar.gz"), mem)
                written.add(b)
                log(f"batch {b:03d} written ({len(tb)} tracks) at {time.time() - t0:.0f} s")
        time.sleep(5)
    for th in ths:
        th.join()
    d = {"failures": len(failures), "calls_ok": sum(1 for v in res.values() if v), "calls": len(res),
         "stopped_early": stopped(), "batches_written": sorted(written), "wall_s": time.time() - t0}
    open(os.path.join(XF, "DONE_res"), "w").write(json.dumps(d))
    log(f"DONE {d}")


if __name__ == "__main__":
    main()
