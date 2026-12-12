"""Runtime (GPU): E0 - stock VGGT-1B (no training) on the frozen HOT3D test split
(track/results_hot3d_test/split.json, test.clip_ids in order).

  python3 tools/colab/e0_driver.py      # settings in _xfer/e0/cfg.json:
        {"run": "smoke"|"full", "deadline_epoch": T, "max_tracks": null|N, "skip_batches": [...]}

Conversion (CPU pool, 4 workers, clips in split order): download train_aria/<clip>.tar anonymously, convert with
track/hot3d_to_scan.py convert_clip at its defaults (sheets and undistortion self-test on) into
data/hot3d_scans_test, write track/results_hot3d_test/_runtime_logs/clip_rows/<clip>.json, delete the tar.
VGGT (main process): every track that passes selection and both converter checks, modes raw / object (white fill) /
object_crop (re-aimed crop), run_vggt.py's own VGGTModel and run_one, bf16, 50 frames; two threads share one
model behind a lock, so only one forward runs at a time (as in hot3d_vggt_driver.py). Per call: pred.json +
raw_outputs_slim.npz, a 6-frame strip of the exact model inputs (data/hot3d_scans_test/_sheets/<track>__<mode>.jpg),
inputs/ and raw_outputs.npz deleted.
Batches: batch b = test clips [10b, 10b+10). When all its clips are converted and all its calls are finished ->
_xfer/e0/batch_XXX.tar.gz + .sha256 (arcnames = project-relative paths): rows files, gt.json and frame_times.csv,
contact sheet and input strips per track, pred.json + slim npz per call, timings, failures, logs.
Smoke run (max_tracks N): converts clips in order until N tracks are found, runs them, writes batch_smoke.tar.gz.
Resumable: converted clips (rows file) and finished calls are skipped; batches in skip_batches (already on the
Mac) are skipped entirely. No new call starts after deadline_epoch or once _xfer/e0/STOP exists."""
import os, sys
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
import argparse, glob, hashlib, json, multiprocessing as mp, queue, shutil, tarfile, threading, time, traceback
import urllib.request
import numpy as np

from PIL import Image

ROOT = "/content/vggt_run"
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "track"))
_orig_save = Image.Image.save


def _png_fast(self, fp, format=None, **params):
    """run_one's inputs/*.png stored uncompressed (lossless, same pixels), as in hot3d_vggt_driver.py."""
    if isinstance(fp, str) and fp.lower().endswith(".png") and os.sep + "inputs" + os.sep in fp:
        params.setdefault("compress_level", 0)
    return _orig_save(self, fp, format, **params)


Image.Image.save = _png_fast
SPLIT = "track/results_hot3d_test/split.json"
D = "data/hot3d_scans_test"
SHEETS = os.path.join(D, "_sheets")
OUTR = "track/results_hot3d_test"
LOGD = os.path.join(OUTR, "_runtime_logs")
ROWS = os.path.join(LOGD, "clip_rows")
XF = "_xfer/e0"
CFG = os.path.join(XF, "cfg.json")
TARS = "hot3d_test/tars"
MODELS = "hot3d_test/object_models_eval"
MODES = ["raw", "object", "object_crop"]
WEIGHTS = "weights/VGGT-1B"
BASE = "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/"
UA = {"User-Agent": "python-urllib"}
BATCH_CLIPS = 10
STRIP_FRAMES = [0, 10, 20, 30, 40, 49]


def log(msg):
    print(f"[e0 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cfg():
    return json.load(open(CFG))


def ok_row(r):
    return bool(r.get("qualifies") and r.get("check_a_pass") and r.get("check_b_pass"))


# ------------------------------------------------------------------ conversion (pool workers)
def convert(clip):
    import hot3d_to_scan as HS
    out = os.path.join(ROWS, clip + ".json")
    if os.path.exists(out):
        return clip, json.load(open(out)), None
    tar = os.path.join(TARS, clip + ".tar")
    t0 = time.time()
    try:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(BASE + clip + ".tar", headers=UA), timeout=300) as r, \
                        open(tar + ".part", "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                os.replace(tar + ".part", tar)
                break
            except Exception as e:
                print(f"[convert] {clip} download attempt {attempt} failed: {e!r}", flush=True)
                time.sleep(10 * (attempt + 1))
        t_dl = time.time() - t0
        mb = os.path.getsize(tar) / 1e6
        rows, info = HS.convert_clip(tar, D, MODELS, sheets=True, selftest=True, split="train_aria")
        info.update({"download_s": t_dl, "convert_s": time.time() - t0 - t_dl, "tar_mb": mb})
        doc = {"clip": clip, "info": info, "rows": rows}
        json.dump(doc, open(out + ".part", "w"))
        os.replace(out + ".part", out)
        os.remove(tar)
        return clip, doc, None
    except Exception:
        return clip, None, traceback.format_exc()[-3000:]


# ------------------------------------------------------------------ VGGT
def ns(mode, out_root=None):
    return argparse.Namespace(scan_root=D, modes=MODES, fill="white", preprocess="crop", crop_size=518,
                              crop_fill=0.8, crop_zoom="scan", segmenter="sim", tracks=0, save_depth=False,
                              weights=WEIGHTS, device="cuda", dtype="auto", no_warmup=False,
                              out_root=out_root or os.path.join(OUTR, mode), tag=None, record_host=False,
                              dry_run=False, dry_noise_deg=1.0, dry_gauge_deg=5.0, dry_seed=0, dry_pos_noise_mm=0.0)


def out_dir(tid, mode):
    import run_vggt as RV
    return os.path.join(OUTR, mode, tid, RV.default_tag(mode, "white", "crop"))


def call_done(tid, mode):
    od = out_dir(tid, mode)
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


def input_strip(odir, tid, mode):
    """The exact images handed to VGGT's loader (inputs/NNN.png), 6 frames, 224 px each."""
    from PIL import Image, ImageDraw
    T = 224
    im = Image.new("RGB", (len(STRIP_FRAMES) * T, T + 16), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((3, 2), f"{tid} {mode}: model inputs, frames {STRIP_FRAMES}", fill=(0, 0, 0))
    for j, k in enumerate(STRIP_FRAMES):
        p = os.path.join(odir, "inputs", f"{k:03d}.png")
        if os.path.exists(p):
            im.paste(Image.open(p).convert("RGB").resize((T, T)), (j * T, 16))
    os.makedirs(SHEETS, exist_ok=True)
    im.save(os.path.join(SHEETS, f"{tid}__{mode}.jpg"), quality=85)


class LockedModel:
    """One forward at a time; VGGT's own loader runs before the lock (as in hot3d_vggt_driver.py)."""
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


def write_tar(path, clips, tracks):
    with tarfile.open(path + ".part", "w:gz") as tf:
        for c in clips:
            p = os.path.join(ROWS, c + ".json")
            if os.path.exists(p):
                tf.add(p)
        for tid in tracks:
            for fn in ("gt.json", "frame_times.csv"):
                tf.add(os.path.join(D, tid, fn))
            for p in [os.path.join(SHEETS, f"{tid}.jpg")] + [os.path.join(SHEETS, f"{tid}__{m}.jpg") for m in MODES]:
                if os.path.exists(p):
                    tf.add(p)
            for m in MODES:
                od = out_dir(tid, m)
                for fn in ("pred.json", "raw_outputs_slim.npz"):
                    if os.path.exists(os.path.join(od, fn)):
                        tf.add(os.path.join(od, fn))
        for p in [os.path.join(LOGD, f) for f in ("timings.jsonl", "failures.json", "model_info.json", "convert_log.jsonl")] \
                + [CFG] + sorted(glob.glob("_logs/e0_*.log")):
            if os.path.exists(p):
                tf.add(p, arcname=os.path.join(LOGD, os.path.basename(p)))
    os.replace(path + ".part", path)
    open(path + ".sha256", "w").write(sha(path))


def main():
    import torch
    import run_vggt as RV
    for d in (XF, ROWS, TARS, SHEETS):
        os.makedirs(d, exist_ok=True)
    c0 = cfg()
    run, max_tracks = c0["run"], c0.get("max_tracks")
    clips = [f"clip-{c:06d}" for c in json.load(open(SPLIT))["test"]["clip_ids"]]
    batches = [clips[s:s + BATCH_CLIPS] for s in range(0, len(clips), BATCH_CLIPS)]
    skip = set(c0.get("skip_batches", []))
    todo = [c for b, cs in enumerate(batches) if b not in skip for c in cs]
    log(f"run {run}: {len(todo)} of {len(clips)} clips to do; skipped batches {sorted(skip)}; max_tracks {max_tracks}; "
        f"deadline in {(c0['deadline_epoch'] - time.time()) / 60:.0f} min")
    t0 = time.time()
    fpath = os.path.join(LOGD, "failures.json")
    failures = json.load(open(fpath)) if os.path.exists(fpath) else []
    flock = threading.Lock()
    model = LockedModel(RV.VGGTModel(WEIGHTS, "cuda", "auto"))
    json.dump(model.info, open(os.path.join(LOGD, "model_info.json"), "w"), indent=1)
    log(f"model loaded in {model.m.load_s:.1f} s: {model.info}")
    jobs, results = queue.Queue(), {}
    stop = threading.Event()

    def worker():
        while True:
            item = jobs.get()
            if item is None:
                return
            tid, mode = item
            cc = cfg()
            if time.time() > cc["deadline_epoch"] or os.path.exists(os.path.join(XF, "STOP")):
                stop.set()
                with flock:
                    results[(tid, mode)] = False
                continue
            ts = time.time()
            ok = False
            try:
                pred, tm = RV.run_one(os.path.join(D, tid), mode, ns(mode), model, False)
                od = out_dir(tid, mode)
                input_strip(od, tid, mode)
                slim(od)
                shutil.rmtree(os.path.join(od, "inputs"), ignore_errors=True)
                meta = json.load(open(pred))["meta"]
                rec = {"track_id": tid, "mode": mode, "n_frames": json.load(open(pred))["n_frames"],
                       "model_wall_s": tm["model_wall_s"], "peak_gpu_mem_mib": tm["peak_gpu_mem_mib"],
                       "peak_gpu_reserved_mib": tm["peak_gpu_reserved_mib"], "prep_s": tm["prep_s"],
                       "total_s": tm["total_s"], "checks": meta["checks"],
                       "frame0_offset_deg": meta["frame0_extrinsic_offset_deg"], "start_epoch": ts,
                       "end_epoch": time.time()}
                with flock:
                    open(os.path.join(LOGD, "timings.jsonl"), "a").write(json.dumps(rec) + "\n")
                log(f"{tid} {mode}: {rec['n_frames']} fr, model {tm['model_wall_s']:.2f} s, prep {tm['prep_s']:.1f} s, "
                    f"peak {tm['peak_gpu_mem_mib']:.0f} MiB")
                ok = True
            except torch.cuda.OutOfMemoryError as ex:
                torch.cuda.empty_cache()
                with flock:
                    failures.append({"track_id": tid, "mode": mode, "error": "OOM", "detail": str(ex)[:400]})
                log(f"OOM {tid} {mode}")
            except Exception as ex:
                with flock:
                    failures.append({"track_id": tid, "mode": mode, "error": repr(ex)[:300],
                                     "trace": traceback.format_exc()[-2000:]})
                log(f"FAIL {tid} {mode}: {ex!r}")
            with flock:
                results[(tid, mode)] = ok
                json.dump(failures, open(fpath, "w"), indent=1)

    threads, warmed = [], False
    converted, tracks_of = set(), {}
    written = {b for b in range(len(batches)) if os.path.exists(os.path.join(XF, f"batch_{b:03d}.tar.gz.sha256"))}
    n_tracks = 0

    def flush():
        if run != "full":
            return
        for b, cs in enumerate(batches):
            if b in skip or b in written or not all(c in converted for c in cs):
                continue
            tr = [t for c in cs for t in tracks_of[c]]
            with flock:
                fin = all((t, m) in results for t in tr for m in MODES)
            if fin:
                write_tar(os.path.join(XF, f"batch_{b:03d}.tar.gz"), cs, tr)
                written.add(b)
                log(f"batch {b:03d} written ({len(cs)} clips, {len(tr)} tracks) at {time.time() - t0:.0f} s")

    ctx = mp.get_context("spawn")
    with ctx.Pool(4) as pool:
        for clip, doc, err in pool.imap(convert, todo):
            if err:
                log(f"CONVERT ERROR {clip}\n{err}")
                with flock:
                    failures.append({"clip": clip, "error": "convert", "trace": err})
                    json.dump(failures, open(fpath, "w"), indent=1)
                converted.add(clip)
                tracks_of[clip] = []
                continue
            tr = [r["track_id"] for r in doc["rows"] if ok_row(r)]
            if max_tracks is not None:
                tr = tr[:max(0, max_tracks - n_tracks)]
            tracks_of[clip] = tr
            converted.add(clip)
            n_tracks += len(tr)
            info = doc["info"]
            with flock:
                open(os.path.join(LOGD, "convert_log.jsonl"), "a").write(json.dumps(
                    {"clip": clip, "n_objects": len(doc["rows"]), "n_tracks": len(tr), "download_s": info.get("download_s"),
                     "convert_s": info.get("convert_s"), "tar_mb": info.get("tar_mb"), "t": time.time()}) + "\n")
            log(f"converted {clip}: {len(doc['rows'])} objects, {len(tr)} tracks (total {n_tracks})")
            if tr and not warmed:
                w = ns("raw", os.path.join(OUTR, "_warmup"))
                RV.run_one(os.path.join(D, tr[0]), "raw", w, model, True)
                shutil.rmtree(os.path.join(OUTR, "_warmup"), ignore_errors=True)
                warmed = True
                log("warm-up done")
                threads = [threading.Thread(target=worker, daemon=True) for _ in range(2)]
                for th in threads:
                    th.start()
            for t in tr:
                for m in MODES:
                    if call_done(t, m):
                        with flock:
                            results[(t, m)] = True
                    else:
                        jobs.put((t, m))
            flush()
            if max_tracks is not None and n_tracks >= max_tracks:
                pool.terminate()
                break
    log(f"conversion finished ({len(converted)} clips, {n_tracks} tracks); waiting for VGGT calls")
    want = n_tracks * len(MODES)
    while True:
        with flock:
            n_done = len(results)
        if n_done >= want:
            break
        flush()
        time.sleep(5)
    for _ in threads:
        jobs.put(None)
    for th in threads:
        th.join()
    flush()
    if run != "full":
        done_clips = [c for c in todo if c in converted]
        write_tar(os.path.join(XF, f"batch_{run}.tar.gz"), done_clips, [t for c in done_clips for t in tracks_of[c]])
        log(f"batch_{run} written")
    done = {"failures": len(failures), "wall_s": time.time() - t0, "clips_converted": len(converted),
            "tracks": n_tracks, "stopped_early": stop.is_set(), "batches_written": sorted(written)}
    open(os.path.join(XF, f"DONE_{run}"), "w").write(json.dumps(done))
    log(f"DONE {done}")


if __name__ == "__main__":
    main()
