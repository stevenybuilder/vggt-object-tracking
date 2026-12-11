"""Runtime (GPU): VGGT on the HOT3D scans in clip listing order, three input modes (raw, object, object_crop),
through run_vggt.py's own VGGTModel and run_one (no tracked code changed).

Two worker threads share one model behind a lock, so one call's CPU preparation (image loading, masking, the
re-aimed warp, writing inputs/, and VGGT's own loader, see LockedModel) overlaps the other call's GPU forward;
only one forward runs at a time, so the timed forward and its peak-memory reading are those of a single call. PNG files written by this process (only run_one's
inputs/, deleted after each call) are stored uncompressed (zlib level 0) instead of Pillow's default 6: lossless,
identical pixels; a 1408 px PNG otherwise costs ~1 s to write. (Pilot: level 1, loader inside the lock.) Per call: raw_outputs_slim.npz (as in the MuJoCo run), inputs/ deleted after the call.

Order and stopping: clips in listing order; a clip is used only after the converter wrote its rows file; every
scan of a clip is queued (raw, object, object_crop). hot3d/vggt_cfg.json (re-read before each track):
{"clip_end": N, "deadline_epoch": T, "threads": 2}; no new track starts after the deadline or past clip_end,
or once hot3d/STOP_VGGT exists. Resumable: a (track, mode) with pred.json + raw_outputs_slim.npz is skipped.
Every 10 finished tracks (a contiguous prefix in listing order) -> _xfer/hot3d/batch_XXX.tar.gz + .sha256 with
the preds, slim npz, the scans' gt.json / gyro.csv / gyro_world.csv / frame_times.csv, all clip rows files and
the logs (arcnames relative to the project root). DONE written at the end."""
import os, sys
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
import argparse, glob, hashlib, json, queue, shutil, tarfile, threading, time, traceback
import numpy as np
from PIL import Image
ROOT = "/content/vggt_run"
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "track"))
_orig_save = Image.Image.save


def _png_fast(self, fp, format=None, **params):
    if isinstance(fp, str) and fp.lower().endswith(".png"):
        params.setdefault("compress_level", 0)
    return _orig_save(self, fp, format, **params)


Image.Image.save = _png_fast
import run_vggt as RV  # noqa: E402
D = "data/hot3d_scans"
OUTR = "track/results_hot3d"
ROWS = "hot3d/clip_rows"
CFG = "hot3d/vggt_cfg.json"
MODES = ["raw", "object", "object_crop"]
XF = "_xfer/hot3d"
BATCH = 10
WEIGHTS = "weights/VGGT-1B"
TIMINGS = os.path.join(XF, "timings.jsonl")
LOGS = ["_logs/hot3d_vggt_driver.log", "_logs/hot3d_convert_driver.log"]


def ns(mode, out_root=None):
    return argparse.Namespace(scan_root=D, modes=MODES, fill="white", preprocess="crop", crop_size=518,
                              crop_fill=0.8, crop_zoom="scan", segmenter="sim", tracks=0, save_depth=False,
                              weights=WEIGHTS, device="cuda", dtype="auto", no_warmup=False,
                              out_root=out_root or os.path.join(OUTR, mode), tag=None, record_host=False,
                              dry_run=False, dry_noise_deg=1.0, dry_gauge_deg=5.0, dry_seed=0, dry_pos_noise_mm=0.0)


def out_dir(tid, mode):
    return os.path.join(OUTR, mode, tid, RV.default_tag(mode, "white", "crop"))


def done(tid, mode):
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


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class LockedModel:
    """One forward at a time. VGGT's own image loader (VGGTModel.load = load_and_preprocess_images, same
    arguments) runs before taking the lock; inside the lock VGGTModel.__call__ gets that result back from its
    `load` attribute, so the call itself is unchanged (including its replica-vs-loader check)."""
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


def cfg():
    return json.load(open(CFG))


def write_batch(bi, tids, failures):
    tar = os.path.join(XF, f"batch_{bi:03d}.tar.gz")
    json.dump(failures, open(os.path.join(XF, "failures.json"), "w"), indent=1)
    with tarfile.open(tar + ".part", "w:gz") as tf:
        for tid in tids:
            for mode in MODES:
                od = out_dir(tid, mode)
                for fn in ("pred.json", "raw_outputs_slim.npz"):
                    if os.path.exists(os.path.join(od, fn)):
                        tf.add(os.path.join(od, fn), arcname=os.path.join("track", "results_hot3d",
                                                                          os.path.relpath(od, OUTR), fn))
            for fn in ("gt.json", "gyro.csv", "gyro_world.csv", "frame_times.csv"):
                tf.add(os.path.join(D, tid, fn), arcname=os.path.join("data", "hot3d_scans", tid, fn))
        for p in sorted(glob.glob(os.path.join(ROWS, "*.json"))):
            tf.add(p, arcname=os.path.join("track", "results_hot3d", "_runtime_logs", "clip_rows", os.path.basename(p)))
        for p in [TIMINGS, os.path.join(XF, "failures.json"), os.path.join(XF, "model_info.json"),
                  os.path.join(XF, "tracks_done.json")] + LOGS:
            if os.path.exists(p):
                tf.add(p, arcname=os.path.join("track", "results_hot3d", "_runtime_logs", os.path.basename(p)))
    os.replace(tar + ".part", tar)
    open(tar + ".sha256", "w").write(sha(tar))


def main():
    import torch
    os.makedirs(XF, exist_ok=True)
    names = [os.path.basename(x["path"]).split(".tar")[0]
             for x in json.load(open("hot3d/meta/train_aria_listing.json")) if x["path"].endswith(".tar")]
    t0 = time.time()
    model = LockedModel(RV.VGGTModel(WEIGHTS, "cuda", "auto"))
    print(f"[h3v] model loaded in {model.m.load_s:.1f} s: {model.info}", flush=True)
    json.dump(model.info, open(os.path.join(XF, "model_info.json"), "w"), indent=1)
    failures = []
    if os.path.exists(os.path.join(XF, "failures.json")):
        failures = json.load(open(os.path.join(XF, "failures.json")))
    warmed = [False]
    jobs = queue.Queue()
    results = {}
    lock = threading.Lock()

    def worker():
        while True:
            item = jobs.get()
            if item is None:
                return
            tid, mode = item
            t_start = time.time()
            rec = None
            try:
                pred, tm = RV.run_one(os.path.join(D, tid), mode, ns(mode), model, False)
                od = out_dir(tid, mode)
                slim(od)
                shutil.rmtree(os.path.join(od, "inputs"), ignore_errors=True)
                doc = json.load(open(pred))
                meta = doc["meta"]
                rec = {"track_id": tid, "mode": mode, "n_frames": doc["n_frames"], "model_wall_s": tm["model_wall_s"],
                       "peak_gpu_mem_mib": tm["peak_gpu_mem_mib"], "peak_gpu_reserved_mib": tm["peak_gpu_reserved_mib"],
                       "prep_s": tm["prep_s"], "total_s": tm["total_s"], "checks": meta["checks"],
                       "frame0_offset_deg": meta["frame0_extrinsic_offset_deg"], "threads": cfg().get("threads", 2),
                       "end_epoch": time.time(), "start_epoch": t_start}
                with lock:
                    open(TIMINGS, "a").write(json.dumps(rec) + "\n")
                print(f"[h3v] {time.strftime('%H:%M:%S')} {tid} {mode}: {rec['n_frames']} fr, model "
                      f"{tm['model_wall_s']:.2f} s, peak {tm['peak_gpu_mem_mib']:.0f} MiB, total {tm['total_s']:.1f} s",
                      flush=True)
            except torch.cuda.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                with lock:
                    failures.append({"track_id": tid, "mode": mode, "error": "OOM", "detail": str(e)[:500]})
                print(f"[h3v] OOM {tid} {mode}", flush=True)
            except Exception as e:
                with lock:
                    failures.append({"track_id": tid, "mode": mode, "error": repr(e)[:300],
                                     "trace": traceback.format_exc()[-2000:]})
                print(f"[h3v] FAIL {tid} {mode}: {e!r}", flush=True)
            with lock:
                results[(tid, mode)] = rec is not None

    queued = []          # track ids in listing order
    st = {"batches": 0, "n_batched": 0}
    if os.path.exists(os.path.join(XF, "tracks_done.json")):
        st = json.load(open(os.path.join(XF, "tracks_done.json")))

    def flush(final=False):
        while st["n_batched"] < len(queued):
            lo = st["n_batched"]
            hi = min(lo + BATCH, len(queued))
            if hi - lo < BATCH and not final:
                return
            with lock:
                fin = all((t, m) in results for t in queued[lo:hi] for m in MODES)
            if not fin:
                return
            json.dump({"batches": st["batches"] + 1, "n_batched": hi, "tracks": queued[:hi]},
                      open(os.path.join(XF, "tracks_done.json"), "w"))
            write_batch(st["batches"], queued[lo:hi], failures)
            print(f"[h3v] batch {st['batches']:03d} written: tracks {lo}..{hi - 1} ({time.time() - t0:.0f} s)", flush=True)
            st["batches"] += 1
            st["n_batched"] = hi
    threads = []
    n_threads = cfg().get("threads", 2)
    ci = 0
    stopped_reason = None
    while True:
        c = cfg()
        if os.path.exists("hot3d/STOP_VGGT"):
            stopped_reason = "STOP file"
            break
        if time.time() > c["deadline_epoch"]:
            stopped_reason = "deadline"
            break
        if ci >= min(c["clip_end"], len(names)):
            stopped_reason = "clip_end"
            break
        rp = os.path.join(ROWS, names[ci] + ".json")
        if not os.path.exists(rp):
            time.sleep(10)
            continue
        rows = json.load(open(rp))["rows"]
        for r in rows:
            if not (r.get("qualifies") and r.get("check_a_pass") and r.get("check_b_pass")):
                continue
            tid = r["track_id"]
            if not warmed[0]:
                RV.run_one(os.path.join(D, tid), "raw", ns("raw", os.path.join(OUTR, "_warmup")), model, True)
                shutil.rmtree(os.path.join(OUTR, "_warmup"), ignore_errors=True)
                warmed[0] = True
                print(f"[h3v] warm-up done ({time.time() - t0:.0f} s)", flush=True)
                threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_threads)]
                for th in threads:
                    th.start()
            queued.append(tid)
            for mode in MODES:
                if done(tid, mode):
                    results[(tid, mode)] = True
                else:
                    jobs.put((tid, mode))
            # keep the queue short so the deadline is honoured
            while jobs.qsize() > 2 * len(MODES):
                time.sleep(2)
            flush()
        ci += 1
    print(f"[h3v] no new tracks ({stopped_reason}); finishing queued calls", flush=True)
    for _ in threads:
        jobs.put(None)
    for th in threads:
        th.join()
    flush(final=True)
    open(os.path.join(XF, "DONE"), "w").write(json.dumps({"failures": len(failures), "wall_s": time.time() - t0,
                                                          "tracks": len(queued), "clips_scanned": ci,
                                                          "stopped": stopped_reason}))
    print(f"[h3v] DONE in {time.time() - t0:.0f} s, tracks {len(queued)}, clips {ci}, failures {len(failures)}",
          flush=True)


if __name__ == "__main__":
    main()
