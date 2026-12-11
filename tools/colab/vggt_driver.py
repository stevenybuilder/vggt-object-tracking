"""Runtime: VGGT on all 150 MuJoCo 4.1 scans x 4 input modes, using run_vggt.py's own VGGTModel and run_one
(no tracked code changed). Model loaded once, one untimed warm-up call (as run_vggt.main does). Batches of
10 scans; after each batch, a tar of every pred.json + a slim npz (raw outputs minus the full depth-confidence
maps, plus per-frame median depth confidence over object pixels) + the timing log goes to _xfer/vggt for
the Mac. Resumable: a (scan, mode) whose pred.json exists is skipped; a batch with a .sha256 is not re-tarred
unless new work was done in it."""
import os, sys
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
import argparse, hashlib, json, tarfile, time, traceback
import numpy as np
ROOT = "/content/vggt_run"
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "track"))
import run_vggt as RV  # noqa: E402
D = "sim/out/sweep_v1_mj41"
OUTR = "track/results_vggt"
MODES = ["raw", "object", "object_hand", "object_crop"]
XF = "_xfer/vggt"
BATCH = 10
WEIGHTS = "weights/VGGT-1B"
TIMINGS = os.path.join(XF, "timings.jsonl")


def ns(mode, out_root=None):
    return argparse.Namespace(scan_root=D, modes=MODES, fill="white", preprocess="crop", crop_size=518,
                              crop_fill=0.8, crop_zoom="scan", segmenter="sim", tracks=0, save_depth=False,
                              weights=WEIGHTS, device="cuda", dtype="auto", no_warmup=False,
                              out_root=out_root or os.path.join(OUTR, mode), tag=None, record_host=False,
                              dry_run=False, dry_noise_deg=1.0, dry_gauge_deg=5.0, dry_seed=0, dry_pos_noise_mm=0.0)


def out_dir(scan, mode):
    return os.path.join(OUTR, mode, scan, RV.default_tag(mode, "white", "crop"))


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


def main():
    import torch
    os.makedirs(XF, exist_ok=True)
    scans = json.load(open("_xfer/sim/plan_ids.json"))
    assert len(scans) == 150
    t0 = time.time()
    model = RV.VGGTModel(WEIGHTS, "cuda", "auto")
    print(f"[vggt] model loaded in {model.load_s:.1f} s: {model.info}", flush=True)
    json.dump(model.info, open(os.path.join(XF, "model_info.json"), "w"), indent=1)
    RV.run_one(os.path.join(D, scans[0]), "raw", ns("raw", os.path.join(OUTR, "_warmup")), model, True)
    print(f"[vggt] warm-up done ({time.time() - t0:.0f} s)", flush=True)
    failures = []
    for b in range(0, len(scans), BATCH):
        bi = b // BATCH
        tar = os.path.join(XF, f"vggt_batch_{bi:02d}.tar")
        did = False
        for sid in scans[b:b + BATCH]:
            for mode in MODES:
                od = out_dir(sid, mode)
                if os.path.exists(os.path.join(od, "pred.json")) and os.path.exists(os.path.join(od, "raw_outputs_slim.npz")):
                    continue
                did = True
                try:
                    pred, tm = RV.run_one(os.path.join(D, sid), mode, ns(mode), model, False)
                    slim(od)
                    meta = json.load(open(pred))["meta"]
                    rec = {"scan_id": sid, "mode": mode, "n_frames": json.load(open(pred))["n_frames"],
                           "model_wall_s": tm["model_wall_s"], "peak_gpu_mem_mib": tm["peak_gpu_mem_mib"],
                           "peak_gpu_reserved_mib": tm["peak_gpu_reserved_mib"], "prep_s": tm["prep_s"],
                           "total_s": tm["total_s"], "checks": meta["checks"],
                           "frame0_offset_deg": meta["frame0_extrinsic_offset_deg"]}
                    open(TIMINGS, "a").write(json.dumps(rec) + "\n")
                    print(f"[vggt] {sid} {mode}: {rec['n_frames']} fr, model {tm['model_wall_s']:.2f} s, peak "
                          f"{tm['peak_gpu_mem_mib']:.0f} MiB, total {tm['total_s']:.1f} s, loader diff "
                          f"{meta['checks']['preprocess_replica_max_abs_diff']:.2e}", flush=True)
                except torch.cuda.OutOfMemoryError as e:
                    torch.cuda.empty_cache()
                    failures.append({"scan_id": sid, "mode": mode, "error": "OOM", "detail": str(e)[:500]})
                    print(f"[vggt] OOM {sid} {mode}", flush=True)
                except Exception as e:
                    failures.append({"scan_id": sid, "mode": mode, "error": repr(e)[:300],
                                     "trace": traceback.format_exc()[-2000:]})
                    print(f"[vggt] FAIL {sid} {mode}: {e!r}", flush=True)
        json.dump(failures, open(os.path.join(XF, "failures.json"), "w"), indent=1)
        if did or not os.path.exists(tar + ".sha256"):
            with tarfile.open(tar + ".part", "w") as tf:
                for sid in scans[b:b + BATCH]:
                    for mode in MODES:
                        od = out_dir(sid, mode)
                        for fn in ("pred.json", "raw_outputs_slim.npz"):
                            if os.path.exists(os.path.join(od, fn)):
                                tf.add(os.path.join(od, fn), arcname=os.path.relpath(os.path.join(od, fn), OUTR))
                for fn in ("timings.jsonl", "failures.json", "model_info.json"):
                    if os.path.exists(os.path.join(XF, fn)):
                        tf.add(os.path.join(XF, fn), arcname=f"_runtime_logs/{fn}")
                if os.path.exists("_logs/vggt_driver.log"):
                    tf.add("_logs/vggt_driver.log", arcname="_runtime_logs/vggt_driver.log")
            os.replace(tar + ".part", tar)
            open(tar + ".sha256", "w").write(sha(tar))
        print(f"[vggt] batch {bi:02d} done ({time.time() - t0:.0f} s); failures so far {len(failures)}", flush=True)
    open(os.path.join(XF, "DONE"), "w").write(json.dumps({"failures": len(failures), "wall_s": time.time() - t0}))
    print(f"[vggt] DONE in {time.time() - t0:.0f} s, failures {len(failures)}", flush=True)


if __name__ == "__main__":
    main()
