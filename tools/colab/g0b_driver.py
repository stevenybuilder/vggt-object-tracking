"""Runtime: G0b arm 4 - stock VGGT-1B on the 83 HOT3D dev tracks' re-aimed crops with the true in-plane rotation
(roll) removed. Settings in _xfer/g0b/cfg.json: {"stage": "prep"|"gpu", "deadline_epoch": T}.
Input: track/results_g0b/roll_removed/_plan/angles.json (made on the Mac by track/results_g0b/_scripts/plan_angles.py:
per track a_k, the stored virtual cameras V_k and intrinsics K_v of the dev crop run, truth T_cam_obj, stored preds).

stage prep (CPU): download the dev clips (track/results_hot3d/selection.csv, status used) anonymously and convert them
  with track/hot3d_to_scan.py convert_clip exactly as tools/colab/hot3d_convert_driver.py did (sheets, self-test,
  train_aria) into data/hot3d_scans. Then per track: truth vs the Mac copy, V and K_v recomputed by inputs.plan_reaim
  from the masks vs the stored ones, share of object-mask pixels that fall outside the crop with V and with
  V' = Rz(a) V; a contact sheet (before / after) of the 3 sheet tracks rendered by inputs.prepare_frame.
  -> _xfer/g0b/prep.tar.gz (+ .sha256), DONE_prep.
stage gpu: (1) plumbing: the 3 sheet tracks with a_k = 0 (V' = stored V) -> track/results_g0b/plumbing/<track>/;
  median angle to the stored crop predictions must be < 1 deg, else the job stops before the full run.
  -> _xfer/g0b/plumb.tar.gz. (2) the 83 tracks with V'_k = Rz(a_k) V_k -> track/results_g0b/roll_removed/<track>/
  {pred.json, raw_outputs_slim.npz, angles.json}; 6-frame strip of the exact model inputs in roll_removed/_strips/.
  Batches of 10 tracks -> _xfer/g0b/batch_XXX.tar.gz as each finishes; DONE_gpu.
The images come from run_vggt.run_one in object_crop mode (white fill, crop 518, fill 0.8, zoom scan, bf16, 50
frames); the only change is inputs.plan_reaim returning (Rz(a_k) V_k, K_v) from the plan, so prepare_frame renders
each crop with ONE resampling and run_one maps the prediction back with V': R_pred_k = V'_k^T E'_k V'_0.
No new call after deadline_epoch or once _xfer/g0b/STOP exists. Resumable (finished calls are skipped)."""
import os, sys
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
import argparse, csv, glob, hashlib, json, multiprocessing as mp, queue, shutil, tarfile, threading, time, traceback
import urllib.request
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "track"))
_orig_save = Image.Image.save


def _png_fast(self, fp, format=None, **params):
    """run_one's inputs/*.png stored uncompressed (lossless, same pixels), as in e0_driver.py."""
    if isinstance(fp, str) and fp.lower().endswith(".png") and os.sep + "inputs" + os.sep in fp:
        params.setdefault("compress_level", 0)
    return _orig_save(self, fp, format, **params)


Image.Image.save = _png_fast
D = "data/hot3d_scans"
G = "track/results_g0b"
RR = os.path.join(G, "roll_removed")
PL = os.path.join(G, "plumbing")
RT = os.path.join(G, "_runtime")
ROWS = os.path.join(RT, "clip_rows")
STRIPS = os.path.join(RR, "_strips")
PLAN = os.path.join(RR, "_plan", "angles.json")
XF = "_xfer/g0b"
CFG = os.path.join(XF, "cfg.json")
TARS = "hot3d_dev/tars"
MODELS = "hot3d_test/object_models_eval"  # fetched by e0_setup.py (same HOT3D object_models_eval)
WEIGHTS = "weights/VGGT-1B"
BASE = "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/"
UA = {"User-Agent": "python-urllib"}
MODE, CROP = "object_crop", 518
STRIP_FRAMES = [0, 10, 20, 30, 40, 49]
BATCH = 10
TL = threading.local()


def log(msg):
    print(f"[g0b {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def write_tar(path, members):
    with tarfile.open(path + ".part", "w:gz") as tf:
        for p in members:
            if os.path.exists(p):
                tf.add(p)
    os.replace(path + ".part", path)
    open(path + ".sha256", "w").write(sha(path))


def logs():
    return [p for p in [os.path.join(RT, f) for f in ("timings.jsonl", "failures.json", "model_info.json",
                                                       "convert_log.jsonl", "prep_checks.json", "plumbing_check.json")]
            + sorted(glob.glob(os.path.join(RT, "logs", "*.log")))]


def snapshot_logs():
    os.makedirs(os.path.join(RT, "logs"), exist_ok=True)
    for p in glob.glob("_logs/g0b_*.log") + glob.glob("_logs/guard_g0b_*.log"):
        shutil.copy(p, os.path.join(RT, "logs", os.path.basename(p)))


# ------------------------------------------------------------------ prep: conversion (pool workers)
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
        rows, info = HS.convert_clip(tar, D, MODELS, sheets=True, selftest=True)
        info.update({"download_s": t_dl, "convert_s": time.time() - t0 - t_dl, "tar_mb": mb})
        doc = {"clip": clip, "info": info, "rows": rows}
        json.dump(doc, open(out + ".part", "w"))
        os.replace(out + ".part", out)
        os.remove(tar)
        return clip, doc, None
    except Exception:
        return clip, None, traceback.format_exc()[-3000:]


def track_check(args):
    """Truth vs the Mac copy; V, K_v recomputed from the masks vs stored; mask pixels outside the crop."""
    tid, spec = args
    import common as C
    import inputs as I
    try:
        gt = C.load_gt(os.path.join(D, tid))
        F = gt["frames"]
        K = np.array(gt["intrinsics"]["K"], float)
        T = np.array([f["T_cam_obj"] for f in F], float)
        dT = float(np.abs(T - np.array(spec["T_cam_obj_ref"], float)).max())
        masks = [np.asarray(Image.open(os.path.join(D, tid, f["mask"]))) == 2 for f in F]
        Vs, Kvs, notes = I.plan_reaim(K, masks, CROP, 0.8, "scan")
        V, Kv, a = np.array(spec["V_stored"]), np.array(spec["Kv_stored"]), np.array(spec["a_rad"])
        dV, dK = float(np.abs(np.array(Vs) - V).max()), float(np.abs(np.array(Kvs) - Kv).max())
        out_b, out_a = [], []
        for k, m in enumerate(masks):
            ys, xs = np.nonzero(m)
            pts = np.stack([xs + 0.5, ys + 0.5, np.ones(len(xs))])
            for VV, acc in ((V[k], out_b), (Rz(a[k]) @ V[k], out_a)):
                q = Kv[k] @ VV @ np.linalg.inv(K) @ pts
                u, v = q[0] / q[2], q[1] / q[2]
                ins = (q[2] > 0) & (u >= 0) & (u < CROP) & (v >= 0) & (v < CROP)
                acc.append(float(1 - ins.mean()) if len(xs) else 0.0)
        return tid, {"truth_max_abs_diff": dT, "V_recomputed_max_abs_diff": dV, "Kv_recomputed_max_abs_diff": dK,
                     "mask_out_share_before_max": max(out_b), "mask_out_share_after_max": max(out_a),
                     "frames_cut_before": int(sum(x > 0 for x in out_b)), "frames_cut_after": int(sum(x > 0 for x in out_a)),
                     "mask_out_share_after_mean": float(np.mean(out_a)), "empty_mask_frames": int(sum(not m.any() for m in masks))}
    except Exception:
        return tid, {"error": traceback.format_exc()[-2000:]}


def contact_sheet(plan, tids):
    import common as C
    import inputs as I
    Tz = 160
    im = Image.new("RGB", (len(STRIP_FRAMES) * Tz, len(tids) * 2 * (Tz + 14) + 16), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((3, 2), "re-aimed crop as rendered for VGGT: rows = before (stored V) / after (V' = Rz(a) V, true roll removed)",
           fill=(0, 0, 0))
    y = 16
    for tid in tids:
        sp = plan[tid]
        gt = C.load_gt(os.path.join(D, tid))
        F = gt["frames"]
        K = np.array(gt["intrinsics"]["K"], float)
        V, Kv, a = np.array(sp["V_stored"]), np.array(sp["Kv_stored"]), np.array(sp["a_rad"])
        seg = I.SimMaskSegmenter(os.path.join(D, tid), F)
        for lab in ("before", "after"):
            d.text((3, y), f"{tid} {lab}", fill=(0, 0, 0))
            for j, k in enumerate(STRIP_FRAMES):
                rgb = np.asarray(Image.open(os.path.join(D, tid, F[k]["rgb"])).convert("RGB"))
                VV = V[k] if lab == "before" else Rz(a[k]) @ V[k]
                img = I.prepare_frame(rgb, seg(k), K, MODE, "white", VV, Kv[k], CROP)[0]
                im.paste(Image.fromarray(img).resize((Tz, Tz)), (j * Tz, y + 14))
                d.rectangle([j * Tz, y + 14, j * Tz + Tz - 1, y + 14 + Tz - 1], outline=(150, 150, 150))
                d.text((j * Tz + 4, y + Tz), f"k={k} a={np.degrees(a[k]) if lab == 'after' else 0:.0f}", fill=(0, 0, 160))
            y += Tz + 14
    p = os.path.join(G, "_checks_runtime", "contact_sheet_roll_removed.jpg")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    im.save(p, quality=90)
    return p


def prep(c0, P):
    for d in (ROWS, TARS, os.path.join(G, "_checks_runtime")):
        os.makedirs(d, exist_ok=True)
    sel = [r for r in csv.DictReader(open("track/results_hot3d/selection.csv")) if r["status"] == "used"]
    clips = sorted({r["clip"] for r in sel})
    log(f"prep: {len(clips)} clips, {len(P['tracks'])} tracks")
    t0 = time.time()
    with mp.get_context("spawn").Pool(6) as pool:
        for clip, doc, err in pool.imap(convert, clips):
            if err:
                log(f"CONVERT ERROR {clip}\n{err}")
                continue
            info = doc["info"]
            open(os.path.join(RT, "convert_log.jsonl"), "a").write(json.dumps(
                {"clip": clip, "n_objects": len(doc["rows"]), "download_s": info.get("download_s"),
                 "convert_s": info.get("convert_s"), "tar_mb": info.get("tar_mb"), "t": time.time()}) + "\n")
            log(f"converted {clip} ({time.time() - t0:.0f} s)")
    log(f"conversion done in {time.time() - t0:.0f} s; checking tracks")
    with mp.get_context("spawn").Pool(8) as pool:
        res = dict(pool.imap_unordered(track_check, [(t, P["plan"][t]) for t in P["tracks"]]))
    sheet = contact_sheet(P["plan"], P["sheet_tracks"])
    ok = [t for t in P["tracks"] if "error" not in res[t]]
    agg = {"tracks_checked": len(ok), "errors": [t for t in P["tracks"] if "error" in res[t]],
           "truth_max_abs_diff": max(res[t]["truth_max_abs_diff"] for t in ok),
           "V_recomputed_max_abs_diff": max(res[t]["V_recomputed_max_abs_diff"] for t in ok),
           "Kv_recomputed_max_abs_diff": max(res[t]["Kv_recomputed_max_abs_diff"] for t in ok),
           "tracks_cut_before": sum(res[t]["frames_cut_before"] > 0 for t in ok),
           "tracks_cut_after": sum(res[t]["frames_cut_after"] > 0 for t in ok),
           "frames_cut_before": sum(res[t]["frames_cut_before"] for t in ok),
           "frames_cut_after": sum(res[t]["frames_cut_after"] for t in ok),
           "mask_out_share_after_max": max(res[t]["mask_out_share_after_max"] for t in ok),
           "prep_wall_s": time.time() - t0}
    json.dump({"summary": agg, "per_track": res}, open(os.path.join(RT, "prep_checks.json"), "w"), indent=1)
    log(f"prep checks: {agg}")
    snapshot_logs()
    write_tar(os.path.join(XF, "prep.tar.gz"), [sheet] + glob.glob(os.path.join(ROWS, "*.json")) + logs())
    open(os.path.join(XF, "DONE_prep"), "w").write(json.dumps(agg))
    log("DONE prep")


# ------------------------------------------------------------------ gpu
def ns(out_root):
    return argparse.Namespace(scan_root=D, modes=[MODE], fill="white", preprocess="crop", crop_size=CROP,
                              crop_fill=0.8, crop_zoom="scan", segmenter="sim", tracks=0, save_depth=False,
                              weights=WEIGHTS, device="cuda", dtype="auto", no_warmup=False, out_root=out_root, tag=None,
                              record_host=False, dry_run=False, dry_noise_deg=1.0, dry_gauge_deg=5.0, dry_seed=0,
                              dry_pos_noise_mm=0.0)


def install_override():
    """inputs.plan_reaim -> (Rz(a_k) V_k, K_v) from the plan for the track this thread is running; the recomputed
    V, K_v are compared with the stored ones and the differences kept."""
    import inputs as I
    orig = I.plan_reaim

    def plan_reaim(K, masks, crop_size=CROP, fill_frac=0.8, zoom="scan"):
        Vs, Kvs, notes = orig(K, masks, crop_size, fill_frac, zoom)
        sp, a = TL.spec, TL.a
        V, Kv = np.array(sp["V_stored"]), np.array(sp["Kv_stored"])
        TL.diff = {"V_recomputed_max_abs_diff": float(np.abs(np.array(Vs) - V).max()),
                   "Kv_recomputed_max_abs_diff": float(np.abs(np.array(Kvs) - Kv).max())}
        return [Rz(a[k]) @ V[k] for k in range(len(V))], [Kv[k].copy() for k in range(len(Kv))], notes

    I.plan_reaim = plan_reaim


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


def strip(odir, tid, label):
    Tz = 224
    im = Image.new("RGB", (len(STRIP_FRAMES) * Tz, Tz + 16), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((3, 2), f"{tid} {label}: model inputs, frames {STRIP_FRAMES}", fill=(0, 0, 0))
    for j, k in enumerate(STRIP_FRAMES):
        p = os.path.join(odir, "inputs", f"{k:03d}.png")
        if os.path.exists(p):
            im.paste(Image.open(p).convert("RGB").resize((Tz, Tz)), (j * Tz, 16))
    os.makedirs(STRIPS, exist_ok=True)
    im.save(os.path.join(STRIPS, f"{tid}__{label}.jpg"), quality=85)


def final_dir(root, tid):
    return os.path.join(root, tid)


def call_done(root, tid):
    return all(os.path.exists(os.path.join(root, tid, f)) for f in ("pred.json", "raw_outputs_slim.npz", "angles.json"))


class LockedModel:
    """One forward at a time; VGGT's own loader runs before the lock (as in e0_driver.py)."""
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


def run_track(model, tid, spec, root, zero, arm):
    import common as C
    import run_vggt as RV
    TL.spec, TL.a = spec, np.zeros(len(spec["a_rad"])) if zero else np.array(spec["a_rad"])
    TL.diff = None
    pred, tm = RV.run_one(os.path.join(D, tid), MODE, ns(root), model, False)
    tagdir = os.path.dirname(pred)
    strip(tagdir, tid, "plumbing_a0" if zero else "roll_removed")
    slim(tagdir)
    shutil.rmtree(os.path.join(tagdir, "inputs"), ignore_errors=True)
    doc = json.load(open(pred))
    doc["settings"]["g0b_arm"] = arm
    doc["settings_hash"] = C.settings_hash(doc["settings"])
    fd = final_dir(root, tid)
    json.dump(doc, open(os.path.join(fd, "pred.json"), "w"), indent=1)
    os.replace(os.path.join(tagdir, "raw_outputs_slim.npz"), os.path.join(fd, "raw_outputs_slim.npz"))
    os.remove(pred)
    os.rmdir(tagdir)
    json.dump({"track_id": tid, "a_rad": TL.a.tolist(), "a_deg": np.degrees(TL.a).tolist(),
               "phi_deg_true_roll_in_stored_crop": spec["phi_deg"], "definition": "V'_k = Rz(a_k) V_k, a_0 = 0, "
               "Rz(a) = [[cos a, -sin a, 0], [sin a, cos a, 0], [0, 0, 1]]; a_k = -phi_k",
               "checks": TL.diff}, open(os.path.join(fd, "angles.json"), "w"), indent=1)
    return doc, tm


def gpu(c0, P):
    import torch
    import run_vggt as RV
    for d in (XF, RT, STRIPS):
        os.makedirs(d, exist_ok=True)
    install_override()
    fpath = os.path.join(RT, "failures.json")
    failures = json.load(open(fpath)) if os.path.exists(fpath) else []
    lock = threading.Lock()
    model = LockedModel(RV.VGGTModel(WEIGHTS, "cuda", "auto"))
    json.dump(model.info, open(os.path.join(RT, "model_info.json"), "w"), indent=1)
    log(f"model loaded in {model.m.load_s:.1f} s: {model.info}")
    plan, tids, sheet_t = P["plan"], P["tracks"], P["sheet_tracks"]
    # warm-up (untimed, discarded)
    TL.spec, TL.a = plan[sheet_t[0]], np.zeros(len(plan[sheet_t[0]]["a_rad"]))
    RV.run_one(os.path.join(D, sheet_t[0]), MODE, ns(os.path.join(G, "_warmup")), model, True)
    shutil.rmtree(os.path.join(G, "_warmup"), ignore_errors=True)
    log("warm-up done")

    def stopped():
        return time.time() > json.load(open(CFG))["deadline_epoch"] or os.path.exists(os.path.join(XF, "STOP"))

    def run_list(items):
        """items: (tid, root, zero, arm); two threads, one forward at a time. Returns {tid: ok}."""
        q, res = queue.Queue(), {}
        for it in items:
            q.put(it)

        def worker():
            while True:
                try:
                    tid, root, zero, arm = q.get_nowait()
                except queue.Empty:
                    return
                if call_done(root, tid):
                    with lock:
                        res[(root, tid)] = True
                    continue
                if stopped():
                    with lock:
                        res[(root, tid)] = False
                    continue
                ts = time.time()
                try:
                    doc, tm = run_track(model, tid, plan[tid], root, zero, arm)
                    rec = {"track_id": tid, "arm": arm, "n_frames": doc["n_frames"], "model_wall_s": tm["model_wall_s"],
                           "peak_gpu_mem_mib": tm["peak_gpu_mem_mib"], "prep_s": tm["prep_s"], "total_s": tm["total_s"],
                           "checks": doc["meta"]["checks"], "frame0_offset_deg": doc["meta"]["frame0_extrinsic_offset_deg"],
                           "start_epoch": ts, "end_epoch": time.time()}
                    with lock:
                        open(os.path.join(RT, "timings.jsonl"), "a").write(json.dumps(rec) + "\n")
                        res[(root, tid)] = True
                    log(f"{tid} {arm}: model {tm['model_wall_s']:.2f} s, prep {tm['prep_s']:.1f} s")
                except Exception as ex:
                    with lock:
                        failures.append({"track_id": tid, "arm": arm, "error": repr(ex)[:300],
                                         "trace": traceback.format_exc()[-2000:]})
                        json.dump(failures, open(fpath, "w"), indent=1)
                        res[(root, tid)] = False
                    log(f"FAIL {tid} {arm}: {ex!r}")
                    if "OutOfMemory" in repr(ex):
                        torch.cuda.empty_cache()
        ths = [threading.Thread(target=worker, daemon=True) for _ in range(2)]
        for th in ths:
            th.start()
        return ths, res

    # (1) plumbing check
    ths, res = run_list([(t, PL, True, "plumbing: a_k = 0 (stored V)") for t in sheet_t])
    for th in ths:
        th.join()
    import common as C
    diffs, per = [], {}
    for t in sheet_t:
        pj = os.path.join(PL, t, "pred.json")
        if not os.path.exists(pj):
            continue
        R = np.array([f["R_rel_cam"] for f in json.load(open(pj))["frames"]], float)
        S = np.array(plan[t]["stored_R_rel_cam_pred"], float)
        dd = [float(C.angle_between_deg(R[k], S[k])) for k in range(1, len(R))]
        per[t] = {"median_deg": float(np.median(dd)), "max_deg": float(np.max(dd)), "p90_deg": float(np.percentile(dd, 90))}
        diffs += dd
    pc = {"tracks": len(per), "frames": len(diffs), "median_deg": float(np.median(diffs)) if diffs else None,
          "p90_deg": float(np.percentile(diffs, 90)) if diffs else None, "max_deg": float(np.max(diffs)) if diffs else None,
          "per_track": per, "pass": bool(diffs) and len(per) == 3 and float(np.median(diffs)) < 1.0}
    json.dump(pc, open(os.path.join(RT, "plumbing_check.json"), "w"), indent=1)
    log(f"plumbing check: {pc}")
    snapshot_logs()
    write_tar(os.path.join(XF, "plumb.tar.gz"), [p for t in sheet_t for p in
                                                 [os.path.join(PL, t, f) for f in ("pred.json", "raw_outputs_slim.npz", "angles.json")]
                                                 + [os.path.join(STRIPS, f"{t}__plumbing_a0.jpg")]] + logs())
    if not pc["pass"]:
        open(os.path.join(XF, "DONE_gpu"), "w").write(json.dumps({"stopped": "plumbing check failed", **pc}))
        raise SystemExit("plumbing check failed: no full run")
    # (2) the 83 tracks, batches of 10, each tarred as soon as its calls are finished
    batches = [tids[s:s + BATCH] for s in range(0, len(tids), BATCH)]
    ths, res = run_list([(t, RR, False, "true roll removed (V' = Rz(a_k) V_k)") for t in tids])
    written = set()
    t0 = time.time()
    while True:
        for b, tb in enumerate(batches):
            if b in written:
                continue
            with lock:
                fin = all((RR, t) in res for t in tb)
            if fin:
                snapshot_logs()
                mem = [p for t in tb for p in [os.path.join(RR, t, f) for f in ("pred.json", "raw_outputs_slim.npz", "angles.json")]
                       + [os.path.join(STRIPS, f"{t}__roll_removed.jpg")]] + logs()
                write_tar(os.path.join(XF, f"batch_{b:03d}.tar.gz"), mem)
                written.add(b)
                log(f"batch {b:03d} written ({len(tb)} tracks) at {time.time() - t0:.0f} s")
        if len(written) == len(batches):
            break
        time.sleep(5)
    for th in ths:
        th.join()
    done = {"failures": len(failures), "tracks_ok": sum(1 for t in tids if res.get((RR, t))), "stopped_early": stopped(),
            "batches_written": sorted(written), "wall_s": time.time() - t0}
    open(os.path.join(XF, "DONE_gpu"), "w").write(json.dumps(done))
    log(f"DONE {done}")


def main():
    os.makedirs(RT, exist_ok=True)
    c0 = json.load(open(CFG))
    P = json.load(open(PLAN))
    log(f"stage {c0['stage']}, deadline in {(c0['deadline_epoch'] - time.time()) / 60:.0f} min")
    prep(c0, P) if c0["stage"] == "prep" else gpu(c0, P)


if __name__ == "__main__":
    main()
