"""Runtime (CPU): download HOT3D train_aria clips in listing order (anonymous, no token), convert each with
track/hot3d_to_scan.py into data/hot3d_scans, write hot3d/clip_rows/<clip>.json (every candidate object with its
selection result and check numbers), delete the tar. Resumable: a clip with a rows file is skipped.
The clip range comes from hot3d/convert_cfg.json {"start": 0, "end": N}, re-read between clips (raise "end"
to extend the run; a file hot3d/STOP_CONVERT stops it)."""
import json, multiprocessing as mp, os, sys, time, traceback, urllib.request
os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONUNBUFFERED="1")
ROOT = "/content/vggt_run"
H = f"{ROOT}/hot3d"
OUT = f"{ROOT}/data/hot3d_scans"
ROWS = f"{H}/clip_rows"
BASE = "https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/"
UA = {"User-Agent": "python-urllib"}
WORKERS = 4


def work(name):
    sys.path.insert(0, f"{ROOT}/track")
    clip = os.path.basename(name).split(".tar")[0]
    out = f"{ROWS}/{clip}.json"
    if os.path.exists(out):
        return clip, "skip", None
    tar = f"{H}/tars/{clip}.tar"
    t0 = time.time()
    try:
        if not os.path.exists(tar):
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(urllib.request.Request(BASE + name, headers=UA), timeout=300) as r, \
                            open(tar + ".part", "wb") as f:
                        while True:
                            b = r.read(1 << 22)
                            if not b:
                                break
                            f.write(b)
                    os.replace(tar + ".part", tar)
                    break
                except Exception as e:
                    print(f"[convert] {clip} download attempt {attempt} failed: {e!r}", flush=True)
                    time.sleep(10 * (attempt + 1))
        t_dl = time.time() - t0
        mb = os.path.getsize(tar) / 1e6
        import hot3d_to_scan as HS
        rows, info = HS.convert_clip(tar, OUT, f"{H}/object_models_eval", sheets=True, selftest=True)
        info.update({"download_s": t_dl, "convert_s": time.time() - t0 - t_dl, "tar_mb": mb})
        json.dump({"clip": clip, "listing_name": name, "info": info, "rows": rows}, open(out + ".part", "w"))
        os.replace(out + ".part", out)
        os.remove(tar)
        n_ok = sum(1 for r in rows if r.get("qualifies") and r.get("check_a_pass") and r.get("check_b_pass"))
        return clip, f"{len(rows)} objects, {n_ok} scans written, dl {t_dl:.1f} s, convert {info['convert_s']:.1f} s", None
    except Exception:
        return clip, "ERROR", traceback.format_exc()[-3000:]


def main():
    os.makedirs(ROWS, exist_ok=True)
    os.makedirs(f"{H}/tars", exist_ok=True)
    names = [x["path"] for x in json.load(open(f"{H}/meta/train_aria_listing.json")) if x["path"].endswith(".tar")]
    done_upto = 0
    t0 = time.time()
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        while True:
            cfg = json.load(open(f"{H}/convert_cfg.json"))
            end = min(cfg["end"], len(names))
            start = max(cfg.get("start", 0), done_upto)
            if os.path.exists(f"{H}/STOP_CONVERT") or start >= end:
                if os.path.exists(f"{H}/STOP_CONVERT") or cfg.get("final"):
                    break
                time.sleep(20)
                continue
            for clip, msg, err in pool.imap(work, names[start:end]):
                print(f"[convert] {time.strftime('%H:%M:%S')} {clip}: {msg}", flush=True)
                if err:
                    print(err, flush=True)
                    open(f"{H}/convert_errors.log", "a").write(f"{clip}\n{err}\n")
            done_upto = end
    print(f"[convert] stopped after {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
