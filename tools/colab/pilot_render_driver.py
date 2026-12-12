"""Runtime (CPU work, EGL rendering): render the R1-pilot clips (sim/make_pilot.py, format sim/PILOT_FORMAT.md) in one
guarded job, one worker process per CPU core, each worker a shard i/N of the 1,100 clips.

  python3 tools/colab/pilot_render_driver.py [--dry]     # settings in _xfer/pilot_render/cfg.json:
                                                         #   {"deadline_epoch": T, "workers": N (default: CPU cores)}
Always launched through guard.py (see tools/colab/pilot_render_setup.py for the exact command).

Clips are batched 50 at a time in the generator's global order (train_0000..0999, then val_0000..0099). As soon as every
clip of a batch is finished, already on the Mac (_xfer/pilot_render/on_mac.json, written by pilot_render_pull.py), or
failed after its worker ended, the batch's new clips go into _xfer/pilot_render/batch_XXX.tar (+ .sha256), arcnames
relative to sim/out/pilot_v1. Workers skip finished clips and clips on the Mac, so a fresh runtime resumes from the Mac's
copy. No clip starts after deadline_epoch or once _xfer/pilot_render/STOP exists. DONE_pilot_render = summary."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import argparse, hashlib, json, subprocess, tarfile, time  # noqa: E401,E402

XF = os.path.join(ROOT, "_xfer", "pilot_render")
CFG = os.path.join(XF, "cfg.json")
ON_MAC = os.path.join(XF, "on_mac.json")
STOP = os.path.join(XF, "STOP")
LOGS = os.path.join(ROOT, "_logs")
BATCH = 50


def log(msg):
    print(f"[pilot_render {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def failed_ids(out):
    ids = set()
    for f in os.listdir(out):
        if f.startswith("_failures_"):
            ids |= {json.loads(l)["clip_id"] for l in open(os.path.join(out, f)) if l.strip()}
    return ids


def write_batch(b, ids, MP):
    tar = os.path.join(XF, f"batch_{b:03d}.tar")
    with tarfile.open(tar + ".part", "w") as tf:
        for cid in ids:
            sp = cid.rsplit("_", 1)[0]
            tf.add(os.path.join(MP.OUT, sp, cid), arcname=os.path.join(sp, cid))
        for p in [os.path.join(MP.OUT, f) for f in os.listdir(MP.OUT) if f.startswith("_failures_") or f == "_generator.json"] \
                + [os.path.join(LOGS, f) for f in os.listdir(LOGS) if f.startswith("pilot_render")] + [CFG]:
            if os.path.isfile(p):
                tf.add(p, arcname=os.path.join("_runtime", os.path.basename(p)))
    os.replace(tar + ".part", tar)
    open(tar + ".sha256", "w").write(sha(tar))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry", action="store_true", help="print the plan; start nothing")
    o = ap.parse_args()
    import make_pilot as MP
    clips = [MP.clip_id(*c) for c in MP.all_clips()]
    batches = [clips[s:s + BATCH] for s in range(0, len(clips), BATCH)]
    cfg = json.load(open(CFG)) if os.path.exists(CFG) else {"deadline_epoch": time.time() + 3 * 3600}
    nw = int(cfg.get("workers") or os.cpu_count() or 4)
    on_mac = set(json.load(open(ON_MAC))) if os.path.exists(ON_MAC) else set()
    written = {b for b in range(len(batches)) if os.path.exists(os.path.join(XF, f"batch_{b:03d}.tar.sha256"))}
    done = lambda cid: os.path.exists(os.path.join(MP.OUT, cid.rsplit("_", 1)[0], cid, "clip.json"))
    todo = [c for c in clips if c not in on_mac and not done(c)]
    log(f"{len(clips)} clips in {len(batches)} batches; on the Mac {len(on_mac)}; finished here {sum(map(done, clips))}; "
        f"to render {len(todo)}; workers {nw}; deadline in {(cfg['deadline_epoch'] - time.time()) / 60:.0f} min; "
        f"batches already written {sorted(written)}")
    if o.dry:
        for i in range(nw):
            print("worker", i, [sys.executable, os.path.join(ROOT, "sim", "make_pilot.py"), "render", "--shard", f"{i}/{nw}",
                                "--skip_file", ON_MAC, "--deadline_epoch", str(cfg["deadline_epoch"]), "--stop_file", STOP])
        print("clips per worker", [sum(1 for g, c in enumerate(clips) if g % nw == i and c in todo) for i in range(nw)])
        return
    os.makedirs(XF, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    env = dict(os.environ, MUJOCO_GL="egl", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONUNBUFFERED="1")
    procs = [subprocess.Popen([sys.executable, os.path.join(ROOT, "sim", "make_pilot.py"), "render", "--shard", f"{i}/{nw}",
                               "--skip_file", ON_MAC, "--deadline_epoch", str(cfg["deadline_epoch"]), "--stop_file", STOP],
                              stdout=open(os.path.join(LOGS, f"pilot_render_w{i:02d}.log"), "ab"),
                              stderr=subprocess.STDOUT, cwd=ROOT, env=env) for i in range(nw)]
    t0 = time.time()

    def flush(final):
        bad = failed_ids(MP.OUT)
        for b, ids in enumerate(batches):
            if b in written:
                continue
            new = [c for c in ids if c not in on_mac and done(c)]
            ready = all(c in on_mac or done(c) or (final and c in bad) for c in ids)
            if (ready or final) and new:
                write_batch(b, new, MP)
                log(f"batch {b:03d} written: {len(new)} clips at {(time.time() - t0) / 60:.1f} min")
            if ready or final:
                written.add(b)

    while any(p.poll() is None for p in procs):
        flush(False)
        time.sleep(20)
    flush(True)
    fin = sum(map(done, clips))
    summary = {"finished_here": fin, "on_mac": len(on_mac), "failed": sorted(failed_ids(MP.OUT)),
               "worker_rc": [p.returncode for p in procs], "stopped_early": fin + len(on_mac) < len(clips),
               "wall_min": (time.time() - t0) / 60, "workers": nw, "batches_written": sorted(written)}
    open(os.path.join(XF, "DONE_pilot_render"), "w").write(json.dumps(summary))
    log(f"DONE {summary}")


if __name__ == "__main__":
    main()
