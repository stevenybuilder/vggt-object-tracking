"""Runtime (GPU): R1-pilot jobs, one per session, always started through guard.py (GOAL.md rules 1-8).

  python3 tools/colab/guard.py --name pilot_<job> --deadline-min 145 --root /content/vggt_run -- \
      python3 tools/colab/pilot_train_driver.py --job <job> --gpu A100
  python3 tools/colab/pilot_train_driver.py --job <job> --gpu A100 --dry-run      (Mac or runtime: print the plan only)

Jobs (each fits one session planned under 2.5 h; the driver's own deadline is session start + --budget-min, default
140 min, minus a 10 min margin before the last update):
  measure_a   50 updates of arm A, prints s/update, peak memory, projected 1,000-update time (measure.json)
  train_a     arm A to 1,000 updates (resumes from train/runs/arm_a/ckpt; stops cleanly at the deadline)
  cache_b     arm B token cache (resumable per clip), then 50 measured updates of arm B small and arm B full
  train_b     arm B small (head-trunk adapters) then arm B full (whole camera head), 1,000 updates each
  eval_stock / eval_a / eval_b   val + val_holes + HOT3D dev 336 + TUM dynamic (see train/evaluate.py); with --roll2d,
              then the 2D roll baseline on the run's HOT3D predictions (train/roll2d.py hot3d, CPU, needs OpenCV);
              eval_stock also writes the large-turn sim precondition (train/runs/stock/eval/sim_precondition.md: stock's
              per-turn-bin table on the val renders, path / max turn of all train + val clips), packed with eval.tar
Every new checkpoint (arm A: every 100 updates, about 14 MB) is packed with the training log into
_xfer/pilot/<run>/step_XXXXXX.tar + .sha256 as soon as it is written, for tools/colab/pilot_pull.py on the Mac.
Arm B small: every checkpoint (about 5 MB). Arm B full: its 2.6 GB checkpoint is packed only at the end. Cache shards
are packed per 100 clips.
Resume on a fresh session: upload the Mac's latest tar (pilot_pull.py push) to _xfer/pilot/resume/<run>/ before
starting; the driver checks its sha256 and unpacks it into train/runs/<run>/ckpt.
No new work after the deadline or once _xfer/pilot/STOP exists. Writes _xfer/pilot/<job>.DONE at the end.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
XF = os.path.join(ROOT, "_xfer", "pilot")
PY = sys.executable
JOBS = {
    "measure_a": [("train", "arm_a.json", "arm_a_measure", ["--measure", "50"])],
    "train_a": [("train", "arm_a.json", "arm_a", [])],
    "cache_b": [("cache", "arm_b_full.json", "arm_b_full", []),
                ("train", "arm_b_small.json", "arm_b_small_measure", ["--measure", "50"]),
                ("train", "arm_b_full.json", "arm_b_full_measure", ["--measure", "50"])],
    "train_b": [("train", "arm_b_small.json", "arm_b_small", []), ("train", "arm_b_full.json", "arm_b_full", [])],
    "eval_stock": [("eval", "stock", "stock", ["--what", "val,val_holes,trackhead,hot3d,tum"])],  # + baseline E0b
    "eval_a": [("eval", "A", "arm_a", [])],
    "eval_b": [("eval", "B", "arm_b_small", []), ("eval", "B", "arm_b_full", [])],
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack(run, name, files):
    d = os.path.join(XF, run)
    os.makedirs(d, exist_ok=True)
    tp = os.path.join(d, name + ".tar")
    with tarfile.open(tp + ".tmp", "w") as t:
        for f in files:
            if os.path.exists(f):
                t.add(f, arcname=os.path.relpath(f, ROOT))
    os.replace(tp + ".tmp", tp)
    open(tp + ".sha256", "w").write(sha(tp) + "\n")
    print(f"packed {tp}", flush=True)


def restore(run):
    """Unpack the newest uploaded checkpoint tar for this run (sha256-checked) unless a newer one is already here."""
    tars = sorted(glob.glob(os.path.join(XF, "resume", run, "step_*.tar")))
    if not tars:
        return
    tp = tars[-1]
    want = open(tp + ".sha256").read().split()[0] if os.path.exists(tp + ".sha256") else None
    assert want is None or sha(tp) == want, f"sha256 mismatch on {tp}"
    have = sorted(glob.glob(os.path.join(ROOT, "train", "runs", run, "ckpt", "step_*.pt")))
    if have and os.path.basename(have[-1])[:-3] >= os.path.basename(tp)[:-4]:
        return
    with tarfile.open(tp) as t:
        t.extractall(ROOT)
    print(f"restored {tp}", flush=True)


def watch_ckpts(run, stop, pack_every_ckpt=True):
    seen = set()
    d = os.path.join(ROOT, "train", "runs", run)
    while True:
        for p in sorted(glob.glob(os.path.join(d, "ckpt", "step_*.pt"))):
            if p not in seen:
                seen.add(p)
                time.sleep(2)  # written atomically (tmp + rename); the log is flushed per update
                if pack_every_ckpt:
                    pack(run, os.path.basename(p)[:-3], [p, os.path.join(d, "train_log.jsonl"),
                                                        os.path.join(d, "config.json")])
        if stop.is_set():
            return seen
        time.sleep(15)


def watch_cache(cache_dir, stop, every=100):
    packed = set()
    while True:
        done = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
        new = [p for p in done if p not in packed]
        if len(new) >= every or (stop.is_set() and new):
            pack("cache", f"shard_{len(packed):05d}", new)
            packed.update(new)
        if stop.is_set():
            return
        time.sleep(30)


def run_step(kind, cfg_or_arm, run, extra, deadline, dry, roll2d=False):
    stopf = os.path.join(XF, "STOP")
    cfgp = os.path.join(ROOT, "train", "configs", cfg_or_arm)
    r2d = None
    if kind == "train":
        cmd = [PY, "train/train.py", "--config", cfgp, "--out", f"train/runs/{run}", "--deadline_epoch", str(deadline)]
    elif kind == "cache":
        cmd = [PY, "train/cache_tokens.py", "--config", cfgp, "--deadline_epoch", str(deadline)]
    else:
        ck = sorted(glob.glob(os.path.join(ROOT, "train", "runs", run, "ckpt", "step_*.pt")))
        cmd = [PY, "train/evaluate.py", "--model", cfg_or_arm, "--out", f"train/runs/{run}/eval",
               "--what", "val,val_holes,hot3d,tum"]
        cmd += ["--ckpt", ck[-1] if ck else f"train/runs/{run}/ckpt/<latest>"] if cfg_or_arm != "stock" else []
        r2d = [PY, "train/roll2d.py", "hot3d", "--run_eval", f"train/runs/{run}/eval"] if roll2d else None
    cmd += extra
    print(("DRY RUN: " if dry else "") + " ".join(cmd), flush=True)
    if r2d:
        print(("DRY RUN: " if dry else "then: ") + " ".join(r2d), flush=True)
    if dry or os.path.exists(stopf) or time.time() > deadline:
        return 0
    if kind == "train" and "--measure" not in extra:
        restore(run)
    stop = threading.Event()
    th = None
    if kind == "train" and "--measure" not in extra:
        th = threading.Thread(target=watch_ckpts, args=(run, stop, run != "arm_b_full"), daemon=True)
    elif kind == "cache":
        cfg = json.load(open(cfgp))
        th = threading.Thread(target=watch_cache, args=(os.path.join(ROOT, cfg["cache_dir"]), stop), daemon=True)
    if th:
        th.start()
    rc = subprocess.call(cmd, cwd=ROOT)
    stop.set()
    if th:
        th.join(timeout=600)
    d = os.path.join(ROOT, "train", "runs", run)
    if kind == "train" and "--measure" in extra:
        pack(run, "measure", [os.path.join(d, "measure.json"), os.path.join(d, "measure_log.jsonl")])
    if kind == "train" and run == "arm_b_full" and "--measure" not in extra:
        ck = sorted(glob.glob(os.path.join(d, "ckpt", "step_*.pt")))
        if ck:
            pack(run, os.path.basename(ck[-1])[:-3], [ck[-1], os.path.join(d, "train_log.jsonl"),
                                                    os.path.join(d, "config.json")])
    if r2d and rc == 0 and not os.path.exists(stopf) and time.time() < deadline:
        if subprocess.call([PY, "-c", "import cv2; cv2.SIFT_create()"]) != 0:
            subprocess.call([PY, "-m", "pip", "install", "-q", "opencv-python-headless<4.12"])
        rc = subprocess.call(r2d, cwd=ROOT)
    if kind == "eval":
        files = [p for p in glob.glob(os.path.join(d, "eval", "**", "*"), recursive=True) if os.path.isfile(p)]
        pack(run, "eval", files)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=sorted(JOBS))
    ap.add_argument("--gpu", required=True, help="GPU type the session was started with, e.g. A100")
    ap.add_argument("--budget-min", type=float, default=140, help="session plan; GOAL.md rule 8 caps it at 150")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--roll2d", action="store_true", help="eval jobs: also run the 2D roll baseline (train/roll2d.py)")
    a = ap.parse_args()
    assert a.budget_min <= 150, "sessions are planned under 2.5 h (GOAL.md rule 8)"
    t0 = time.time()
    deadline = t0 + (a.budget_min - 10) * 60
    plan = {"job": a.job, "gpu": a.gpu, "start": t0, "deadline_epoch": deadline,
            "steps": [s[:3] for s in JOBS[a.job]]}
    if not a.dry_run:
        os.makedirs(XF, exist_ok=True)
        import torch
        name = torch.cuda.get_device_name(0)
        assert a.gpu.lower() in name.lower(), f"asked for {a.gpu}, runtime has {name}"
        plan["device_name"] = name
        json.dump(plan, open(os.path.join(XF, f"{a.job}.plan.json"), "w"), indent=1)
    print(json.dumps(plan, indent=1), flush=True)
    rcs = [run_step(*s, deadline=deadline, dry=a.dry_run, roll2d=a.roll2d) for s in JOBS[a.job]]
    if not a.dry_run:
        open(os.path.join(XF, f"{a.job}.DONE"), "w").write(json.dumps({"rc": rcs, "end": time.time()}) + "\n")
    sys.exit(max(rcs) if rcs else 0)


if __name__ == "__main__":
    main()
