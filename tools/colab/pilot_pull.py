"""Mac side for pilot_train_driver.py: pull every packed tar (checkpoints, logs, measure, eval, cache shards) as it
appears, check it against the runtime's sha256 sidecar, unpack it into the project; or push the latest checkpoint
back to a fresh session so the job resumes from what is on the Mac (GOAL.md rules 4-5).

  python3 tools/colab/pilot_pull.py pull <session> [--loop 120] [--skip-cache]
  python3 tools/colab/pilot_pull.py push <session> <run>          (run = arm_a | arm_b_small | arm_b_full)
  python3 tools/colab/pilot_pull.py pull <session> --dry-run      (list only)
Local copies: train/_pulled/<run>/<name>.tar (+ .sha256). One colab exec at a time (pull.py / rexec.py lock).
"""
import argparse
import glob
import hashlib
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOCAL = os.path.join(ROOT, "train", "_pulled")
REMOTE = "/content/vggt_run/_xfer/pilot"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def remote_list(session):
    code = (f"import glob,os\nfor p in sorted(glob.glob('{REMOTE}/*/*.tar')):\n"
            f"    s=p+'.sha256'\n    print('TAR', os.path.relpath(p,'{REMOTE}'), open(s).read().split()[0] if os.path.exists(s) else '-')")
    r = subprocess.run([sys.executable, os.path.join(HERE, "rexec.py"), session, "-c", code], capture_output=True, text=True)
    return [ln.split()[1:] for ln in r.stdout.splitlines() if ln.startswith("TAR ")]


def pull_once(session, skip_cache, dry):
    got = 0
    for rel, want in remote_list(session):
        if "/resume/" in "/" + rel or (skip_cache and rel.startswith("cache/")):
            continue
        lp = os.path.join(LOCAL, rel)
        if os.path.exists(lp) and os.path.exists(lp + ".sha256") and open(lp + ".sha256").read().split()[0] == want:
            continue
        print(("would pull " if dry else "pull ") + rel, flush=True)
        if dry:
            continue
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(HERE, "pull.py"), session, f"{REMOTE}/{rel}", lp], check=True)
        have = sha(lp)
        if have != want:
            print(f"SHA MISMATCH {rel}: {have} != {want}; deleted, will retry", flush=True)
            os.remove(lp)
            continue
        open(lp + ".sha256", "w").write(have + "\n")
        with tarfile.open(lp) as t:
            t.extractall(ROOT)
        got += 1
    return got


def push(session, run):
    tars = sorted(glob.glob(os.path.join(LOCAL, run, "step_*.tar")))
    assert tars, f"no pulled checkpoint for {run} in {LOCAL}"
    tp = tars[-1]
    assert sha(tp) == open(tp + ".sha256").read().split()[0], f"local sha256 mismatch on {tp}"
    for src in (tp, tp + ".sha256"):
        dst = f"{REMOTE}/resume/{run}/{os.path.basename(src)}"
        subprocess.run([sys.executable, os.path.join(HERE, "rexec.py"), session, "-c",
                        f"import os; os.makedirs('{REMOTE}/resume/{run}', exist_ok=True)"], check=True)
        subprocess.run(["colab", "upload", "--session", session, src, dst], check=True)
    print(f"pushed {tp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pull", "push"])
    ap.add_argument("session")
    ap.add_argument("run", nargs="?")
    ap.add_argument("--loop", type=float, default=0, help="seconds between passes (0 = once)")
    ap.add_argument("--skip-cache", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "push":
        return push(a.session, a.run)
    while True:
        n = pull_once(a.session, a.skip_cache, a.dry_run)
        print(f"{time.strftime('%H:%M:%S')} pulled {n}", flush=True)
        if not a.loop:
            break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
