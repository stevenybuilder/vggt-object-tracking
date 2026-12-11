"""Mac: poll the runtime for finished HOT3D batch tars (_xfer/hot3d/*.tar.gz), pull each new or changed one
(sha256 verified, via pull.py), extract into the project root (arcnames are project-relative:
track/results_hot3d/..., data/hot3d_scans/...). Ends when the runtime wrote DONE and every listed tar is pulled.
  python3 pull_hot3d.py <session> [remote_dir]"""
import fcntl, json, os, subprocess, sys, tarfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pull import pull, LOCK
S = sys.argv[1]
RX = sys.argv[2] if len(sys.argv) > 2 else "/content/vggt_run/_xfer/hot3d"
P = "/Users/stevenyang/Documents/vggt"
LX = os.path.join(P, "track", "results_hot3d", "_xfer")
os.makedirs(LX, exist_ok=True)


def remote_state():
    code = ("import os,json,glob;d=%r;r={os.path.basename(p)[:-7]:open(p).read().strip() for p in "
            "glob.glob(d+'/*.sha256')};print('STATE'+json.dumps({'sha':r,'done':os.path.exists(d+'/DONE')}))" % RX)
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = subprocess.run(["colab", "exec", "--session", S, "--timeout", "2m", "-c", code], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("STATE"):
            return json.loads(ln[5:])
    print("[pull_hot3d] state query failed:", r.stdout[-300:], r.stderr[-300:], flush=True)
    return None


def ok(name, h):
    loc = os.path.join(LX, name)
    return os.path.exists(loc + ".ok") and open(loc + ".ok").read() == h


while True:
    st = remote_state()
    if st is None:
        time.sleep(30)
        continue
    for name, h in sorted(st["sha"].items()):
        if ok(name, h):
            continue
        loc = os.path.join(LX, name)
        got = pull(S, f"{RX}/{name}", loc, sleep=0.05)
        if got != h:
            print(f"[pull_hot3d] {name}: pulled sha {got[:12]} differs from listed {h[:12]} (re-tarred); will re-pull",
                  flush=True)
        with tarfile.open(loc) as tf:
            tf.extractall(P, filter="data")
        open(loc + ".ok", "w").write(got)
        print(f"[pull_hot3d] extracted {name} {time.strftime('%H:%M:%S')}", flush=True)
    if st["done"] and all(ok(n, h) for n, h in st["sha"].items()):
        print("[pull_hot3d] ALL DONE", flush=True)
        break
    time.sleep(60)
