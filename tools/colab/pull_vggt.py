"""Mac: poll the runtime for finished VGGT batch tars, pull each new/changed one (sha256 verified), extract into
track/results_vggt. Ends when the runtime driver wrote DONE and every batch is pulled."""
import fcntl, json, os, subprocess, sys, tarfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pull import pull, LOCK
S = sys.argv[1]
RX = "/content/vggt_run/_xfer/vggt"
DST = "/Users/stevenyang/Documents/vggt/track/results_vggt"
LX = os.path.join(DST, "_xfer")
os.makedirs(LX, exist_ok=True)


def remote_state():
    code = ("import os,json,glob;d=%r;r={os.path.basename(p)[:-7]:open(p).read().strip() for p in "
            "glob.glob(d+'/*.tar.sha256')};print('STATE'+json.dumps({'sha':r,'done':os.path.exists(d+'/DONE')}))" % RX)
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = subprocess.run(["colab", "exec", "--session", S, "--timeout", "2m", "-c", code], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("STATE"):
            return json.loads(ln[5:])
    print("[pull_vggt] state query failed:", r.stdout[-300:], r.stderr[-300:], flush=True)
    return None


while True:
    st = remote_state()
    if st is None:
        time.sleep(30)
        continue
    for name, h in sorted(st["sha"].items()):
        loc = os.path.join(LX, name)
        if os.path.exists(loc + ".ok") and open(loc + ".ok").read() == h:
            continue
        got = pull(S, f"{RX}/{name}", loc, sleep=0.05)
        if got != h:
            print(f"[pull_vggt] {name}: pulled sha {got[:12]} differs from listed {h[:12]} (re-tarred meanwhile); will re-pull",
                  flush=True)
        with tarfile.open(loc) as tf:
            tf.extractall(DST)
        open(loc + ".ok", "w").write(got)
        print(f"[pull_vggt] extracted {name} {time.strftime('%H:%M:%S')}", flush=True)
    if st["done"] and all(os.path.exists(os.path.join(LX, n) + ".ok") and open(os.path.join(LX, n) + ".ok").read() == h
                          for n, h in st["sha"].items()):
        print("[pull_vggt] ALL DONE", flush=True)
        break
    time.sleep(60)
