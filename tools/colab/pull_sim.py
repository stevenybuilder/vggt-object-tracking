"""Mac: pull every sim batch tar (+ the top-level tar) from the runtime, verify, extract to sim/out/sweep_v1_mj41."""
import concurrent.futures as cf, hashlib, os, subprocess, sys, tarfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pull import pull
S = sys.argv[1]
RX = "/content/vggt_run/_xfer/sim"
LX = "/Users/stevenyang/Documents/vggt/sim/out/_mj41_xfer"
DST = "/Users/stevenyang/Documents/vggt/sim/out/sweep_v1_mj41"
NB = 15


def remote_done():
    import fcntl
    from pull import LOCK
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = subprocess.run(["colab", "exec", "--session", S, "--timeout", "2m", "-c",
                        f"import os;print('DONEFLAG', os.path.exists('{RX}/DONE'))"], capture_output=True, text=True)
    return "DONEFLAG True" in r.stdout


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def get(name):
    loc = os.path.join(LX, name)
    if not os.path.exists(loc + ".ok"):
        h = pull(S, f"{RX}/{name}", loc, sleep=0.05)
        open(loc + ".ok", "w").write(h)
    with tarfile.open(loc) as tf:
        tf.extractall(DST)
    return name


while not remote_done():
    print("[pull_sim] waiting for the runtime sweep to finish", flush=True)
    time.sleep(30)
os.makedirs(DST, exist_ok=True)
names = [f"sim_batch_{i:02d}.tar" for i in range(NB)] + ["sim_top.tar"]
t0 = time.time()
with cf.ThreadPoolExecutor(1) as ex:
    for n in ex.map(get, names):
        print(f"[pull_sim] extracted {n} ({time.time() - t0:.0f} s)", flush=True)
print("[pull_sim] ALL DONE", flush=True)
