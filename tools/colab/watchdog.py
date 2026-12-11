"""Mac side: watch a guarded job on a Colab runtime and EXIT as soon as something is wrong or it is done,
so whoever started the watchdog is told within minutes instead of finding a dead runtime an hour later.

  python3 watchdog.py <session> [--every 180] [--max-miss 3] [--hours 6] [--root /content/vggt_run]

Each cycle reads ROOT/_hb.json (written by guard.py) through one short `colab exec` under the shared lock
and appends a line to tools/colab/_watchdog.log. Exit codes:
  0 job DONE | 2 FROZEN (kernel unreachable for max-miss cycles in a row) | 3 STALE (heartbeat older than
  3 minutes: the guard or the machine is wedged) | 4 job STOPPED or DIED | 5 watchdog's own time limit.
It never stops or releases the runtime; that is a decision for the user.
"""
import argparse, fcntl, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, ".colab.lock")
LOG = os.path.join(HERE, "_watchdog.log")


def et():
    os.environ["TZ"] = "America/New_York"
    time.tzset()
    return time.strftime("%H:%M:%S ET")


def say(msg):
    line = f"[watchdog {et()}] {msg}"
    print(line, flush=True)
    open(LOG, "a").write(line + "\n")


def read_hb(session, root):
    code = ("import time;print('HB'+open(%r).read());print('NOW%%f'%%time.time())" % f"{root}/_hb.json")
    with open(LOCK, "a") as lk:
        t0 = time.time()
        while True:  # wait up to 5 minutes for the lock; a puller may be mid-transfer
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() - t0 > 300:
                    return None, "lock held > 5 min by another colab exec"
                time.sleep(5)
        try:
            r = subprocess.run(["colab", "exec", "--session", session, "--timeout", "1m", "-c", code],
                               capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return None, "colab exec did not return in 120 s"
    hb = now = None
    for ln in r.stdout.splitlines():
        if ln.startswith("HB{"):
            hb = json.loads(ln[2:])
        elif ln.startswith("NOW"):
            now = float(ln[3:])
    if hb is None or now is None:
        return None, (r.stdout + r.stderr).strip().splitlines()[-1][:200] if (r.stdout + r.stderr).strip() else "no output"
    hb["age_s"] = round(now - hb["t"])
    return hb, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--every", type=float, default=180)
    ap.add_argument("--max-miss", type=int, default=3)
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--root", default="/content/vggt_run")
    o = ap.parse_args()
    t0, miss = time.time(), 0
    say(f"watching {o.session}, every {o.every:.0f} s, alert after {o.max_miss} misses")
    while True:
        hb, err = read_hb(o.session, o.root)
        if hb is None:
            miss += 1
            say(f"miss {miss}/{o.max_miss}: {err}")
            if miss >= o.max_miss:
                say(f"ALERT FROZEN: runtime {o.session} has not answered {miss} checks in a row. Not released.")
                return 2
        else:
            miss = 0
            say(f"{hb['name']} {hb['state']} {hb['elapsed_min']} min | disk {hb['disk_free_gb']} GB free | "
                f"ram {hb['ram_avail_gb']} GB | gpu {hb['gpu_used_mib']} MiB | load {hb['load1']} | hb age {hb['age_s']} s")
            if hb["state"] == "DONE":
                say("DONE: job finished cleanly.")
                return 0
            if hb["state"] != "RUNNING":
                say(f"ALERT {hb['state']}: job is no longer running.")
                return 4
            if hb["age_s"] > 180:
                say(f"ALERT STALE: heartbeat is {hb['age_s']} s old; the guard or the machine is wedged.")
                return 3
        if time.time() - t0 > o.hours * 3600:
            say(f"ALERT TIME LIMIT: watchdog ran {o.hours} h; job still not done.")
            return 5
        time.sleep(o.every)


if __name__ == "__main__":
    sys.exit(main())
