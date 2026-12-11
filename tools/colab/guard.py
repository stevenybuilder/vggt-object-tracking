"""Runtime side: launch one job detached, with a heartbeat and resource limits, so a bad run stops itself
and is visible from the Mac within minutes.

  python3 guard.py --name NAME --deadline-min 90 [--min-disk-gb 15] [--min-ram-gb 3] [--root /content/vggt_run]
                   -- python3 driver.py args...

Starts the command in its own process group (log: ROOT/_logs/NAME.log), then every 30 s writes
ROOT/_hb.json (and appends ROOT/_hb.jsonl): time, free disk, available RAM, GPU memory, load, job state.
The job is killed (state STOPPED:<reason>) if free disk or available RAM falls under the limit or the
deadline passes. State is RUNNING, DONE (exit 0), DIED:<rc>, or STOPPED:<reason>. The guard keeps writing
the heartbeat for 10 minutes after the job ends so the Mac sees the final state. It never touches the
kernel or the runtime itself.
Launch it detached from a `colab exec`:  setsid nohup python3 guard.py ... > ROOT/_logs/guard_NAME.log 2>&1 &
"""
import argparse, json, os, shutil, signal, subprocess, sys, time


def ram_avail_gb():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable"):
                return int(ln.split()[1]) / 2**20
    except OSError:
        return None


def gpu_used_mib():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return float(r.stdout.split()[0])
    except Exception:
        return None


def main():
    a = sys.argv[1:]
    k = a.index("--")
    cmd = a[k + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--deadline-min", type=float, required=True)
    ap.add_argument("--min-disk-gb", type=float, default=15)
    ap.add_argument("--min-ram-gb", type=float, default=3)
    ap.add_argument("--root", default="/content/vggt_run")
    ap.add_argument("--every", type=float, default=30)
    o = ap.parse_args(a[:k])
    os.makedirs(f"{o.root}/_logs", exist_ok=True)
    hb, hbl = f"{o.root}/_hb.json", f"{o.root}/_hb.jsonl"
    t0 = time.time()
    log = open(f"{o.root}/_logs/{o.name}.log", "ab")
    job = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                           start_new_session=True, cwd=o.root)
    state, ended = "RUNNING", None
    while True:
        disk = shutil.disk_usage(o.root).free / 2**30
        ram = ram_avail_gb()
        rc = job.poll()
        if state == "RUNNING":
            reason = None
            if rc is not None:
                state = "DONE" if rc == 0 else f"DIED:{rc}"
            elif disk < o.min_disk_gb:
                reason = f"disk {disk:.1f} GB free < {o.min_disk_gb}"
            elif ram is not None and ram < o.min_ram_gb:
                reason = f"ram {ram:.1f} GB available < {o.min_ram_gb}"
            elif time.time() - t0 > o.deadline_min * 60:
                reason = f"deadline {o.deadline_min} min"
            if reason:
                try:
                    os.killpg(job.pid, signal.SIGTERM)
                    time.sleep(10)
                    os.killpg(job.pid, signal.SIGKILL)
                except OSError:  # group already gone
                    pass
                job.poll()
                state = "STOPPED:" + reason
            if state != "RUNNING":
                ended = time.time()
        rec = {"t": time.time(), "name": o.name, "state": state, "elapsed_min": round((time.time() - t0) / 60, 1),
               "disk_free_gb": round(disk, 1), "ram_avail_gb": None if ram is None else round(ram, 1),
               "gpu_used_mib": gpu_used_mib(), "load1": round(os.getloadavg()[0], 1)}
        tmp = hb + ".tmp"
        open(tmp, "w").write(json.dumps(rec))
        os.replace(tmp, hb)
        open(hbl, "a").write(json.dumps(rec) + "\n")
        if ended and time.time() - ended > 600:
            break
        time.sleep(o.every)


if __name__ == "__main__":
    main()
