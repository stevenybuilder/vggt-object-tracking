"""Mac side: pull finished G0 batches (sha256 checked against the runtime's .sha256 file) and unpack them at the
project root; repeat until the runtime's DONE_<clip_end> marker exists and every written batch is on the Mac.

  python3 g0_pull.py <session> <clip_end> [--every 120] [--once]

Pulled tars are kept in track/results_g0/_xfer/ (pulled.json lists them with their sha256). Also writes
_xfer/g0/skip_batches.json content for a fresh runtime (track/results_g0/_xfer/skip_batches.json)."""
import json, os, subprocess, sys, tarfile, time

HERE = "/Users/stevenyang/Documents/vggt/tools/colab"
P = "/Users/stevenyang/Documents/vggt"
X = os.path.join(P, "track", "results_g0", "_xfer")
sys.path.insert(0, HERE)
import pull as PL  # noqa: E402


def remote_state(s, clip_end):
    code = ("import glob,os,json;os.chdir('/content/vggt_run/_xfer/g0');"
            "print('STATE'+json.dumps({'sha':{f[:-7]:open(f).read().strip() for f in sorted(glob.glob('batch_*.tar.gz.sha256'))},"
            f"'done':os.path.exists('DONE_{clip_end}')}}))")
    r = subprocess.run([sys.executable, f"{HERE}/rexec.py", s, "-c", code], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("STATE"):
            return json.loads(ln[5:])
    return None


def safe_extract(tar):
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                raise SystemExit(f"unsafe member {m.name} in {tar}")
        tf.extractall(P)
        return len(tf.getmembers())


def main():
    a = sys.argv[1:]
    s, clip_end = a[0], int(a[1])
    every = float(a[a.index("--every") + 1]) if "--every" in a else 120
    once = "--once" in a
    os.makedirs(X, exist_ok=True)
    pj = os.path.join(X, "pulled.json")
    pulled = json.load(open(pj)) if os.path.exists(pj) else {}
    while True:
        st = remote_state(s, clip_end)
        if st is None:
            print(f"[g0_pull {time.strftime('%H:%M:%S')}] state query failed", flush=True)
        else:
            for name, want in st["sha"].items():
                if pulled.get(name) == want:
                    continue
                local = os.path.join(X, name)
                got = PL.pull(s, f"/content/vggt_run/_xfer/g0/{name}", local)
                if got != want:
                    print(f"[g0_pull] {name}: sha {got} != runtime file {want}; will retry", flush=True)
                    continue
                n = safe_extract(local)
                pulled[name] = want
                json.dump(pulled, open(pj, "w"), indent=1)
                json.dump(sorted(int(k.split("_")[1].split(".")[0]) for k in pulled),
                          open(os.path.join(X, "skip_batches.json"), "w"))
                print(f"[g0_pull {time.strftime('%H:%M:%S')}] {name} OK ({n} members)", flush=True)
            if st["done"] and all(pulled.get(k) == v for k, v in st["sha"].items()):
                print(f"[g0_pull {time.strftime('%H:%M:%S')}] DONE_{clip_end} on runtime and all {len(st['sha'])} batches pulled", flush=True)
                return 0
        if once:
            return 0
        time.sleep(every)


if __name__ == "__main__":
    sys.exit(main())
