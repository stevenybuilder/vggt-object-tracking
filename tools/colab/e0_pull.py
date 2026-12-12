"""Mac side: pull finished E0 batches (sha256 checked against the runtime's .sha256 file) and unpack them at the
project root; repeat until the runtime's DONE_<run> marker exists and every written batch is on the Mac.

  python3 e0_pull.py <session> <run> [--every 120] [--once]

Pulled tars are kept in track/results_hot3d_test/_xfer/ (pulled.json lists them with their sha256);
skip_batches.json there lists the numbered batches already on the Mac (cfg "skip_batches" for a fresh runtime).
Only members under data/hot3d_scans_test/ or track/results_hot3d_test/ are accepted."""
import json, os, subprocess, sys, tarfile, time

HERE = "/Users/stevenyang/Documents/vggt/tools/colab"
P = "/Users/stevenyang/Documents/vggt"
X = os.path.join(P, "track", "results_hot3d_test", "_xfer")
RX = "/content/vggt_run/_xfer/e0"
ALLOWED = ("data/hot3d_scans_test/", "track/results_hot3d_test/")
sys.path.insert(0, HERE)
import pull as PL  # noqa: E402


def remote_state(s, run):
    code = (f"import glob,os,json;os.chdir({RX!r});"
            "print('STATE'+json.dumps({'sha':{f[:-7]:open(f).read().strip() for f in sorted(glob.glob('batch_*.tar.gz.sha256'))},"
            f"'done':os.path.exists('DONE_{run}')}}))")
    r = subprocess.run([sys.executable, f"{HERE}/rexec.py", s, "-c", code], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("STATE"):
            return json.loads(ln[5:])
    return None


def safe_extract(tar):
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()) \
                    or not m.name.startswith(ALLOWED):
                raise SystemExit(f"unexpected member {m.name} in {tar}")
        tf.extractall(P)
        return len(tf.getmembers())


def main():
    a = sys.argv[1:]
    s, run = a[0], a[1]
    every = float(a[a.index("--every") + 1]) if "--every" in a else 120
    once = "--once" in a
    os.makedirs(X, exist_ok=True)
    pj = os.path.join(X, "pulled.json")
    pulled = json.load(open(pj)) if os.path.exists(pj) else {}
    while True:
        st = remote_state(s, run)
        if st is None:
            print(f"[e0_pull {time.strftime('%H:%M:%S')}] state query failed", flush=True)
        else:
            for name, want in st["sha"].items():
                if pulled.get(name) == want:
                    continue
                local = os.path.join(X, name)
                got = PL.pull(s, f"{RX}/{name}", local)
                if got != want:
                    print(f"[e0_pull] {name}: sha {got} != runtime file {want}; will retry", flush=True)
                    continue
                n = safe_extract(local)
                pulled[name] = want
                json.dump(pulled, open(pj, "w"), indent=1)
                json.dump(sorted(int(k.split("_")[1].split(".")[0]) for k in pulled if k.split("_")[1][:3].isdigit()),
                          open(os.path.join(X, "skip_batches.json"), "w"))
                print(f"[e0_pull {time.strftime('%H:%M:%S')}] {name} OK ({n} members)", flush=True)
            if st["done"] and all(pulled.get(k) == v for k, v in st["sha"].items()):
                print(f"[e0_pull {time.strftime('%H:%M:%S')}] DONE_{run} on runtime and all {len(st['sha'])} batches pulled",
                      flush=True)
                return 0
        if once:
            return 0
        time.sleep(every)


if __name__ == "__main__":
    sys.exit(main())
