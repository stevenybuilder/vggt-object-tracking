"""Mac side: pull finished G0b tars (prep / plumb / batch_XXX; sha256 checked against the runtime's .sha256 file)
and unpack them at the project root; repeat until the runtime's DONE_<stage> marker exists and every written tar is
on the Mac.

  python3 tools/colab/g0b_pull.py <session> <stage: prep|gpu> [--every 90] [--once]
  python3 tools/colab/g0b_pull.py <session> res --rx /content/vggt_run/_xfer/res_gate --allow track/results_hot3d/res_gate/ \
          --local track/results_hot3d/res_gate/_xfer          (the resolution sweep, tools/colab/res_driver.py)

Pulled tars are kept in track/results_g0b/_xfer/ (pulled.json lists them with their sha256). Only members under
track/results_g0b/ are accepted."""
import json, os, subprocess, sys, tarfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
X = os.path.join(P, "track", "results_g0b", "_xfer")
RX = "/content/vggt_run/_xfer/g0b"
ALLOWED = ("track/results_g0b/",)
sys.path.insert(0, HERE)
import pull as PL  # noqa: E402


def remote_state(s, stage):
    code = (f"import glob,os,json;os.chdir({RX!r});"
            "print('STATE'+json.dumps({'sha':{f[:-7]:open(f).read().strip() for f in sorted(glob.glob('*.tar.gz.sha256'))},"
            f"'done':os.path.exists('DONE_{stage}')}}))")
    r = subprocess.run([sys.executable, os.path.join(HERE, "rexec.py"), s, "-c", code], capture_output=True, text=True)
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
    s, stage = a[0], a[1]
    every = float(a[a.index("--every") + 1]) if "--every" in a else 90
    once = "--once" in a
    global X, RX, ALLOWED
    if "--rx" in a:
        RX = a[a.index("--rx") + 1]
    if "--allow" in a:
        ALLOWED = (a[a.index("--allow") + 1],)
    if "--local" in a:
        X = os.path.join(P, a[a.index("--local") + 1])
    os.makedirs(X, exist_ok=True)
    pj = os.path.join(X, "pulled.json")
    pulled = json.load(open(pj)) if os.path.exists(pj) else {}
    while True:
        st = remote_state(s, stage)
        if st is None:
            print(f"[g0b_pull {time.strftime('%H:%M:%S')}] state query failed", flush=True)
        else:
            for name, want in st["sha"].items():
                if pulled.get(name) == want:
                    continue
                local = os.path.join(X, name)
                got = PL.pull(s, f"{RX}/{name}", local)
                if got != want:
                    print(f"[g0b_pull] {name}: sha {got} != runtime file {want}; will retry", flush=True)
                    continue
                n = safe_extract(local)
                pulled[name] = want
                json.dump(pulled, open(pj, "w"), indent=1)
                print(f"[g0b_pull {time.strftime('%H:%M:%S')}] {name} OK ({n} members)", flush=True)
            if st["done"] and all(pulled.get(k) == v for k, v in st["sha"].items()):
                print(f"[g0b_pull {time.strftime('%H:%M:%S')}] DONE_{stage} on runtime and all {len(st['sha'])} tars pulled",
                      flush=True)
                return 0
        if once:
            return 0
        time.sleep(every)


if __name__ == "__main__":
    sys.exit(main())
