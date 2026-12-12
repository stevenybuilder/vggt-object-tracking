"""Mac side for pilot_render_driver.py: pull each finished batch tar (sha256 checked against the runtime's sidecar),
unpack it into sim/out/pilot_v1 one clip folder at a time (temp folder, then rename), rebuild manifest.jsonl, and
write sim/out/pilot_v1/_xfer/on_mac.json (clip ids on the Mac) for a fresh runtime's _xfer/pilot_render/on_mac.json.
Repeats until DONE_pilot_render exists on the runtime and every written batch is on the Mac.

  python3 tools/colab/pilot_render_pull.py <session> [--every 120] [--once] [--dry]"""
import json, os, shutil, subprocess, sys, tarfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(P, "sim", "out", "pilot_v1")
X = os.path.join(OUT, "_xfer")
RT = "/content/vggt_run/_xfer/pilot_render"     # runtime path
VENV = os.path.join(P, ".venv-sim", "bin", "python")
sys.path.insert(0, HERE)


def remote_state(s):
    code = (f"import glob,os,json;os.chdir({RT!r});"
            "print('STATE'+json.dumps({'sha':{f[:-7]:open(f).read().strip() for f in sorted(glob.glob('batch_*.tar.sha256'))},"
            "'done':os.path.exists('DONE_pilot_render')}))")
    r = subprocess.run([sys.executable, os.path.join(HERE, "rexec.py"), s, "-c", code], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if ln.startswith("STATE"):
            return json.loads(ln[5:])
    return None


def unpack(tar):
    tmp = os.path.join(X, "_unpack")
    shutil.rmtree(tmp, ignore_errors=True)
    with tarfile.open(tar) as tf:
        for m in tf.getmembers():
            if m.name.startswith("/") or ".." in m.name.split("/") or not (m.isfile() or m.isdir()):
                raise SystemExit(f"unsafe member {m.name} in {tar}")
        tf.extractall(tmp)
    n = 0
    for sp in ("train", "val"):
        if not os.path.isdir(os.path.join(tmp, sp)):
            continue
        os.makedirs(os.path.join(OUT, sp), exist_ok=True)
        for cid in sorted(os.listdir(os.path.join(tmp, sp))):
            if not os.path.exists(os.path.join(tmp, sp, cid, "clip.json")):
                continue
            dst = os.path.join(OUT, sp, cid)
            if os.path.exists(dst):
                shutil.rmtree(dst)
            os.rename(os.path.join(tmp, sp, cid), dst)
            n += 1
    if os.path.isdir(os.path.join(tmp, "_runtime")):
        shutil.copytree(os.path.join(tmp, "_runtime"), os.path.join(X, "runtime_logs"), dirs_exist_ok=True)
    shutil.rmtree(tmp)
    return n


def on_mac():
    ids = sorted(c for sp in ("train", "val") if os.path.isdir(os.path.join(OUT, sp))
                 for c in os.listdir(os.path.join(OUT, sp)) if os.path.exists(os.path.join(OUT, sp, c, "clip.json")))
    json.dump(ids, open(os.path.join(X, "on_mac.json"), "w"))
    subprocess.run([VENV, os.path.join(P, "sim", "make_pilot.py"), "manifest"], check=True)
    return len(ids)


def main():
    a = sys.argv[1:]
    s = a[0]
    every = float(a[a.index("--every") + 1]) if "--every" in a else 120
    os.makedirs(X, exist_ok=True)
    if "--dry" in a:
        print(f"session {s}; runtime {RT}; local {OUT}; would write {os.path.join(X, 'on_mac.json')}")
        return 0
    import pull as PL
    pj = os.path.join(X, "pulled.json")
    pulled = json.load(open(pj)) if os.path.exists(pj) else {}
    while True:
        st = remote_state(s)
        if st is None:
            print(f"[pilot_render_pull {time.strftime('%H:%M:%S')}] state query failed", flush=True)
        else:
            for name, want in st["sha"].items():
                if pulled.get(name) == want:
                    continue
                local = os.path.join(X, name)
                got = PL.pull(s, f"{RT}/{name}", local)
                if got != want:
                    print(f"[pilot_render_pull] {name}: sha {got} != runtime {want}; will retry", flush=True)
                    continue
                n = unpack(local)
                os.remove(local)
                pulled[name] = want
                json.dump(pulled, open(pj, "w"), indent=1)
                print(f"[pilot_render_pull {time.strftime('%H:%M:%S')}] {name} OK: {n} clips; on the Mac now {on_mac()}",
                      flush=True)
            if st["done"] and all(pulled.get(k) == v for k, v in st["sha"].items()):
                print(f"[pilot_render_pull] DONE_pilot_render on runtime; all {len(st['sha'])} batches pulled; "
                      f"{on_mac()} clips on the Mac", flush=True)
                return 0
        if "--once" in a:
            return 0
        time.sleep(every)


if __name__ == "__main__":
    sys.exit(main())
