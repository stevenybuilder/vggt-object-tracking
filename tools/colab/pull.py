"""Mac side: pull a file from the Colab runtime by streaming it as base64 through `colab exec` stdout
(colab download returns empty files here). Throttled under Jupyter's IOPub rate limit; sha256 verified.

  python3 pull.py <session> <remote_path> <local_path> [--sleep 0.06]
"""
import base64, fcntl, hashlib, os, subprocess, sys, tempfile, time
LOCK = "/Users/stevenyang/Documents/vggt/tools/colab/.colab.lock"  # one colab exec at a time: a new exec interrupts the kernel

TEMPLATE = r'''
import base64, hashlib, os, time
P = {path!r}
h = hashlib.sha256()
with open(P, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
print("===SHA===" + h.hexdigest() + " " + str(os.path.getsize(P)), flush=True)
print("===B64_START===", flush=True)
with open(P, "rb") as f:
    while True:
        b = f.read(36000)
        if not b:
            break
        print(base64.b64encode(b).decode(), flush=True)
        time.sleep({sleep})
print("===B64_END===", flush=True)
'''


def pull(session, remote, local, sleep=0.06, tries=4):
    d = tempfile.mkdtemp(prefix="pull_")
    for attempt in range(1, tries + 1):
        script = os.path.join(d, "emit.py")
        open(script, "w").write(TEMPLATE.format(path=remote, sleep=sleep))
        log = os.path.join(d, f"emit_{attempt}.log")
        t0 = time.time()
        with open(LOCK, "a") as lk, open(log, "w") as f:
            fcntl.flock(lk, fcntl.LOCK_EX)
            t0 = time.time()
            subprocess.run(["colab", "exec", "--session", session, "--timeout", "30m", script], stdout=f,
                           stderr=subprocess.STDOUT, cwd=d)
        L = open(log).read().splitlines()
        try:
            want, size = next(x for x in L if x.startswith("===SHA===")).split("===SHA===")[1].split()
            i, j = L.index("===B64_START==="), L.index("===B64_END===")
            data = b"".join(base64.b64decode(x) for x in L[i + 1:j])
            got = hashlib.sha256(data).hexdigest()
        except Exception as e:
            got, want, data = None, None, b""
            print(f"[pull] {remote}: attempt {attempt} parse failed ({e!r}); tail: {[x[:120] for x in L[-3:]]}", flush=True)
        if got and got == want:
            os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
            tmp = local + ".part"
            open(tmp, "wb").write(data)
            os.replace(tmp, local)
            dt = time.time() - t0
            print(f"[pull] {remote} -> {local}: {len(data) / 1e6:.1f} MB in {dt:.0f} s, sha256 {got[:12]} OK", flush=True)
            os.remove(log)
            return got
        print(f"[pull] {remote}: attempt {attempt} sha mismatch/incomplete ({len(data)} bytes); retry slower", flush=True)
        sleep = max(sleep * 1.6, 0.05)
    raise SystemExit(f"[pull] FAILED {remote}")


if __name__ == "__main__":
    a = sys.argv[1:]
    s = 0.06
    if "--sleep" in a:
        k = a.index("--sleep"); s = float(a[k + 1]); del a[k:k + 2]
    pull(a[0], a[1], a[2], s)
