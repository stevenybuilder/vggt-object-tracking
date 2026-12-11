"""Run one `colab exec` under the shared lock (a new exec interrupts whatever runs in the kernel); retries
connection errors.  python3 rexec.py <session> -c "code"   |   python3 rexec.py <session> script.py"""
import fcntl, subprocess, sys, time
LOCK = "/Users/stevenyang/Documents/vggt/tools/colab/.colab.lock"
s, rest = sys.argv[1], sys.argv[2:]
for attempt in range(5):
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = subprocess.run(["colab", "exec", "--session", s, "--timeout", "10m"] + rest, capture_output=True, text=True)
    out = r.stdout + r.stderr
    if "--- Output ---" in out or "Error: connect" not in out:
        break
    time.sleep(15)
i = out.find("--- Output ---")
print(out[i + 15:] if i >= 0 else out)
