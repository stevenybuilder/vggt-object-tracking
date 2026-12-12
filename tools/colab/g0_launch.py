"""Mac side: start one guarded job on the runtime (detached, own process group) through one short `colab exec`.

  python3 g0_launch.py <session> <name> <deadline_min> [--min-disk-gb 15] -- <command ...>

Refuses if another guard.py with a RUNNING job is alive; a finished guard still writing its 10-minute tail is
stopped first so only one guard writes _hb.json."""
import json, subprocess, sys

HERE = "/Users/stevenyang/Documents/vggt/tools/colab"
a = sys.argv[1:]
k = a.index("--")
s, name, dl = a[0], a[1], a[2]
extra, cmd = a[3:k], a[k + 1:]
code = f'''
import json, os, signal, subprocess
os.chdir("/content/vggt_run")
os.makedirs("_logs", exist_ok=True)
hb = json.load(open("_hb.json")) if os.path.exists("_hb.json") else {{}}
pids = [int(p) for p in subprocess.run("pgrep -f 'tools/colab/guar[d].py'", shell=True, capture_output=True, text=True).stdout.split()]
pids = [p for p in pids if p != os.getpid()]
if pids and hb.get("state") == "RUNNING":
    print("REFUSED: a guarded job is RUNNING:", hb)
else:
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM); print("stopped finished guard", p)
        except OSError:
            pass
    c = "setsid nohup python3 tools/colab/guard.py --name {name} --deadline-min {dl} {' '.join(extra)} -- {' '.join(cmd)} > _logs/guard_{name}.log 2>&1 < /dev/null &"
    subprocess.Popen(c, shell=True)
    print("LAUNCHED", c)
'''
subprocess.run([sys.executable, f"{HERE}/rexec.py", s, "-c", code])
