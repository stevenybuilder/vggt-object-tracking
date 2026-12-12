"""Mac side: one-command setup of a fresh Colab session for the R1-pilot (GOAL.md rule 5).

  python3 tools/colab/pilot_bundle.py dry-run              list what would be uploaded and its size (writes nothing)
  python3 tools/colab/pilot_bundle.py build                write tools/colab/_bundle/pilot/ (code tgz + clip tars + manifest)
  python3 tools/colab/pilot_bundle.py setup <session>      build if needed, upload what the runtime lacks (sha256-checked,
                                                           resumable per part), then run pilot_setup.py on the runtime
Uploaded to /content/pilot_upload/:
  code_pilot.tgz            train/, track/ (code, selection.csv, the dev plan angles.json, score scripts), tools/colab/,
                            sim/PILOT_FORMAT.md
  clips_train_XX.tar        sim/out/pilot_v1/train in parts of 100 clips (crops, masks, full_518, clip.json)
  clips_val_00.tar          sim/out/pilot_v1/val (crops, masks, clip.json; whole frames are not used for validation)
  pilot_meta.tar            manifest.jsonl, _generator.json
  MANIFEST.json             name -> sha256, bytes
The HOT3D dev scans are NOT uploaded: pilot_setup.py downloads and converts the 83 dev tracks' clips on the runtime with
the same code as G0b's prep stage (tools/colab/g0b_driver.py convert), as every earlier dev run did.
"""
import glob
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(HERE, "_bundle", "pilot")
CLIPS = os.path.join(ROOT, "sim", "out", "pilot_v1")
REMOTE = "/content/pilot_upload"
PART = 100
CODE = ["train/*.py", "train/configs/*.json", "train/tests/*.py", "train/*.md", "track/*.py",
        "track/results_hot3d/selection.csv", "track/results_hot3d/_scripts/score_res_gate.py",
        "track/results_g0b/roll_removed/_plan/angles.json", "tools/colab/*.py", "sim/PILOT_FORMAT.md"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def plan():
    """[(name, [(abs path, arcname)])] for every upload unit."""
    code = sorted({p for g in CODE for p in glob.glob(os.path.join(ROOT, g))})
    units = [("code_pilot.tgz", [(p, os.path.relpath(p, ROOT)) for p in code])]
    tr = sorted(glob.glob(os.path.join(CLIPS, "train", "*", "clip.json")))
    for i in range(0, len(tr), PART):
        files = []
        for cj in tr[i:i + PART]:
            files += [(p, os.path.relpath(p, ROOT)) for p in sorted(glob.glob(os.path.join(os.path.dirname(cj), "**", "*"),
                                                                                recursive=True)) if os.path.isfile(p)]
        units.append((f"clips_train_{i // PART:02d}.tar", files))
    va = []
    for cj in sorted(glob.glob(os.path.join(CLIPS, "val", "*", "clip.json"))):
        d = os.path.dirname(cj)
        va += [(p, os.path.relpath(p, ROOT)) for p in [cj] + sorted(glob.glob(os.path.join(d, "crops_336", "*.png")))
               + sorted(glob.glob(os.path.join(d, "masks_336", "*.png")))]
    if va:
        units.append(("clips_val_00.tar", va))
    meta = [os.path.join(CLIPS, f) for f in ("manifest.jsonl", "_generator.json") if os.path.exists(os.path.join(CLIPS, f))]
    units.append(("pilot_meta.tar", [(p, os.path.relpath(p, ROOT)) for p in meta]))
    return units


def build():
    os.makedirs(OUT, exist_ok=True)
    man = {}
    for name, files in plan():
        p = os.path.join(OUT, name)
        with tarfile.open(p + ".tmp", "w:gz" if name.endswith(".tgz") else "w") as t:
            for src, arc in files:
                ti = t.gettarinfo(src, arc)
                ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
                with open(src, "rb") as f:
                    t.addfile(ti, f)
        os.replace(p + ".tmp", p)
        man[name] = {"sha256": sha(p), "bytes": os.path.getsize(p), "files": len(files)}
        print(f"{name}: {len(files)} files, {man[name]['bytes'] / 1e6:.1f} MB", flush=True)
    json.dump(man, open(os.path.join(OUT, "MANIFEST.json"), "w"), indent=1)
    return man


def dry_run():
    tot = 0
    for name, files in plan():
        b = sum(os.path.getsize(p) for p, _ in files)
        tot += b
        print(f"{name:22s} {len(files):6d} files {b / 1e6:9.1f} MB (before tar)")
    print(f"{'total':22s} {'':6s}       {tot / 1e6:9.1f} MB -> {REMOTE}/ (+ pilot_setup.py, MANIFEST.json)")


def rexec(session, code):
    r = subprocess.run([sys.executable, os.path.join(HERE, "rexec.py"), session, "-c", code], capture_output=True, text=True)
    return r.stdout + r.stderr


def setup(session):
    man = json.load(open(os.path.join(OUT, "MANIFEST.json"))) if os.path.exists(os.path.join(OUT, "MANIFEST.json")) else build()
    rexec(session, f"import os; os.makedirs('{REMOTE}', exist_ok=True)")
    have = rexec(session, f"import os,hashlib\nfor n in os.listdir('{REMOTE}'):\n"
                          f"    p=os.path.join('{REMOTE}',n)\n    print('HAVE',n,hashlib.sha256(open(p,'rb').read()).hexdigest())")
    have = {ln.split()[1]: ln.split()[2] for ln in have.splitlines() if ln.startswith("HAVE ")}
    for name, m in list(man.items()) + [("MANIFEST.json", None), ("pilot_setup.py", None)]:
        src = os.path.join(OUT, name) if name != "pilot_setup.py" else os.path.join(HERE, "pilot_setup.py")
        if m and have.get(name) == m["sha256"]:
            continue
        print(f"upload {name}", flush=True)
        subprocess.run(["colab", "upload", "--session", session, src, f"{REMOTE}/{name}"], check=True)
    print(rexec(session, f"import runpy; runpy.run_path('{REMOTE}/pilot_setup.py', run_name='__main__')"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dry-run"
    {"dry-run": lambda: dry_run(), "build": lambda: build(), "setup": lambda: setup(sys.argv[2])}[cmd]()
