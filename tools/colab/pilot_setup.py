"""Runtime: set up a fresh session for the R1-pilot from /content/pilot_upload (sent by pilot_bundle.py setup).
Idempotent: every step checks what is already there.
  1. sha256 of every uploaded part against MANIFEST.json; unpack code and clip parts into /content/vggt_run
     (marker per part, so a re-run after a partial upload unpacks only the new parts)
  2. VGGT at the pinned commit a288dd0 and the public weights facebook/VGGT-1B -> weights/VGGT-1B (as setup_rt.py)
  3. pip: the few packages the pilot needs that Colab may lack (scipy, safetensors, huggingface_hub are usually present)
  4. HOT3D dev scans (83 tracks, needed by evaluate.py --what hot3d): the converter's deps first (as e0_setup.py:
     trimesh, webdataset, hand_tracking_toolkit 1aed960, object_models_eval), then started DETACHED under guard.py as
     job pilot_hot3d_prep (download + convert with g0b_driver.convert, the code every dev run used); training does not
     wait for it. State in /content/vggt_run/_aux/hot3d_prep/_hb.json (its own guard root, so the GPU job's
     /content/vggt_run/_hb.json stays the watchdog's); done when _xfer/pilot/hot3d_prep.DONE exists.
"""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time

UP = "/content/pilot_upload"
ROOT = "/content/vggt_run"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"


def run(c):
    print("+", c, flush=True)
    r = subprocess.run(c, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-2000:], flush=True)
    if r.returncode:
        raise SystemExit(f"FAILED rc={r.returncode}: {c}")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unpack():
    man = json.load(open(os.path.join(UP, "MANIFEST.json")))
    os.makedirs(os.path.join(ROOT, "_setup"), exist_ok=True)
    missing = []
    for name, m in sorted(man.items()):
        p, mark = os.path.join(UP, name), os.path.join(ROOT, "_setup", name + ".unpacked")
        if os.path.exists(mark) and open(mark).read().strip() == m["sha256"]:
            continue
        if not os.path.exists(p) or sha(p) != m["sha256"]:
            missing.append(name)
            continue
        with tarfile.open(p) as t:
            t.extractall(ROOT)
        open(mark, "w").write(m["sha256"])
        print(f"unpacked {name} ({m['files']} files)", flush=True)
    if missing:
        raise SystemExit(f"missing or corrupt parts (re-run pilot_bundle.py setup): {missing}")


def vggt_and_weights():
    vg = f"{ROOT}/third_party/vggt"
    if not os.path.isdir(vg + "/.git"):
        run(f"git clone -q https://github.com/facebookresearch/vggt {vg}")
    run(f"git -C {vg} checkout -q a288dd0f14786c93483e45524328726ab7b1b4ce && git -C {vg} log -1 --format='%H %cd'")
    w = f"{ROOT}/weights/VGGT-1B/model.safetensors"
    if not os.path.exists(w):
        from huggingface_hub import snapshot_download
        snapshot_download("facebook/VGGT-1B", local_dir=f"{ROOT}/weights/VGGT-1B", token=False,
                          allow_patterns=["config.json", "model.safetensors", "README.md"])
    run(f"ls -la {ROOT}/weights/VGGT-1B")


def hot3d_deps():
    """What the converter (track/hot3d_to_scan.py) needs, as tools/colab/e0_setup.py: trimesh, webdataset (undistortion
    self-test), hand_tracking_toolkit 1aed960 --no-deps, HOT3D object_models_eval (anonymous)."""
    run("python3 -c 'import trimesh, webdataset; from hand_tracking_toolkit import camera' 2>/dev/null || "
        "(pip install -q trimesh webdataset 2>&1 | tail -3; pip install -q --no-deps "
        "'git+https://github.com/facebookresearch/hand_tracking_toolkit@1aed960' 2>&1 | tail -3)")
    run("python3 -c 'import trimesh, cv2; from hand_tracking_toolkit import camera; print(\"imports ok\", trimesh.__version__)'")
    import glob
    if len(glob.glob(f"{ROOT}/hot3d_test/object_models_eval/*.glb")) < 33:
        from huggingface_hub import snapshot_download
        snapshot_download("bop-benchmark/hot3d", repo_type="dataset", local_dir=f"{ROOT}/hot3d_test", token=False,
                          allow_patterns=["object_models_eval/*"])
    print("object_models_eval glb files:", len(glob.glob(f"{ROOT}/hot3d_test/object_models_eval/*.glb")), flush=True)


def hot3d_prep():
    done = os.path.join(ROOT, "_xfer", "pilot", "hot3d_prep.DONE")
    if os.path.exists(done):
        print("HOT3D dev scans already converted", flush=True)
        return
    os.makedirs(os.path.join(ROOT, "_logs"), exist_ok=True)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    # own guard root, so its heartbeat (_aux/hot3d_prep/_hb.json) does not overwrite the GPU job's ROOT/_hb.json,
    # which the Mac watchdog reads
    cmd = (f"cd {ROOT} && setsid nohup python3 tools/colab/guard.py --name pilot_hot3d_prep --deadline-min 60 "
           f"--root {ROOT}/_aux/hot3d_prep "
           f"-- python3 {os.path.abspath(__file__)} --hot3d-job > {ROOT}/_logs/guard_pilot_hot3d_prep.log 2>&1 < /dev/null &")
    run(cmd)
    print("HOT3D dev conversion started detached (guard job pilot_hot3d_prep)", flush=True)


def hot3d_job():
    """Runs under guard.py: download + convert every dev clip (track/results_hot3d/selection.csv, status used)."""
    import csv
    import multiprocessing as mp
    os.chdir(ROOT)
    sys.path.insert(0, os.path.join(ROOT, "tools", "colab"))
    import g0b_driver as GD
    for d in (GD.ROWS, GD.TARS, GD.RT):
        os.makedirs(d, exist_ok=True)
    clips = sorted({r["clip"] for r in csv.DictReader(open("track/results_hot3d/selection.csv")) if r["status"] == "used"})
    with mp.get_context("spawn").Pool(6) as pool:
        errs = [(c, e) for c, _, e in pool.imap(GD.convert, clips) if e]
    print(f"{len(clips)} clips converted, {len(errs)} errors {errs[:2]}", flush=True)
    if errs:
        sys.exit(1)
    open(os.path.join(ROOT, "_xfer", "pilot", "hot3d_prep.DONE"), "w").write(f"{len(clips)} clips\n")


if __name__ == "__main__" and "--hot3d-job" in sys.argv:
    hot3d_job()
elif __name__ == "__main__":
    t0 = time.time()
    unpack()
    vggt_and_weights()
    run("pip install -q 'scipy>=1.10' safetensors huggingface_hub 2>&1 | tail -2")
    hot3d_deps()
    hot3d_prep()
    print(f"pilot setup done in {time.time() - t0:.0f} s", flush=True)
