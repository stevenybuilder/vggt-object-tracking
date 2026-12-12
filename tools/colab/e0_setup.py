# Runtime setup for E0 (HOT3D test split), on top of setup_rt.py (VGGT code + weights). Upload
# tools/colab/_bundle/code_e0.tgz to /content first. Unpacks the E0 code, installs trimesh and
# hand_tracking_toolkit (commit 1aed960, --no-deps, as in the dev run), fetches HOT3D object_models_eval
# anonymously, checks that one test clip tar is reachable, prints sha256 of every code file used.
import glob, hashlib, os, subprocess, urllib.request
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
ROOT = "/content/vggt_run"


def run(c):
    print("+", c, flush=True)
    r = subprocess.run(c, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-2000:], flush=True)
    if r.returncode:
        raise SystemExit(f"FAILED rc={r.returncode}: {c}")


run(f"tar -xzf /content/code_e0.tgz -C {ROOT}")
run("pip install -q trimesh webdataset 2>&1 | tail -3; pip install -q --no-deps "
    "'git+https://github.com/facebookresearch/hand_tracking_toolkit@1aed960' 2>&1 | tail -3")
run("python3 -c 'import trimesh, cv2; from hand_tracking_toolkit import camera; "
    "print(\"imports ok\", trimesh.__version__, cv2.__version__)'")
from huggingface_hub import snapshot_download  # noqa: E402
d = snapshot_download("bop-benchmark/hot3d", repo_type="dataset", local_dir=f"{ROOT}/hot3d_test", token=False,
                      allow_patterns=["object_models_eval/*"])
glbs = sorted(glob.glob(f"{ROOT}/hot3d_test/object_models_eval/*.glb"))
print("object_models_eval glb files:", len(glbs), flush=True)
req = urllib.request.Request("https://huggingface.co/datasets/bop-benchmark/hot3d/resolve/main/train_aria/clip-002196.tar",
                             method="HEAD", headers={"User-Agent": "python-urllib"})
with urllib.request.urlopen(req, timeout=60) as r:
    print("clip-002196.tar HEAD", r.status, r.headers.get("Content-Length"), flush=True)
for p in ["track/hot3d_to_scan.py", "track/common.py", "track/run_vggt.py", "track/inputs.py", "tools/colab/guard.py",
          "tools/colab/e0_driver.py", "track/results_hot3d_test/split.json"]:
    print(hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()[:16], p, flush=True)
