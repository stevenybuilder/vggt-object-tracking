# Runtime setup (one script; upload tools/colab/_bundle/code_assets_g0.tgz to /content first): unpack code, install MuJoCo 4.1.0, clone VGGT at the pinned commit, fetch public weights.
import os, subprocess, sys, hashlib, time
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
ROOT = "/content/vggt_run"
def run(c):
    print("+", c, flush=True)
    r = subprocess.run(c, shell=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-3000:], flush=True)
    if r.returncode:
        raise SystemExit(f"FAILED rc={r.returncode}: {c}")
h = hashlib.sha256(open("/content/code_assets_g0.tgz", "rb").read()).hexdigest()
print("bundle sha256", h, flush=True)
assert h == "fe8e751291226b6f68c81bcfadbf35a23cd63c518a80d92d00b22c4bfbbb81bb"
os.makedirs(ROOT, exist_ok=True)
run(f"tar -xzf /content/code_assets_g0.tgz -C {ROOT} && ls {ROOT} {ROOT}/sim {ROOT}/track")
run("pip install -q mujoco==4.1.0 2>&1 | tail -5; pip show mujoco | head -3")
run("apt list --installed 2>/dev/null | grep -i -E 'libegl1|libgl1|libopengl' | head")
vg = f"{ROOT}/third_party/vggt"
if not os.path.isdir(vg + "/.git"):
    run(f"git clone -q https://github.com/facebookresearch/vggt {vg}")
run(f"git -C {vg} checkout -q a288dd0f14786c93483e45524328726ab7b1b4ce && git -C {vg} log -1 --format='%H %cd'")
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
info = api.model_info("facebook/VGGT-1B", token=False)
print("model gated:", info.gated, "private:", info.private, "files:", [s.rfilename for s in info.siblings], flush=True)
if info.gated:
    raise SystemExit("facebook/VGGT-1B is gated: stop")
t0 = time.time()
d = snapshot_download("facebook/VGGT-1B", local_dir=f"{ROOT}/weights/VGGT-1B", token=False,
                      allow_patterns=["config.json", "model.safetensors", "README.md"])
print("weights in", d, "in", round(time.time() - t0), "s", flush=True)
run(f"ls -la {ROOT}/weights/VGGT-1B; sha256sum {ROOT}/weights/VGGT-1B/model.safetensors {ROOT}/weights/VGGT-1B/config.json")
