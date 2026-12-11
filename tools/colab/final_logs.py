"""Runtime: tar the run logs + smoke-test outputs (pred.json, scores, analysis) + environment record into
_xfer/final_logs.tar for the Mac."""
import glob, hashlib, os, subprocess, tarfile
os.chdir("/content/vggt_run")
env = subprocess.run("python3 -c 'import torch,sys;print(sys.version);print(torch.__version__, torch.version.cuda, "
                     "torch.backends.cudnn.version(), torch.cuda.get_device_name(0))'; nvidia-smi; pip list 2>/dev/null | "
                     "grep -i -E '^(torch|numpy|scipy|pillow|mujoco|einops|safetensors|huggingface)'; "
                     "git -C third_party/vggt log -1 --format='%H %cd'; sha256sum weights/VGGT-1B/model.safetensors "
                     "weights/VGGT-1B/config.json", shell=True, capture_output=True, text=True).stdout
open("_logs/runtime_environment.txt", "w").write(env)
files = sorted(glob.glob("_logs/*")) + sorted(glob.glob("_xfer/vggt/*.json*")) + sorted(glob.glob("_xfer/sim/*.json"))
files += sorted(glob.glob("track/smoke/*/*/pred.json")) + sorted(glob.glob("track/smoke/*.json*"))
files += sorted(glob.glob("_drivers/*.py"))
tar = "_xfer/final_logs.tar"
with tarfile.open(tar, "w") as tf:
    for f in files:
        tf.add(f, arcname=f.replace("_xfer/", "xfer_"))
h = hashlib.sha256(open(tar, "rb").read()).hexdigest()
open(tar + ".sha256", "w").write(h)
print("FINAL_LOGS", len(files), "files", os.path.getsize(tar), h)
