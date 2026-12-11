import subprocess, sys, os, shutil, platform
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
import torch
print("python", sys.version.split()[0], "exe", sys.executable)
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("gpu", torch.cuda.get_device_name(0), "cc", torch.cuda.get_device_capability(0))
p = torch.cuda.get_device_properties(0)
print("gpu_mem_total_MiB", p.total_memory / 2**20)
print(sh("nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv"))
print("cpus", os.cpu_count(), "ram", sh("free -g | head -2"))
print("disk", shutil.disk_usage("/content"))
print("cwd", os.getcwd())
for m in ["numpy", "scipy", "PIL", "einops", "huggingface_hub", "safetensors", "mujoco"]:
    try:
        mod = __import__(m); print(m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__)
print("env HF vars:", sorted(k for k in os.environ if k.startswith("HF")))
print(sh("ls /content; uname -a"))
