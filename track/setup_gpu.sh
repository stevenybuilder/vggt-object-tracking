#!/usr/bin/env bash
# Install steps for the rented Linux GPU box. NOT run on the Mac; written from the VGGT README and
# requirements at commit a288dd0 (see track/README.md). Run from the project folder copied to the box:
#
#   rsync -a --exclude .venv-sim --exclude 'track/out*' vggt/ box:~/vggt/      # Mac venv is Mac-only
#   HF_TOKEN=hf_xxx bash track/setup_gpu.sh          # token of an account approved for the checkpoint
#
# Weights: facebook/VGGT-1B-Commercial. The VGGT README (line 36) names it as the only checkpoint licensed
# for commercial use; it is gated (manual approval form on Hugging Face). If the account is not approved,
# the script stops. ALLOW_NONCOMMERCIAL=1 instead fetches facebook/VGGT-1B (CC-BY-NC-4.0, the standard one).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VGGT_COMMIT=a288dd0f14786c93483e45524328726ab7b1b4ce
PY=${PYTHON:-python3}

# 0. system libraries for headless MuJoCo (EGL) rendering; only when running as root with apt
if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" = 0 ]; then
  apt-get update -qq && apt-get install -y -qq git libegl1 libgl1 libglib2.0-0 >/dev/null
fi

# 1. VGGT code, pinned to the commit whose conventions are quoted in track/README.md
if [ ! -d third_party/vggt/.git ]; then
  git clone https://github.com/facebookresearch/vggt third_party/vggt
fi
git -C third_party/vggt fetch -q origin "$VGGT_COMMIT" || true
git -C third_party/vggt checkout -q "$VGGT_COMMIT"

# 2. VGGT + tracking code environment
$PY -m venv .venv-gpu
. .venv-gpu/bin/activate
pip install -q -U pip
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)
MAJOR=${CC%%.*}
if [ -n "${TORCH_SPEC:-}" ]; then           # e.g. TORCH_SPEC="torch==2.7.1 torchvision==0.22.1 --index-url ..."
  pip install -q $TORCH_SPEC
elif [ "$MAJOR" -ge 10 ]; then              # Blackwell (sm_100/sm_120): torch 2.3.1 has no kernels for it
  pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
else                                        # Ampere/Ada/Hopper: the versions VGGT's requirements.txt pins
  pip install -q torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
fi
# rest of VGGT's requirements.txt (numpy pinned <2 by its pyproject), plus scipy for track/
pip install -q "numpy<2" Pillow huggingface_hub einops safetensors scipy
python -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), 'cc', torch.cuda.get_device_capability())"

# 3. simulator environment, kept separate (sim/README.md: mujoco==4.1.0 metapackage; VGGT pins numpy<2)
$PY -m venv .venv-sim
.venv-sim/bin/pip install -q -U pip
.venv-sim/bin/pip install -q mujoco==4.1.0 numpy pillow scipy
if [ ! -d sim/assets/gso ]; then .venv-sim/bin/python sim/fetch_assets.py; fi

# 4. weights (token read from the environment by huggingface_hub; never printed)
if [ "${ALLOW_NONCOMMERCIAL:-0}" = 1 ]; then REPO=facebook/VGGT-1B; DIR=weights/VGGT-1B
else REPO=facebook/VGGT-1B-Commercial; DIR=weights/VGGT-1B-Commercial; fi
if [ "$REPO" = facebook/VGGT-1B-Commercial ] && [ -z "${HF_TOKEN:-}" ]; then
  echo "HF_TOKEN is not set: $REPO is gated. Export a read token of an approved account and rerun." >&2
  exit 1
fi
python - "$REPO" "$DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, d = sys.argv[1], sys.argv[2]
snapshot_download(repo, local_dir=d, allow_patterns=["config.json", "model.safetensors", "LICENSE", "README.md"])
print("weights in", d)
EOF

# 5. checks: the Mac tests, then a dry run, then one real call on the demo scan (records time and memory)
python track/tests/run_all.py --quick
python track/run_vggt.py --scan sim/out/demo_scan --modes object --weights "$DIR"
python track/score.py --pred track/out/demo_scan/vggt_object_white/pred.json
