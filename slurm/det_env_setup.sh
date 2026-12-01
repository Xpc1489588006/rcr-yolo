#!/bin/bash
# One-shot setup for the non-YOLO comparison environment (run on the cluster
# login node, NOT via sbatch). Creates a dedicated conda env because mmdet and
# ultralytics dependency trees conflict.
#
#   bash slurm/det_env_setup.sh
#
# RT-DETR trains inside the same env (its requirements are a torch/torchvision
# subset plus fastjsonschema/cython, compatible with mmdet).
set -o pipefail

ENV_NAME="${ENV_NAME:-det_cmp}"
RTDETR_REPO="${RTDETR_REPO:-$HOME/src/RT-DETR}"

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "[env] ${ENV_NAME} already exists, reusing (delete it first to rebuild)"
else
    conda create -n "$ENV_NAME" python=3.10 -y
fi
conda activate "$ENV_NAME"

# torch 2.x + cu121 (matches the A40/4090 driver stack used by the rcr env)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

# mmdetection 3.x stack
pip install -U openmim
mim install mmengine
mim install "mmdet>=3.3.0"

# evaluation / data-prep dependencies shared with eval_hard.py --pred-json
pip install pycocotools pyyaml opencv-python-headless numpy

# official RT-DETR (lyuwenyu) -- the r18 config we train lives in rtdetr_pytorch
if [ ! -d "$RTDETR_REPO" ]; then
    git clone --depth 1 https://github.com/lyuwenyu/RT-DETR.git "$RTDETR_REPO"
fi
pip install -r "$RTDETR_REPO/rtdetr_pytorch/requirements.txt" || \
    echo "[warn] rtdetr requirements partially failed; check imports at smoke time"

# self-check
python - <<'EOF'
import torch, mmdet, mmengine, pycocotools, cv2, yaml
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("mmdet", mmdet.__version__, "mmengine", mmengine.__version__)
EOF
echo "[done] env '$ENV_NAME' ready; smoke with: sbatch --export=ALL,MODEL=frcnn slurm/det_train.sh"
