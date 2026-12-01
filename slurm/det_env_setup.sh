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

# mmdetection 3.x stack. mmcv must be the FULL build (mmdet imports mmcv.ops
# for RoIAlign / nms even on plain R50 detectors; mmcv-lite has no ops), and
# it must match the torch/cuda pair: take openmmlab's prebuilt wheel for
# torch2.1/cu121 instead of letting pip compile from source (no nvcc needed).
pip install -U openmim
mim install mmengine
pip install "mmcv==2.1.0" \
    -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html
mim install "mmdet>=3.3.0"

# evaluation / data-prep dependencies shared with eval_hard.py --pred-json
# (opencv is handled after the rtdetr requirements, see below)
pip install pycocotools pyyaml

# official RT-DETR (lyuwenyu) -- the r18 config we train lives in rtdetr_pytorch.
# A failed clone must abort (it used to fall through silently and the smoke
# run then died on a missing repo). If github.com over HTTPS stalls, retry
# over SSH: git clone --depth 1 git@github.com:lyuwenyu/RT-DETR.git "$RTDETR_REPO"
if [ ! -d "$RTDETR_REPO/rtdetr_pytorch" ]; then
    rm -rf "$RTDETR_REPO"
    git clone --depth 1 https://github.com/lyuwenyu/RT-DETR.git "$RTDETR_REPO" \
        || { echo "ERROR: RT-DETR clone failed (GitHub unreachable?) -- see comment above for the SSH retry"; exit 5; }
fi
# its requirements.txt re-lists torch/torchvision/opencv-python (5.x, numpy>=2):
# install only the extras with --no-deps so nothing drags numpy 2 / opencv 5 back in
grep -v -i -E "opencv|^torch" "$RTDETR_REPO/rtdetr_pytorch/requirements.txt" \
    | pip install --no-deps -r /dev/stdin \
    || echo "[warn] some rtdetr requirements failed; check imports at smoke time"

# RT-DETR's requirements pull opencv-python 5.x (declares numpy>=2 and is built
# against numpy 2), which clashes with the numpy 1.x pin torch 2.1 needs; and
# having both opencv-python and opencv-python-headless installed makes them
# overwrite each other's cv2 module. Keep ONE numpy-1-compatible headless build
# (compute nodes have no display).
pip uninstall -y opencv-python opencv-python-headless
pip install "opencv-python-headless==4.9.0.80"

# torch 2.1 was compiled against the numpy 1.x ABI: numpy 2 breaks `import torch`
# ("_ARRAY_API not found"). Several of the steps above may pull numpy>=2, so
# pin it LAST, after every resolver has run.
pip install "numpy==1.26.4"

# self-check (imports in dependency order so a failure names the culprit)
python - <<'EOF'
import numpy as np, torch, mmcv, mmengine, mmdet, pycocotools, cv2, yaml
print("torch", torch.__version__, "numpy", np.__version__, "cuda", torch.cuda.is_available())
print("mmcv", mmcv.__version__, "mmengine", mmengine.__version__, "mmdet", mmdet.__version__, "cv2", cv2.__version__)
assert cv2.imencode(".jpg", np.zeros((4, 4, 3), np.uint8))[0].size > 0  # cv2<->numpy ABI
print("self-check OK")
EOF
echo "[done] env '$ENV_NAME' ready; smoke with: sbatch --export=ALL,MODEL=frcnn slurm/det_train.sh"
