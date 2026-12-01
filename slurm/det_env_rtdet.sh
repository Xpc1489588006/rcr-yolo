#!/bin/bash
# Dedicated conda env for the official lyuwenyu/RT-DETR (rtdetr_pytorch).
#
# Why separate from det_cmp: the official repo's requirements.txt pins
# torch==2.0.1 / torchvision==0.15.2, and its transforms.py uses the 0.15-era
# v2 beta API by name -- torchvision.datapoints, T.ToImageTensor,
# T.ConvertDtype, T.SanitizeBoundingBox -- all renamed or removed by 0.17
# (tv_tensors / ToImage / ToDtype / SanitizeBoundingBoxes) and absent in 0.16.
# So 0.15.2 is the ONLY compatible torchvision, i.e. torch 2.0.1, which the
# det_cmp stack (torch 2.1 / mmcv 2.1.0) cannot host. RT-DETR needs no mmcv.
# 4090s are sm_89: PyPI's torch 2.0.1 wheel is cu117 (no sm_89), so take cu118.
#
#   bash slurm/det_env_rtdet.sh        (login node; needs internet)
set -o pipefail

ENV_NAME="${ENV_NAME:-det_rtdet}"
RTDETR_REPO="${RTDETR_REPO:-$HOME/src/RT-DETR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "[env] ${ENV_NAME} already exists, reusing (delete it first to rebuild)"
else
    conda create -n "$ENV_NAME" python=3.10 -y
fi
conda activate "$ENV_NAME"

# official pins (cu118 build for the 4090s). download.pytorch.org stalls from
# this cluster (zero bytes for 15 min), so try it briefly with a timeout and
# fall back to the SJTU pytorch-wheels mirror.
pip install --timeout 60 --retries 2 torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
        --index-url https://download.pytorch.org/whl/cu118 \
    || pip install --timeout 60 --retries 5 torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
        -f https://mirror.sjtu.edu.cn/pytorch-wheels/cu118/

# evaluation / data deps shared with eval_hard.py --pred-json; headless because
# compute nodes have no display, and 4.9 because it is built against numpy 1.x
pip install pycocotools pyyaml "opencv-python-headless==4.9.0.80"

# official RT-DETR (lyuwenyu) -- full history, payload check, abort on failure
if [ ! -d "$RTDETR_REPO/rtdetr_pytorch/src" ]; then
    rm -rf "$RTDETR_REPO"
    git clone https://github.com/lyuwenyu/RT-DETR.git "$RTDETR_REPO" \
        || git clone git@github.com:lyuwenyu/RT-DETR.git "$RTDETR_REPO" \
        || { echo "ERROR: RT-DETR clone failed (GitHub unreachable?)"; exit 5; }
fi
# its requirements re-list torch/torchvision/opencv-python (5.x, numpy>=2) and
# onnx/transformers that training never imports: install only the extras with
# --no-deps so nothing drags numpy 2 / opencv 5 in (if a smoke run misses one,
# add it here explicitly)
grep -v -i -E "opencv|^torch|onnx|transformers" "$RTDETR_REPO/rtdetr_pytorch/requirements.txt" \
    | pip install --no-deps -r /dev/stdin \
    || echo "[warn] some rtdetr requirements failed; check imports below"

# torch 2.0 is built against the numpy 1.x ABI: pin LAST, after every resolver
pip install "numpy==1.26.4"

# self-check: import the two repo modules that need the 0.15-era API for real
python - <<'EOF'
import os, sys
import torch, torchvision, numpy, cv2, pycocotools, yaml
print("torch", torch.__version__, "torchvision", torchvision.__version__,
      "numpy", numpy.__version__, "cv2", cv2.__version__, "cuda", torch.cuda.is_available())
assert cv2.imencode(".jpg", numpy.zeros((4, 4, 3), numpy.uint8))[0].size > 0
sys.path.insert(0, os.path.join(os.path.expanduser("~"), "src/RT-DETR/rtdetr_pytorch"))
from torchvision import datapoints
import torchvision.transforms.v2 as T
torchvision.disable_beta_transforms_warning()
for name in ("ToImageTensor", "ConvertDtype", "SanitizeBoundingBox"):
    assert hasattr(T, name), f"torchvision {torchvision.__version__} lacks T.{name}"
from src.data import transforms, coco  # the modules that import datapoints
print("RT-DETR src.data imports OK")
EOF
echo "[done] env '$ENV_NAME' ready; slurm/det_train.sh activates it automatically for MODEL=rtdetr"
