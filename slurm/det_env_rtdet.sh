#!/bin/bash
# Dedicated conda env for the official lyuwenyu/RT-DETR (rtdetr_pytorch).
#
# Why separate from det_cmp: RT-DETR main targets torchvision 0.17 (it needs
# `torchvision.datapoints`, introduced in 0.17, and still calls
# `disable_beta_transforms_warning`, removed in 0.18) i.e. torch 2.2. The
# det_cmp stack is pinned to torch 2.1 for mmcv 2.1.0's prebuilt wheel, and
# mmcv 2.1.0 has no torch-2.2 build -- so the RT-DETR arm gets its own env and
# det_cmp stays untouched for the mmdet arms. RT-DETR does not need mmcv/mmdet.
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

# the torchvision-0.17 window for the official repo (see header). PyPI's linux
# wheels for torch 2.2.2 / torchvision 0.17.2 ARE the cu121 builds (version
# string shows +cu121), so install through the configured PyPI mirror instead
# of download.pytorch.org, which stalls from this cluster (a 168MB triton
# download sat with zero bytes for 15 min). Timeout + retries so a dead
# connection fails fast instead of hanging forever.
pip install --timeout 60 --retries 5 torch==2.2.2 torchvision==0.17.2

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
# its requirements re-list torch/torchvision/opencv-python (5.x, numpy>=2):
# install only the extras with --no-deps so nothing drags numpy 2 / opencv 5 in
grep -v -i -E "opencv|^torch" "$RTDETR_REPO/rtdetr_pytorch/requirements.txt" \
    | pip install --no-deps -r /dev/stdin \
    || echo "[warn] some rtdetr requirements failed; check imports below"

# torch 2.2 is built against the numpy 1.x ABI: pin LAST, after every resolver
pip install "numpy==1.26.4"

# self-check: the exact imports the repo's transforms.py performs at load time
python - <<'EOF'
import torch, torchvision, numpy, cv2, pycocotools, yaml
from torchvision import datapoints
import torchvision.transforms.v2 as T
torchvision.disable_beta_transforms_warning()
assert cv2.imencode(".jpg", numpy.zeros((4, 4, 3), numpy.uint8))[0].size > 0
print("torch", torch.__version__, "torchvision", torchvision.__version__,
      "numpy", numpy.__version__, "cv2", cv2.__version__, "cuda", torch.cuda.is_available())
print("datapoints + transforms.v2 OK")
EOF
echo "[done] env '$ENV_NAME' ready; slurm/det_train.sh activates it automatically for MODEL=rtdetr"
