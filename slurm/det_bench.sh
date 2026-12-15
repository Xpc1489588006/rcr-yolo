#!/bin/bash
#SBATCH --job-name=det_bench
#SBATCH --partition=p3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/det_bench_%j.out
#SBATCH --error=logs/det_bench_%j.err

# Params / GFLOPs / FPS for the non-YOLO arms (TABLE IIb), measured with the
# exact tools/model_stats.py recipe via tools/benchmark_det.py. Submit with
# -w control06 so the FPS column comes from the same RTX 4090 as the YOLO arm:
#
#   sbatch -p p3 -w control06 --gres=gpu:1 slurm/det_bench.sh
#
# Benchmarks the very checkpoints det_predict.sh evaluated (best-val).
set -o pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "$PROJECT_ROOT" || exit 1
export DATA="${DATA:-datasets/coco_indoor/coco_indoor.yaml}"  # mmdet cfg reads classes from it
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
RTDETR_REPO="${RTDETR_REPO:-$HOME/src/RT-DETR}"

source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
conda activate det_cmp || { echo "ERROR: conda env det_cmp missing"; exit 3; }

FRCNN_CKPT="$(ls -t runs/det/frcnn-s0/best_coco_bbox_mAP_epoch_*.pth | head -1)"
echo "[bench] frcnn checkpoint: $FRCNN_CKPT"
python tools/benchmark_det.py --framework mmdet --name frcnn-r50-fpn \
    --config cfg/det/faster_rcnn_r50_fpn_indoor.py \
    --checkpoint "$FRCNN_CKPT" --out logs/det_bench_frcnn.csv
ST_FRCNN=$?

echo "[bench] rtdetr checkpoint: runs/det/rtdetr-s0/last.pth -> $(readlink runs/det/rtdetr-s0/last.pth)"
cd "$RTDETR_REPO/rtdetr_pytorch" || exit 1
python "$PROJECT_ROOT/tools/benchmark_det.py" --framework rtdetr --name rtdetr-r18 \
    --config configs/rtdetr/rtdetr_r18vd_indoor.yml \
    --checkpoint "$PROJECT_ROOT/runs/det/rtdetr-s0/last.pth" \
    --out "$PROJECT_ROOT/logs/det_bench_rtdetr.csv"
ST_RTDETR=$?
cd "$PROJECT_ROOT"

echo "[bench] frcnn exit=$ST_FRCNN rtdetr exit=$ST_RTDETR"
[ "$ST_FRCNN" -eq 0 ] && [ "$ST_RTDETR" -eq 0 ]
