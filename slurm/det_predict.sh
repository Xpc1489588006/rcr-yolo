#!/bin/bash
#SBATCH --job-name=det_eval
#SBATCH --partition=p3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/det_eval_%x_%A_%a.out
#SBATCH --error=logs/det_eval_%x_%A_%a.err

# Export a trained non-YOLO model's val predictions as a COCO results json,
# convert them to the evaluator-native format, and evaluate with the SAME
# Hard protocol as the YOLO arm (eval_hard.py --pred-json needs no
# ultralytics, so everything runs in the det_cmp env).
#
#   MODEL=frcnn|fcos|rtdetr SEED=SLURM_ARRAY_TASK_ID
#
#   sbatch -p p3 -w control03 --gres=gpu:NVIDIA_A40:1 --array=0 \
#     --export=ALL,MODEL=frcnn slurm/det_predict.sh
#
# Metrics append to logs/det_hard_eval.txt (v2 resume/skip tokens).
set -o pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "$PROJECT_ROOT" || exit 1
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-frcnn}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
NAME="${MODEL}-s${SEED}"
# mirror det_train.sh: short-trial work dirs carry an -eN suffix (the frcnn
# SCHED=step1x run lives in runs/det/frcnn-s0-e12; export with MAX_EPOCHS=12)
MAX_EPOCHS="${MAX_EPOCHS:-300}"
if [ "$MAX_EPOCHS" != "300" ]; then
    NAME="${NAME}-e${MAX_EPOCHS}"
fi
PROJECT="${PROJECT_ROOT}/runs/det"
WORKDIR="$PROJECT/$NAME"
DATA="${DATA:-datasets/coco_indoor/coco_indoor.yaml}"
export DATA  # cfg/det/*.py read classes + dataset root from this yaml at import time
DATA_ROOT="$(cd "$(dirname "$DATA")" && pwd)"
RTDETR_REPO="${RTDETR_REPO:-$HOME/src/RT-DETR}"
OUT_FILE="${OUT_FILE:-$PROJECT_ROOT/logs/det_hard_eval.txt}"

# regenerate the read_base() target for the mmdet configs (same as det_train.sh)
python - "$DATA" > "cfg/det/base_indoor.py.$$" <<'EOF'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
root = d['path'].rstrip('/') + '/'
print(f"data_root = {root!r}")
print(f"classes = {tuple(d['names'])!r}")
print(f"num_classes = {len(d['names'])}")
EOF
mv -f "cfg/det/base_indoor.py.$$" cfg/det/base_indoor.py

echo "============================================"
echo "  Non-YOLO eval - MODEL=${MODEL} seed=${SEED}"
echo "============================================"

source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
ENV_NAME="$([ "$MODEL" = "rtdetr" ] && echo det_rtdet || echo det_cmp)"
conda activate "$ENV_NAME" 2>/dev/null || { echo "ERROR: conda env $ENV_NAME missing"; exit 3; }

case "$MODEL" in
frcnn)  CFG="cfg/det/faster_rcnn_r50_fpn_indoor.py" ;;
fcos)   CFG="cfg/det/fcos_r50_fpn_indoor.py" ;;
rtdetr) ;;
*) echo "ERROR: MODEL must be frcnn|fcos|rtdetr (got $MODEL)"; exit 2 ;;
esac

if [ "$MODEL" = "rtdetr" ]; then
    CKPT="$WORKDIR/last.pth"
    [ -f "$CKPT" ] || CKPT=$(ls -t "$WORKDIR"/checkpoint*.pth 2>/dev/null | head -1)
    RAW="$WORKDIR/results.json"
    cd "$RTDETR_REPO/rtdetr_pytorch" || exit 1
    python "$PROJECT_ROOT/cfg/det/rtdetr_export.py" \
        --config configs/rtdetr/rtdetr_r18vd_indoor.yml \
        --checkpoint "$CKPT" --out "$RAW"
    ST=$?
    cd "$PROJECT_ROOT"
else
    CKPT=$(ls -t "$WORKDIR"/best_coco_bbox_mAP_epoch_*.pth 2>/dev/null | head -1)
    [ -n "$CKPT" ] || CKPT="$WORKDIR/epoch_${MAX_EPOCHS}.pth"
    echo "[$NAME] evaluating checkpoint: $CKPT"
    RAW="$WORKDIR/preds.bbox.json"
    # pip-installed mmdet ships its test tool under mmdet/.mim/tools (no
    # `mmdet` console script). Call it directly: `mim test mmdet CFG CKPT`
    # dropped the checkpoint positional in this mim version (job 25110 hit
    # "You must specify the checkpoint path"), whereas mim train/test only
    # spawn this very script with the same arguments.
    MMDET_TOOLS="$(python -c 'import mmdet, os; print(os.path.join(os.path.dirname(mmdet.__file__), ".mim", "tools"))')"
    python "$MMDET_TOOLS/test.py" "$CFG" "$CKPT" \
        --work-dir "$WORKDIR" --launcher none \
        --cfg-options test_dataloader.dataset.ann_file="annotations/val.json" \
                      test_dataloader.dataset.data_root="$DATA_ROOT/" \
                      test_evaluator.ann_file="$DATA_ROOT/annotations/val.json" \
                      test_evaluator.format_only=True \
                      test_evaluator.outfile_prefix="$WORKDIR/preds"
    ST=$?
fi
[ "$ST" -eq 0 ] || { echo "[$NAME] inference/export failed ($ST)"; exit "$ST"; }
[ -f "$RAW" ] || { echo "[$NAME] raw results json missing: $RAW"; exit 4; }

# standard COCO results -> evaluator-native json -> Hard protocol (v2)
python tools/convert_coco_results.py \
    --results "$RAW" \
    --ann "$DATA_ROOT/annotations/val.json" \
    --names "$DATA" \
    --out "$WORKDIR/preds.evaljson" \
&& python eval_hard.py \
    --pred-json "$WORKDIR/preds.evaljson" \
    --data "$DATA" \
    --name "$NAME" --out "$OUT_FILE" | tee -a "$OUT_FILE"
STATUS=$?

echo "[$NAME] eval exit code: $STATUS"
exit "$STATUS"
