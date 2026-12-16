#!/bin/bash
#SBATCH --job-name=det_cmp
#SBATCH --partition=p3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=168:00:00
#SBATCH --output=logs/det_train_%x_%A_%a.out
#SBATCH --error=logs/det_train_%x_%A_%a.err

# Non-YOLO comparison arm -- unified 300-epoch protocol on coco_indoor.
#   MODEL=frcnn|fcos|rtdetr  SEED=SLURM_ARRAY_TASK_ID (0/1/2 = s0/s1/s2)
#
# Optional 24GB-GPU (control06 RTX 4090) fallbacks; unset = unified protocol:
#   BATCH=16            rtdetr: training batch_size (AdamW lr 1e-4
#                       is calibrated for 16, so lr stays); mmdet: physical batch
#   ACCUM=2             mmdet only: gradient accumulation steps, so
#                       BATCH=32 ACCUM=2 == effective batch 64 with unchanged lr
#   On a 48GB A40 (control03) leave both unset -- every arm runs a true batch 64.
#
# Smoke test (1 epoch) before committing to 300:
#   sbatch -p p3 -w control03 --gres=gpu:NVIDIA_A40:1 --cpus-per-task=8 \
#     --mem=64G --time=02:00:00 --array=0 \
#     --export=ALL,MODEL=frcnn,MAX_EPOCHS=1 slurm/det_train.sh
#   SCHED=step1x        frcnn only: mmdet's native 1x recipe (12 epochs, step LR
#                       x0.1 at [8, 11]) as the native-length reference for the
#                       300-epoch cosine run -> runs/det/frcnn-s0-e12
#
# Full runs (s0 first; add seeds after sanity-checking):
#   sbatch -p p3 -w control03 --gres=gpu:NVIDIA_A40:1 --array=0 \
#     --export=ALL,MODEL=frcnn slurm/det_train.sh
#   sbatch ... --export=ALL,MODEL=fcos  slurm/det_train.sh
#   sbatch ... --export=ALL,MODEL=rtdetr slurm/det_train.sh
#
# After all three models finish, export + evaluate: slurm/det_predict.sh
set -o pipefail
# Raise the fd ceiling for torch DataLoader worker communication (the rtdetr
# ancdata crashes); no-op when the hard limit is already lower.
ulimit -n 65535 2>/dev/null || true

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "$PROJECT_ROOT" || exit 1
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1  # show RT-DETR iteration logs as they are printed

MODEL="${MODEL:-frcnn}"
SEED="${SLURM_ARRAY_TASK_ID:-0}"
NAME="${MODEL}-s${SEED}"
PROJECT="${PROJECT_ROOT}/runs/det"
DATA="${DATA:-datasets/coco_indoor/coco_indoor.yaml}"
export DATA  # cfg/det/*.py read classes + dataset root from this yaml at import time
DATA_ROOT="$(cd "$(dirname "$DATA")" && pwd)"
RTDETR_REPO="${RTDETR_REPO:-$HOME/src/RT-DETR}"
# Optional commit/tag of lyuwenyu/RT-DETR to pin. The current main needs
# torchvision>=0.19 ('datapoints'), incompatible with the torch 2.1 /
# torchvision 0.16 / mmcv 2.1.0 stack; the 2024 code is the R18 paper recipe.
RTDETR_REF="${RTDETR_REF:-}"
# SCHED=step1x (frcnn only) runs mmdet's native 1x recipe: 12 epochs, step LR.
if [ "${SCHED:-cosine}" = "step1x" ] && [ -z "${MAX_EPOCHS:-}" ]; then
    MAX_EPOCHS=12
fi
MAX_EPOCHS="${MAX_EPOCHS:-300}"   # 1 for the smoke test
export MAX_EPOCHS  # rtdetr_train.py overrides the official YAML's epoches
# Short trials must not write a completion sentinel into a formal run.
if [ "$MAX_EPOCHS" != "300" ]; then
    NAME="${NAME}-e${MAX_EPOCHS}"
fi
BATCH="${BATCH:-}"                # see header: 24GB fallback, unset = config default
ACCUM="${ACCUM:-}"               # mmdet gradient accumulation steps

echo "============================================"
echo "  Non-YOLO comparison - MODEL=${MODEL} seed=${SEED}"
echo "============================================"
echo "GPU:   $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || scontrol show job "$SLURM_JOB_ID" | grep -o 'gres=[^ ]*')"
echo "Job:   ${SLURM_JOB_ID} (array ${SEED})"
echo "Data:  ${DATA}"
echo "Batch: ${BATCH:-config default}  Accum: ${ACCUM:-off}  MaxEpochs: ${MAX_EPOCHS}  Sched: ${SCHED:-cosine}"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

mkdir -p logs "$PROJECT"

source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null
# RT-DETR uses torch 2.0.1 / torchvision 0.15.2 for the official beta transforms;
# the mmdet arms stay on det_cmp.
ENV_NAME="$([ "$MODEL" = "rtdetr" ] && echo det_rtdet || echo det_cmp)"
conda activate "$ENV_NAME" 2>/dev/null || { echo "ERROR: conda env $ENV_NAME missing (run slurm/det_env_setup.sh / slurm/det_env_rtdet.sh)"; exit 3; }

# Node gate: slurm can start this job on a node whose driver is mid-update
# (control06 2026-12-04: NVML "Driver/library version mismatch", CUDA Error
# 804, GPUs show as free). Poll CUDA readiness before touching the model so
# the job parks here instead of crash-looping; training starts by itself once
# the node is usable. Pair with `sbatch --requeue` to also survive the fix
# reboot. CUDA_WAIT_TIMEOUT=0 disables the gate.
CUDA_WAIT_TIMEOUT="${CUDA_WAIT_TIMEOUT:-24}"
if [ "$CUDA_WAIT_TIMEOUT" -gt 0 ] 2>/dev/null; then
    waited=0
    until python -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; do
        if [ "$waited" -ge $((CUDA_WAIT_TIMEOUT * 3600)) ]; then
            echo "ERROR: CUDA still unavailable after ${CUDA_WAIT_TIMEOUT}h on $(hostname) (driver not fixed?), giving up"
            exit 7
        fi
        if [ "$waited" -eq 0 ]; then
            echo "[$NAME] CUDA unavailable on $(hostname); parking up to ${CUDA_WAIT_TIMEOUT}h until the driver works..."
        elif [ $((waited % 3600)) -eq 0 ]; then
            echo "[$NAME] still parked on $(hostname), $((waited / 3600))h..."
        fi
        sleep 300
        waited=$((waited + 300))
    done
    if [ "$waited" -gt 0 ]; then
        echo "[$NAME] CUDA available again after $((waited / 60)) min; starting training"
    fi
fi

if [ ! -f "$DATA" ]; then
    echo "ERROR: data yaml not found: $DATA"
    exit 1
fi
grep -q "^path: $DATA_ROOT$" "$DATA" || sed -i "s|^path: .*|path: $DATA_ROOT|" "$DATA"

# Dataset metadata for the mmdet configs: mmengine forbids plain `import` in
# config files, so the YOLO yaml's names + root are materialized here and the
# configs pull them in via `with read_base(): from .base_indoor import ...`
# (mmengine resolves `.base_indoor` to <config dir>/base_indoor.py).
# Written per-process then renamed so concurrent array members never interleave.
python - "$DATA" > "cfg/det/base_indoor.py.$$" <<'EOF'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
root = d['path'].rstrip('/') + '/'
print(f"data_root = {root!r}")
print(f"classes = {tuple(d['names'])!r}")
print(f"num_classes = {len(d['names'])}")
EOF
mv -f "cfg/det/base_indoor.py.$$" cfg/det/base_indoor.py
echo "[$NAME] dataset meta: $(tail -1 cfg/det/base_indoor.py) root=$DATA_ROOT"

# COCO annotations for mmdet/RT-DETR (category_id = 1 + YOLO class index).
# Double-checked flock: array members start together and must not race the
# same json write (the builder also writes atomically as a second guard).
if [ ! -f "$DATA_ROOT/annotations/val.json" ]; then
    exec 9>"$PROJECT/.ann.lock"
    flock 9
    if [ ! -f "$DATA_ROOT/annotations/val.json" ]; then
        python tools/build_coco_ann_from_yolo.py --data "$DATA" --splits train val
    fi
    flock -u 9
fi

if [ "$MODEL" = "rtdetr" ]; then
    python tools/prepare_rtdetr_annotations.py --data-root "$DATA_ROOT" \
        || { echo "ERROR: RT-DETR annotation preparation failed"; exit 6; }
fi

WORKDIR="$PROJECT/$NAME"
if [ -f "$WORKDIR/.done" ]; then
    echo "[$NAME] already complete (.done), skipping"
    exit 0
fi
RESUME_FLAG=""
if [ "${RESUME:-0}" = "1" ]; then
    RESUME_FLAG="--resume"
    echo "[$NAME] resuming"
fi

case "$MODEL" in
frcnn)  CFG="cfg/det/faster_rcnn_r50_fpn_indoor.py" ;;
fcos)   CFG="cfg/det/fcos_r50_fpn_indoor.py" ;;
rtdetr) ;;
*) echo "ERROR: MODEL must be frcnn|fcos|rtdetr (got $MODEL)"; exit 2 ;;
esac
if [ "${SCHED:-cosine}" = "step1x" ]; then
    [ "$MODEL" = "frcnn" ] || { echo "ERROR: SCHED=step1x only supports MODEL=frcnn (got $MODEL)"; exit 2; }
    CFG="cfg/det/faster_rcnn_r50_fpn_indoor_1x.py"
fi

if [ "$MODEL" = "rtdetr" ]; then
    # stage our yml into the official repo (placeholders -> absolute paths).
    # Check for the real payload, not the top dir: an earlier run's mkdir -p
    # left an empty rtdetr_pytorch/configs/ shell here and the clone was skipped.
    if [ ! -d "$RTDETR_REPO/rtdetr_pytorch/src" ]; then
        rm -rf "$RTDETR_REPO"
        # full history (no --depth) so RTDETR_REF can pin any commit
        git clone https://github.com/lyuwenyu/RT-DETR.git "$RTDETR_REPO" \
            || git clone git@github.com:lyuwenyu/RT-DETR.git "$RTDETR_REPO" \
            || { echo "ERROR: RT-DETR clone failed (GitHub unreachable?)"; exit 5; }
    fi
    if [ -n "$RTDETR_REF" ]; then
        git -C "$RTDETR_REPO" checkout -q "$RTDETR_REF" \
            || { echo "ERROR: cannot checkout RTDETR_REF=$RTDETR_REF"; exit 5; }
        echo "[$NAME] RT-DETR pinned to $RTDETR_REF: $(git -C "$RTDETR_REPO" log --oneline -1)"
    fi
    mkdir -p "$RTDETR_REPO/rtdetr_pytorch/configs/dataset"
    # num_classes must match the yaml's vocabulary (COCO-indoor is the paper's
    # 45 indoor categories; never hardcode): the staged yml gets it substituted
    NUM_CLASSES=$(python -c "import yaml,sys; print(len(yaml.safe_load(open(sys.argv[1]))['names']))" "$DATA")
    echo "[$NAME] staging RT-DETR config: data_root=$DATA_ROOT num_classes=$NUM_CLASSES"
    if [ -n "$BATCH" ]; then
        sed -e "s|__DATA_ROOT__|$DATA_ROOT|g" \
            -e "s|__NUM_CLASSES__|$NUM_CLASSES|g" \
            -e "s|batch_size: 64|batch_size: $BATCH|g" \
            cfg/det/rtdetr_r18_indoor/indoor_detection.yml \
            > "$RTDETR_REPO/rtdetr_pytorch/configs/dataset/indoor_detection.yml"
    else
        sed -e "s|__DATA_ROOT__|$DATA_ROOT|g" \
            -e "s|__NUM_CLASSES__|$NUM_CLASSES|g" \
            cfg/det/rtdetr_r18_indoor/indoor_detection.yml \
            > "$RTDETR_REPO/rtdetr_pytorch/configs/dataset/indoor_detection.yml"
    fi
    grep -E "^(num_classes|remap_mscoco_category):" "$RTDETR_REPO/rtdetr_pytorch/configs/dataset/indoor_detection.yml"
    cp cfg/det/rtdetr_r18_indoor/rtdetr_r18vd_indoor.yml \
        "$RTDETR_REPO/rtdetr_pytorch/configs/rtdetr/"
    cd "$RTDETR_REPO/rtdetr_pytorch" || exit 1
    # Auto-retry: jobs 23870/23965 both died at an epoch-boundary worker respawn
    # (fd-passing "received 0 items of ancdata", ~every 7-8 epochs). rtdetr_train.py
    # now defaults DataLoaders to persistent_workers (root fix; the file_system
    # sharing strategy is NOT viable here -- /dev/shm is only 64MB); this wrapper
    # additionally resumes any residual transient crash from the rolling
    # checkpoint.pth so a 6-day run survives unattended instead of dying for the
    # night. A truly fresh start requires deleting $WORKDIR/checkpoint.pth.
    RT_ATTEMPTS="${RT_ATTEMPTS:-30}"
    TRAIN_STATUS=1
    for attempt in $(seq 1 "$RT_ATTEMPTS"); do
        RESUME_ARGS=()
        [ -f "$WORKDIR/checkpoint.pth" ] && RESUME_ARGS=(--resume "$WORKDIR/checkpoint.pth")
        python "$PROJECT_ROOT/cfg/det/rtdetr_train.py" \
            --config configs/rtdetr/rtdetr_r18vd_indoor.yml \
            --seed "$SEED" --output-dir "$WORKDIR" --use-amp \
            "${RESUME_ARGS[@]}"
        TRAIN_STATUS=$?
        [ "$TRAIN_STATUS" -eq 0 ] && break
        echo "[$NAME] attempt $attempt/$RT_ATTEMPTS failed with exit code $TRAIN_STATUS"
        sleep 60
    done
else
    # mmdet arm: epochs configurable for the smoke run, seed via cfg-options;
    # BATCH/ACCUM are injected only when set (empty array expands to nothing)
    EXTRA_OPTS=()
    [ -n "$BATCH" ] && EXTRA_OPTS+=("train_dataloader.batch_size=$BATCH")
    [ -n "$ACCUM" ] && EXTRA_OPTS+=("optim_wrapper.accumulative_counts=$ACCUM")
    # pip-installed mmdet ships its trainer under mmdet/.mim/tools and exposes
    # it through the mim CLI; there is no `mmdet` console script.
    # Same retry harness as the rtdetr arm: the shared /data filesystem threw
    # OSError 5 (EIO) mid-write at epoch 286 of the s0 run (job 24266), so a
    # transient storage hiccup must resume from the last epoch_N.pth instead
    # of ending the job. --resume is re-armed automatically once a checkpoint
    # exists, so a retry heals even when the job was submitted without RESUME=1.
    MM_ATTEMPTS="${MM_ATTEMPTS:-10}"
    # the 1x config's MultiStepLR has no T_max; only the cosine recipe does
    SCHED_OPTS=(train_cfg.max_epochs="$MAX_EPOCHS" param_scheduler.1.T_max="$MAX_EPOCHS" param_scheduler.1.end="$MAX_EPOCHS")
    if [ "${SCHED:-cosine}" = "step1x" ]; then
        SCHED_OPTS=(train_cfg.max_epochs="$MAX_EPOCHS" param_scheduler.1.end="$MAX_EPOCHS")
    fi
    TRAIN_STATUS=1
    for attempt in $(seq 1 "$MM_ATTEMPTS"); do
        if [ -z "$RESUME_FLAG" ] && ls "$WORKDIR"/epoch_*.pth >/dev/null 2>&1; then
            RESUME_FLAG="--resume"
            echo "[$NAME] checkpoint found in work dir, re-arming --resume"
        fi
        mim train mmdet "$CFG" \
            --work-dir "$WORKDIR" $RESUME_FLAG \
            --cfg-options "${SCHED_OPTS[@]}" \
                          randomness.seed="$SEED" \
                          "${EXTRA_OPTS[@]}"
        TRAIN_STATUS=$?
        [ "$TRAIN_STATUS" -eq 0 ] && break
        echo "[$NAME] attempt $attempt/$MM_ATTEMPTS failed with exit code $TRAIN_STATUS"
        sleep 120
    done
fi

if [ "$TRAIN_STATUS" -eq 0 ]; then
    touch "$WORKDIR/.done"
    echo "[$NAME] completed successfully"
else
    echo "[$NAME] failed with exit code $TRAIN_STATUS"
fi
exit "$TRAIN_STATUS"
