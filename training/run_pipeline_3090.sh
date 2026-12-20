#!/usr/bin/env bash
# End-to-end 3090 background pipeline:
#   1) Cache all 38 Booster scenes at Quarter res (752x1028)
#   2) Download & extract VKITTI2 + SceneFlow (Driving + Monkaa) directly on 3090
#   3) Train PrismaStereo-V3 (Stage 1 -> Stage 2 -> Stage 3) on RTX 3090 GPU 0

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WORK_ROOT="/mnt/sda1/liushubin"
export REPO_DIR="${WORK_ROOT}/PrismaStereo"
export DATA_ROOT="${WORK_ROOT}/datasets"
export TORCH_HOME="${WORK_ROOT}/.cache/torch"
export TMPDIR="${WORK_ROOT}/.cache/tmp"
export XDG_CACHE_HOME="${WORK_ROOT}/.cache"
export PYTHON="${PYTHON:-/mnt/sda1/conda-envs/py39/bin/python}"

mkdir -p "${DATA_ROOT}" "${TORCH_HOME}/hub" "${TMPDIR}" "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints/v3"

# Ensure offline DINOv2 hub repo exists in liushubin's writable cache
if [ ! -d "${TORCH_HOME}/hub/facebookresearch_dinov2_main" ] && [ -d "/mnt/sda1/zhangtianxin/data/torch/hub/facebookresearch_dinov2_main" ]; then
    cp -r /mnt/sda1/zhangtianxin/data/torch/hub/facebookresearch_dinov2_main "${TORCH_HOME}/hub/"
fi

cd "${REPO_DIR}"
echo "[Pipeline] Starting at $(date) on GPU=${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

echo "[Step 1/3] Caching all 38 Booster scenes at Quarter resolution (752x1028)..."
"${PYTHON}" -c "from training.datasets import prepare_booster_cache; prepare_booster_cache('/mnt/sda1/zhangtianxin/data/booster/gt/train/balanced', '${DATA_ROOT}/booster_cache'); print('[Booster Cache] Ready!')"

echo "[Step 2/3] Downloading approved synthetic datasets (VKITTI2 + SceneFlow Driving/Monkaa) directly on 3090..."
bash "${REPO_DIR}/training/download_3090_datasets.sh" "${DATA_ROOT}"

echo "[Step 3/3] Launching 3-Stage PrismaStereo-V3 Training (320x736, max_disp=192, BF16 AMP)..."
"${PYTHON}" -u "${REPO_DIR}/training/train.py" \
    --version v3 \
    --stage all \
    --max_disp 192 \
    --crop_h 320 \
    --crop_w 736 \
    --batch_size 8 \
    --grad_accum 2 \
    --num_workers 4 \
    --epochs_s1 16 \
    --epochs_s2 24 \
    --epochs_s3 30 \
    --data_root "${DATA_ROOT}" \
    --save_dir "${REPO_DIR}/checkpoints/v3" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main"

echo "[Pipeline] Completed at $(date)"
