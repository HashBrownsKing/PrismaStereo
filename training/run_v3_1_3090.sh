#!/usr/bin/env bash
# End-to-end 3090 background pipeline for PrismaStereo-V3.1 (Ordinary + Non-Lambertian SOTA):
#   1) Pre-cache offline FoundationStereo-374.5M dense teacher labels on train splits ONLY (~4 min)
#   2) Run 4-step GPU smoke test on v3_1 (verifies warm-start, FS-cache, BF16 loss, peak VRAM)
#   3) Train PrismaStereo-V3.1 (Stage 1 -> Stage 2 -> Stage 3, 60 Epochs) on RTX 3090 GPU 0

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WORK_ROOT="/mnt/sda1/liushubin"
export REPO_DIR="${WORK_ROOT}/PrismaStereo"
export DATA_ROOT="${WORK_ROOT}/datasets"
export FS_CACHE="${DATA_ROOT}/fs374_teacher_cache"
export TORCH_HOME="${WORK_ROOT}/.cache/torch"
export TMPDIR="${WORK_ROOT}/.cache/tmp"
export XDG_CACHE_HOME="${WORK_ROOT}/.cache"
export PYTHONPATH="/mnt/sda1/liushubin/ffs_remote/pydeps_py39:${REPO_DIR}:${PYTHONPATH:-}"
export PYTHON="${PYTHON:-/mnt/sda1/conda-envs/py39/bin/python}"

mkdir -p "${DATA_ROOT}" "${FS_CACHE}" "${TORCH_HOME}/hub" "${TMPDIR}" "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints/v3_1"

cd "${REPO_DIR}"
echo "[V3.1 Pipeline] Starting at $(date) on GPU=${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total --format=csv,noheader

echo "[Step 1/3] Pre-caching FoundationStereo-374.5M dense teacher disparities (train splits only)..."
"${PYTHON}" -u "${REPO_DIR}/training/precache_fs_teacher.py" \
    --booster_cache "${DATA_ROOT}/booster_cache" \
    --public_lite_json "/mnt/sda1/liushubin/ffs_remote/data_public_lite/dataset_index.json" \
    --out_dir "${FS_CACHE}" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main" \
    --iters 24

echo "[Step 2/3] Running 4-step GPU smoke test for PrismaStereo-V3.1..."
"${PYTHON}" -u "${REPO_DIR}/training/train.py" \
    --version v3_1 \
    --stage smoke_test \
    --max_disp 192 \
    --crop_h 320 \
    --crop_w 736 \
    --batch_size 6 \
    --grad_accum 1 \
    --num_workers 2 \
    --data_root "${DATA_ROOT}" \
    --fs_cache_dir "${FS_CACHE}" \
    --init_from "${REPO_DIR}/checkpoints/v3/best_tom.pth" \
    --save_dir "${REPO_DIR}/checkpoints/v3_1" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main"

echo "[Step 3/3] Launching full 3-Stage PrismaStereo-V3.1 Training (60 Epochs, 320x736, BF16 AMP)..."
"${PYTHON}" -u "${REPO_DIR}/training/train.py" \
    --version v3_1 \
    --stage all \
    --max_disp 192 \
    --crop_h 320 \
    --crop_w 736 \
    --batch_size 6 \
    --grad_accum 3 \
    --num_workers 4 \
    --epochs_s1 8 \
    --epochs_s2 22 \
    --epochs_s3 30 \
    --lr_s1 3.5e-4 \
    --lr_s2 2.0e-4 \
    --lr_s3 1.0e-4 \
    --data_root "${DATA_ROOT}" \
    --fs_cache_dir "${FS_CACHE}" \
    --init_from "${REPO_DIR}/checkpoints/v3/best_tom.pth" \
    --save_dir "${REPO_DIR}/checkpoints/v3_1" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main"

echo "[V3.1 Pipeline] Completed cleanly at $(date)"
