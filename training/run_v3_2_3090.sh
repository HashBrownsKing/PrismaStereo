#!/usr/bin/env bash
# End-to-end 3090 background pipeline for PrismaStereo-V3.2 (Exp-03):
#   1) Verify existing FS-374.5M teacher cache (394 train pairs, already ready) & Middlebury-14 leak-free cache
#   2) Run 4-step GPU smoke test on v3_2 (verifies V3.1 warm-start, rich DINOv2+DPT distillation, BGPS-v3, peak VRAM)
#   3) Train PrismaStereo-V3.2 (Stage 1 -> Stage 2 -> Stage 3, 56 Epochs, BF16 AMP) on RTX 3090

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export WORK_ROOT="/mnt/sda1/liushubin"
export REPO_DIR="${WORK_ROOT}/PrismaStereo"
export DATA_ROOT="${WORK_ROOT}/datasets"
export FS_CACHE="${DATA_ROOT}/fs374_teacher_cache"
export TORCH_HOME="${WORK_ROOT}/.cache/torch"
export TMPDIR="${WORK_ROOT}/.cache/tmp"
export XDG_CACHE_HOME="${WORK_ROOT}/.cache"
export PYTHONPATH="/mnt/sda1/liushubin/ffs_remote/pydeps_py39:${REPO_DIR}:${PYTHONPATH:-}"
export PYTHON="${PYTHON:-/mnt/sda1/conda-envs/py39/bin/python}"

mkdir -p "${DATA_ROOT}" "${FS_CACHE}" "${TORCH_HOME}/hub" "${TMPDIR}" "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints/v3_2"

cd "${REPO_DIR}"
echo "[V3.2 Pipeline] Starting at $(date) on GPU=${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader

echo "[Step 1/3] Checking offline FoundationStereo-374.5M dense teacher cache..."
if [ ! -f "${FS_CACHE}/_READY.json" ]; then
    "${PYTHON}" -u "${REPO_DIR}/training/precache_fs_teacher.py" \
        --booster_cache "${DATA_ROOT}/booster_cache" \
        --public_lite_json "/mnt/sda1/liushubin/ffs_remote/data_public_lite/dataset_index.json" \
        --out_dir "${FS_CACHE}" \
        --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main" \
        --iters 24
else
    echo "[FS-Cache] Already ready at ${FS_CACHE}/_READY.json"
fi

echo "[Step 2/3] Running 4-step GPU smoke test for PrismaStereo-V3.2 (BS=4)..."
"${PYTHON}" -u "${REPO_DIR}/training/train.py" \
    --version v3_2 \
    --stage smoke_test \
    --max_disp 192 \
    --crop_h 320 \
    --crop_w 736 \
    --batch_size 4 \
    --grad_accum 1 \
    --num_workers 2 \
    --data_root "${DATA_ROOT}" \
    --fs_cache_dir "${FS_CACHE}" \
    --init_from "${REPO_DIR}/checkpoints/v3_1/best_tom.pth" \
    --save_dir "${REPO_DIR}/checkpoints/v3_2" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main"

echo "[Step 3/3] Launching full 3-Stage PrismaStereo-V3.2 Training (56 Epochs, 320x736, BF16 AMP, BS=4x4)..."
"${PYTHON}" -u "${REPO_DIR}/training/train.py" \
    --version v3_2 \
    --stage all \
    --max_disp 192 \
    --crop_h 320 \
    --crop_w 736 \
    --batch_size 4 \
    --grad_accum 4 \
    --num_workers 4 \
    --epochs_s1 6 \
    --epochs_s2 20 \
    --epochs_s3 30 \
    --lr_s1 2.5e-4 \
    --lr_s2 1.8e-4 \
    --lr_s3 1.0e-4 \
    --data_root "${DATA_ROOT}" \
    --fs_cache_dir "${FS_CACHE}" \
    --init_from "${REPO_DIR}/checkpoints/v3_1/best_tom.pth" \
    --save_dir "${REPO_DIR}/checkpoints/v3_2" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main"

echo "[V3.2 Pipeline] Completed cleanly at $(date)"
