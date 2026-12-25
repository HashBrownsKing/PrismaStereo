#!/usr/bin/env bash
# End-to-end 3090 background pipeline for PrismaStereo-V3.3 (Exp-04, Comprehensive SOTA Push):
#   1) Ensure pretrained DINOv3 ConvNeXt-Tiny weights & extended FS-374.5M teacher cache (Booster + PublicLite + MB14 = 460 pairs)
#   2) Run 4-step GPU smoke test on v3_3 (verifies DINOv3 backbone, DepthAnything-ViT-L, EMA, tom_mask=-100, peak VRAM)
#   3) Launch full 4-Stage PrismaStereo-V3.3 Training (60 Epochs: S1=6, S2=18, S3=26 @ 320x736 + S4=10 HR @ 416x768, BF16 AMP, EMA)

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WORK_ROOT="/mnt/sda1/liushubin"
export REPO_DIR="${WORK_ROOT}/PrismaStereo"
export DATA_ROOT="${WORK_ROOT}/datasets"
export FS_CACHE="${DATA_ROOT}/fs374_teacher_cache"
export PRETRAINED_DIR="${WORK_ROOT}/.cache/pretrained"
export DINOV3_CKPT="${PRETRAINED_DIR}/convnext_tiny_dinov3_lvd1689m.bin"
export VITL_CACHE="${PRETRAINED_DIR}/depth_anything_v2_vitl_fp16.pth"
export TORCH_HOME="${WORK_ROOT}/.cache/torch"
export TMPDIR="${WORK_ROOT}/.cache/tmp"
export XDG_CACHE_HOME="${WORK_ROOT}/.cache"
export PYTHONPATH="/mnt/sda1/liushubin/ffs_remote/pydeps_py39:${REPO_DIR}:${PYTHONPATH:-}"
export PYTHON="${PYTHON:-/mnt/sda1/conda-envs/py39/bin/python}"

mkdir -p "${DATA_ROOT}" "${FS_CACHE}" "${PRETRAINED_DIR}" "${TORCH_HOME}/hub" "${TMPDIR}" "${REPO_DIR}/logs" "${REPO_DIR}/checkpoints/v3_3"

cd "${REPO_DIR}"
echo "[V3.3 Pipeline] Starting at $(date) on GPU=${CUDA_VISIBLE_DEVICES}"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader

echo "[Step 1/3] Checking pretrained DINOv3 ConvNeXt-Tiny & extended FS-374.5M teacher cache (incl. Middlebury-14)..."
if [ ! -f "${DINOV3_CKPT}" ]; then
    curl -L --connect-timeout 20 -o "${DINOV3_CKPT}" \
        "https://hf-mirror.com/timm/convnext_tiny.dinov3_lvd1689m/resolve/main/pytorch_model.bin"
fi
ls -lh "${DINOV3_CKPT}"

"${PYTHON}" -u "${REPO_DIR}/training/precache_fs_teacher.py" \
    --booster_cache "${DATA_ROOT}/booster_cache" \
    --public_lite_json "/mnt/sda1/liushubin/ffs_remote/data_public_lite/dataset_index.json" \
    --mb14_cache "${DATA_ROOT}/middlebury14_train_cache" \
    --out_dir "${FS_CACHE}" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main" \
    --iters 24

echo "[Step 2/3] Running 4-step GPU smoke test for PrismaStereo-V3.3 (BS=3 @ 320x736)..."
"${PYTHON}" -u "${REPO_DIR}/training/train.py" \
    --version v3_3 \
    --stage smoke_test \
    --max_disp 192 \
    --crop_h 320 \
    --crop_w 736 \
    --batch_size 3 \
    --grad_accum 1 \
    --num_workers 2 \
    --data_root "${DATA_ROOT}" \
    --fs_cache_dir "${FS_CACHE}" \
    --pretrained_backbone "${DINOV3_CKPT}" \
    --backbone_lr_mult 0.25 \
    --use_ema \
    --ema_decay 0.999 \
    --teacher_encoder vitl \
    --vitl_cache_path "${VITL_CACHE}" \
    --save_dir "${REPO_DIR}/checkpoints/v3_3" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main"

echo "[Step 3/3] Launching full 4-Stage PrismaStereo-V3.3 Training (60 Epochs, EMA + BF16 AMP, S1-S3 BS=3x6 @ 320x736 + S4 HR BS=2x8 @ 416x768)..."
"${PYTHON}" -u "${REPO_DIR}/training/train.py" \
    --version v3_3 \
    --stage all \
    --max_disp 192 \
    --crop_h 320 \
    --crop_w 736 \
    --batch_size 3 \
    --grad_accum 6 \
    --hr_crop_h 416 \
    --hr_crop_w 768 \
    --hr_batch_size 2 \
    --hr_grad_accum 8 \
    --num_workers 4 \
    --epochs_s1 6 \
    --epochs_s2 18 \
    --epochs_s3 26 \
    --epochs_s4 10 \
    --lr_s1 3.0e-4 \
    --lr_s2 2.0e-4 \
    --lr_s3 1.0e-4 \
    --lr_s4 4.0e-5 \
    --backbone_lr_mult 0.25 \
    --use_ema \
    --ema_decay 0.999 \
    --teacher_encoder vitl \
    --vitl_cache_path "${VITL_CACHE}" \
    --data_root "${DATA_ROOT}" \
    --fs_cache_dir "${FS_CACHE}" \
    --pretrained_backbone "${DINOV3_CKPT}" \
    --save_dir "${REPO_DIR}/checkpoints/v3_3" \
    --dinov2_repo "${TORCH_HOME}/hub/facebookresearch_dinov2_main"

echo "[V3.3 Pipeline] Completed cleanly at $(date)"
