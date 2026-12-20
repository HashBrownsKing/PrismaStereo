#!/usr/bin/env bash
# Direct server-side dataset downloader for 3090 (/mnt/sda1/liushubin/datasets).
# Strictly downloads directly on the GPU server (NEVER via SSH jump host).
# Deletes each compressed archive immediately after verified extraction to save disk space.

set -euo pipefail

DATA_ROOT="${1:-/mnt/sda1/liushubin/datasets}"
VKITTI_DIR="${DATA_ROOT}/vkitti2"
SF_DIR="${DATA_ROOT}/sceneflow"
mkdir -p "${VKITTI_DIR}" "${SF_DIR}/driving" "${SF_DIR}/monkaa"

dl_and_extract() {
    local url="$1"
    local archive="$2"
    local dest_dir="$3"
    local marker="$4"
    local tar_flags="$5"

    if [ -f "${marker}" ]; then
        echo "[SKIP] Already extracted: ${marker}"
        return 0
    fi

    echo "[DL] Fetching ${url} -> ${archive}"
    wget -c --tries=15 --timeout=30 --read-timeout=60 --progress=dot:giga -O "${archive}" "${url}"

    echo "[EXTRACT] Extracting ${archive} -> ${dest_dir}"
    tar ${tar_flags} "${archive}" -C "${dest_dir}"
    touch "${marker}"

    echo "[CLEAN] Removing archive ${archive} to conserve /mnt/sda1 disk space"
    rm -f "${archive}"
}

echo "============================================================"
echo "1/2: Virtual KITTI 2.0.3 (~15.7 GB -> ~12,756 stereo pairs)"
echo "============================================================"
dl_and_extract \
    "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_textgt.tar.gz" \
    "${VKITTI_DIR}/vkitti_2.0.3_textgt.tar.gz" \
    "${VKITTI_DIR}" \
    "${VKITTI_DIR}/.done_textgt" \
    "-xzf"

dl_and_extract \
    "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_rgb.tar" \
    "${VKITTI_DIR}/vkitti_2.0.3_rgb.tar" \
    "${VKITTI_DIR}" \
    "${VKITTI_DIR}/.done_rgb" \
    "-xf"

dl_and_extract \
    "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_depth.tar" \
    "${VKITTI_DIR}/vkitti_2.0.3_depth.tar" \
    "${VKITTI_DIR}" \
    "${VKITTI_DIR}/.done_depth" \
    "-xf"

echo "============================================================"
echo "2/2: SceneFlow Driving + Monkaa (~21,000+ stereo pairs)"
echo "============================================================"
dl_and_extract \
    "https://lmb.informatik.uni-freiburg.de/data/SceneFlowDatasets_CVPR16/Release_april16/data/Driving/raw_data/driving__frames_cleanpass.tar" \
    "${SF_DIR}/driving__frames_cleanpass.tar" \
    "${SF_DIR}/driving" \
    "${SF_DIR}/driving/.done_rgb" \
    "-xf"

dl_and_extract \
    "https://lmb.informatik.uni-freiburg.de/data/SceneFlowDatasets_CVPR16/Release_april16/data/Driving/derived_data/driving__disparity.tar.bz2" \
    "${SF_DIR}/driving__disparity.tar.bz2" \
    "${SF_DIR}/driving" \
    "${SF_DIR}/driving/.done_disp" \
    "-xjf"

dl_and_extract \
    "https://lmb.informatik.uni-freiburg.de/data/SceneFlowDatasets_CVPR16/Release_april16/data/Monkaa/raw_data/monkaa__frames_cleanpass.tar" \
    "${SF_DIR}/monkaa__frames_cleanpass.tar" \
    "${SF_DIR}/monkaa" \
    "${SF_DIR}/monkaa/.done_rgb" \
    "-xf"

dl_and_extract \
    "https://lmb.informatik.uni-freiburg.de/data/SceneFlowDatasets_CVPR16/Release_april16/data/Monkaa/derived_data/monkaa__disparity.tar.bz2" \
    "${SF_DIR}/monkaa__disparity.tar.bz2" \
    "${SF_DIR}/monkaa" \
    "${SF_DIR}/monkaa/.done_disp" \
    "-xjf"

echo "============================================================"
echo "[ALL DATASETS READY] Disk usage under ${DATA_ROOT}:"
du -sh "${VKITTI_DIR}" "${SF_DIR}"
df -h /mnt/sda1
echo "============================================================"
