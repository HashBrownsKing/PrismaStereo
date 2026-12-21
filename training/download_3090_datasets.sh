#!/usr/bin/env bash
# High-speed domestic mirror (hf-mirror.com) 16-thread parallel dataset downloader for 3090.
# Runs 100% directly on the 3090 server (ZERO SSH jump-host traffic).
# Deletes archives immediately after verified extraction to keep /mnt/sda1 disk clean.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/mnt/sda1/conda-envs/py39/bin/python}"
WORKERS="${HF_WORKERS:-16}"

DATA_ROOT="${1:-/mnt/sda1/liushubin/datasets}"
VKITTI_DIR="${DATA_ROOT}/vkitti2"
SF_DIR="${DATA_ROOT}/sceneflow"
mkdir -p "${VKITTI_DIR}" "${SF_DIR}"

fast_dl() {
    local url="$1"
    local out_file="$2"
    local fallback="${3:-}"
    if [ -n "${fallback}" ]; then
        "${PYTHON}" -u "${SCRIPT_DIR}/fast_hf_download.py" \
            --url "${url}" --fallback_url "${fallback}" --out "${out_file}" --workers "${WORKERS}" --chunk_mb 16
    else
        "${PYTHON}" -u "${SCRIPT_DIR}/fast_hf_download.py" \
            --url "${url}" --out "${out_file}" --workers "${WORKERS}" --chunk_mb 16
    fi
}

echo "======================================================================"
echo "1/3: Virtual KITTI 2.0.3 via hf-mirror.com (${WORKERS} threads, ~14.6 GB)"
echo "======================================================================"
if [ ! -f "${VKITTI_DIR}/.done_textgt" ]; then
    fast_dl \
        "https://hf-mirror.com/datasets/kronecker0122/vkitti2/resolve/main/vkitti_2.0.3_textgt.tar.gz" \
        "${VKITTI_DIR}/vkitti_2.0.3_textgt.tar.gz" \
        "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_textgt.tar.gz"
    tar -xzf "${VKITTI_DIR}/vkitti_2.0.3_textgt.tar.gz" -C "${VKITTI_DIR}"
    touch "${VKITTI_DIR}/.done_textgt"
    rm -f "${VKITTI_DIR}/vkitti_2.0.3_textgt.tar.gz"
fi

if [ ! -f "${VKITTI_DIR}/.done_rgb" ]; then
    fast_dl \
        "https://hf-mirror.com/datasets/kronecker0122/vkitti2/resolve/main/vkitti_2.0.3_rgb.tar" \
        "${VKITTI_DIR}/vkitti_2.0.3_rgb.tar" \
        "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_rgb.tar"
    echo "[EXTRACT] Extracting vkitti_2.0.3_rgb.tar ..."
    tar -xf "${VKITTI_DIR}/vkitti_2.0.3_rgb.tar" -C "${VKITTI_DIR}"
    touch "${VKITTI_DIR}/.done_rgb"
    rm -f "${VKITTI_DIR}/vkitti_2.0.3_rgb.tar"
fi

if [ ! -f "${VKITTI_DIR}/.done_depth" ]; then
    fast_dl \
        "https://hf-mirror.com/datasets/kronecker0122/vkitti2/resolve/main/vkitti_2.0.3_depth.tar" \
        "${VKITTI_DIR}/vkitti_2.0.3_depth.tar" \
        "https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_depth.tar"
    echo "[EXTRACT] Extracting vkitti_2.0.3_depth.tar ..."
    tar -xf "${VKITTI_DIR}/vkitti_2.0.3_depth.tar" -C "${VKITTI_DIR}"
    touch "${VKITTI_DIR}/.done_depth"
    rm -f "${VKITTI_DIR}/vkitti_2.0.3_depth.tar"
fi

echo "======================================================================"
echo "2/3: SceneFlow Driving via hf-mirror.com (${WORKERS} threads, ~23.1 GB)"
echo "======================================================================"
if [ ! -f "${SF_DIR}/.done_driving" ]; then
    for part in Driving_part_aa Driving_part_ab Driving_part_ac; do
        fast_dl \
            "https://hf-mirror.com/datasets/aeolusguan/SceneFlow/resolve/main/Driving/${part}" \
            "${SF_DIR}/${part}"
    done
    echo "[EXTRACT] Streaming tar extraction of Driving_part_* ..."
    (set +o pipefail; cat "${SF_DIR}"/Driving_part_* | tar -xf - -C "${SF_DIR}")
    if [ ! -d "${SF_DIR}/Driving/frames_finalpass" ] && [ ! -d "${SF_DIR}/Driving/frames_cleanpass" ]; then
        echo "[ERROR] Driving RGB directory missing after extraction!" >&2
        exit 1
    fi
    touch "${SF_DIR}/.done_driving"
    rm -f "${SF_DIR}"/Driving_part_*
fi

echo "======================================================================"
echo "3/3: SceneFlow Monkaa via hf-mirror.com (${WORKERS} threads, ~50.0 GB)"
echo "======================================================================"
if [ ! -f "${SF_DIR}/.done_monkaa" ]; then
    for part in Monkaa_part_aa Monkaa_part_ab Monkaa_part_ac Monkaa_part_ad Monkaa_part_ae; do
        fast_dl \
            "https://hf-mirror.com/datasets/aeolusguan/SceneFlow/resolve/main/Monkaa/${part}" \
            "${SF_DIR}/${part}"
    done
    echo "[EXTRACT] Streaming tar extraction of Monkaa_part_* ..."
    (set +o pipefail; cat "${SF_DIR}"/Monkaa_part_* | tar -xf - -C "${SF_DIR}")
    if [ ! -d "${SF_DIR}/Monkaa/frames_finalpass" ] && [ ! -d "${SF_DIR}/Monkaa/frames_cleanpass" ]; then
        echo "[ERROR] Monkaa RGB directory missing after extraction!" >&2
        exit 1
    fi
    touch "${SF_DIR}/.done_monkaa"
    rm -f "${SF_DIR}"/Monkaa_part_*
fi

echo "======================================================================"
echo "[ALL HF-MIRROR DATASETS READY] Disk usage under ${DATA_ROOT}:"
du -sh "${VKITTI_DIR}" "${SF_DIR}"
df -h /mnt/sda1
echo "======================================================================"
