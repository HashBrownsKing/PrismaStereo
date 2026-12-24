"""Pure-Python/NumPy/PIL disparity & depth I/O utilities (zero cv2/imageio dependency)."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
from PIL import Image


def read_pfm_stream(f: BinaryIO, name: str = "<stream>") -> np.ndarray:
    """Read a binary PFM disparity stream into a float32 (H, W) array."""
    header = f.readline().decode("ascii").rstrip()
    if header == "PF":
        color = True
    elif header == "Pf":
        color = False
    else:
        raise ValueError(f"Not a valid PFM file: {name} (header={header!r})")

    dim_line = f.readline().decode("ascii")
    while dim_line.startswith("#"):
        dim_line = f.readline().decode("ascii")
    dim_match = re.match(r"^(\d+)\s+(\d+)\s*$", dim_line)
    if not dim_match:
        raise ValueError(f"Malformed PFM dimension line in {name}: {dim_line!r}")
    width, height = int(dim_match.group(1)), int(dim_match.group(2))

    scale = float(f.readline().decode("ascii").rstrip())
    endian = "<" if scale < 0 else ">"
    data = np.frombuffer(f.read(), dtype=endian + "f")

    shape = (height, width, 3) if color else (height, width)
    arr = np.reshape(data, shape)
    arr = np.flipud(arr)
    if color:
        arr = arr[..., 0]
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr[~np.isfinite(arr)] = 0.0
    arr[arr < 0.0] = 0.0
    return arr


def read_pfm_bytes(raw: bytes, name: str = "<bytes>") -> np.ndarray:
    """Read raw PFM bytes (e.g. from a ZipFile member) into a float32 (H, W) array."""
    return read_pfm_stream(io.BytesIO(raw), name=name)


def read_pfm(path: Union[str, Path]) -> np.ndarray:
    """Read a binary PFM disparity file into a float32 (H, W) array."""
    with open(path, "rb") as f:
        return read_pfm_stream(f, name=str(path))


def read_kitti_disp(path: Union[str, Path]) -> np.ndarray:
    """Read a KITTI 16-bit PNG disparity file (disparity = raw_uint16 / 256.0)."""
    raw = np.array(Image.open(path), dtype=np.float32)
    disp = raw / 256.0
    disp[~np.isfinite(disp)] = 0.0
    disp[disp < 0.0] = 0.0
    return np.ascontiguousarray(disp, dtype=np.float32)


def vkitti2_depth_to_disp(
    depth_png_path: Union[str, Path],
    fx: float = 725.0087,
    baseline_cm: float = 53.2725,
) -> np.ndarray:
    """Convert Virtual KITTI 2 uint16 depth PNG (centimeters) into stereo disparity (pixels)."""
    depth_cm = np.array(Image.open(depth_png_path), dtype=np.float32)
    valid = (depth_cm > 0.0) & (depth_cm < 65535.0)
    disp = np.zeros_like(depth_cm, dtype=np.float32)
    disp[valid] = (fx * baseline_cm) / depth_cm[valid]
    disp[~np.isfinite(disp)] = 0.0
    return np.ascontiguousarray(disp, dtype=np.float32)


def read_rgb_uint8(path: Union[str, Path]) -> np.ndarray:
    """Read RGB image into uint8 (H, W, 3) NumPy array via PIL."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)
