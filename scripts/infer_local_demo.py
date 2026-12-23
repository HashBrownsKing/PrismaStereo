#!/usr/bin/env python3
"""Local Stereo Inference & Side-by-Side Visualization Demo for PrismaStereo-V3 / V3.1.

Usage:
  1) Batch visual comparison over local demo_samples/ (default):
       python scripts/infer_local_demo.py
  2) Custom stereo image pair:
       python scripts/infer_local_demo.py --left path/to/left.png --right path/to/right.png \
           --version v3_1 --ckpt checkpoints/v3_1/best_deploy.pth --out_dir demo_outputs
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from versions.v3_1_sota_planar_gru import PrismaStereoV31, PrismaV31Config
from versions.v3_planar_scan_mirror import PrismaStereoV3, PrismaV3Config


def colorize_disparity(disp: np.ndarray, vmin: float = 0.0, vmax: Optional[float] = None) -> np.ndarray:
    """Fast pure-NumPy Turbo-like perceptual colormap (no matplotlib required)."""
    valid = np.isfinite(disp) & (disp > 0.0)
    if vmax is None:
        vmax = float(np.percentile(disp[valid], 98)) if valid.any() else 64.0
        vmax = max(vmax, vmin + 1.0)
    t = np.clip((disp - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)

    # Smooth piecewise Turbo-inspired stops: deep blue -> cyan -> green -> yellow -> orange -> red
    stops = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [48, 18, 59],
            [65, 105, 225],
            [35, 200, 180],
            [164, 235, 52],
            [251, 145, 35],
            [185, 20, 20],
        ],
        dtype=np.float32,
    )
    r = np.interp(t, stops, colors[:, 0])
    g = np.interp(t, stops, colors[:, 1])
    b = np.interp(t, stops, colors[:, 2])
    rgb = np.stack([r, g, b], axis=-1)
    rgb[~valid] = 0.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def colorize_prob(prob: np.ndarray) -> np.ndarray:
    """Render [0, 1] probability map (ToM / specular) as Magma-like heatmap."""
    t = np.clip(prob, 0.0, 1.0)
    stops = np.array([0.0, 0.35, 0.7, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [12, 10, 30],
            [120, 30, 130],
            [235, 95, 60],
            [252, 245, 175],
        ],
        dtype=np.float32,
    )
    rgb = np.stack([np.interp(t, stops, colors[:, c]) for c in range(3)], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def load_deployed_model(version: str, ckpt_path: Path, device: torch.device, max_disp: int = 192) -> torch.nn.Module:
    v = version.lower()
    if v == "v3_1":
        model = PrismaStereoV31(PrismaV31Config(max_disp=max_disp, deploy=True))
    elif v == "v3":
        model = PrismaStereoV3(PrismaV3Config(max_disp=max_disp, deploy=True))
    else:
        raise ValueError(f"Unsupported version: {version}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        # Fallback if a training-mode checkpoint was passed instead of *_deploy.pth
        if v == "v3_1":
            model = PrismaStereoV31(PrismaV31Config(max_disp=max_disp, deploy=False))
        else:
            model = PrismaStereoV3(PrismaV3Config(max_disp=max_disp, deploy=False))
        model.load_state_dict(state, strict=True)
        model.eval().switch_to_deploy()

    return model.to(device).eval()


@torch.no_grad()
def run_pair(
    model: torch.nn.Module, left_rgb: np.ndarray, right_rgb: np.ndarray, device: torch.device
) -> Tuple[Dict[str, np.ndarray], float]:
    lt = torch.from_numpy((left_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1))[None].to(device)
    rt = torch.from_numpy((right_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1))[None].to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(lt, rt)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    disp = out["disp"].float()[0, 0].cpu().numpy()
    disp_bg = out["disp_bg"].float()[0, 0].cpu().numpy()
    h, w = disp.shape
    tom_probs = torch.softmax(out["tom_logits"].float(), dim=1)
    p_tom = torch.nn.functional.interpolate(1.0 - tom_probs[:, 0:1], size=(h, w), mode="bilinear", align_corners=False)[
        0, 0
    ].cpu().numpy()
    return {"disp": disp, "disp_bg": disp_bg, "p_tom": p_tom}, ms


def add_banner(img_arr: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img_arr)
    banner_h = 28
    canvas = Image.new("RGB", (im.width, im.height + banner_h), (24, 24, 30))
    canvas.paste(im, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 7), text, fill=(240, 244, 250))
    return canvas


def compute_metrics(pred: np.ndarray, gt: np.ndarray, tom_mask: Optional[np.ndarray], max_disp: float = 192.0) -> str:
    v = np.isfinite(gt) & (gt > 0.0) & (gt < max_disp)
    if not v.any():
        return ""
    err = np.abs(pred[v] - gt[v])
    epe = float(err.mean())
    bp3 = float((err > 3.0).mean() * 100.0)
    s = f"EPE={epe:.2f}px BP3={bp3:.1f}%"
    if tom_mask is not None:
        tv = v & (tom_mask > 0)
        if tv.any():
            tepe = float(np.abs(pred[tv] - gt[tv]).mean())
            s += f" ToM={tepe:.2f}px"
    return s


def make_grid(tiles: list[Image.Image], cols: int = 2) -> Image.Image:
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (w * cols, h * rows), (16, 16, 20))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid.paste(t.resize((w, h), Image.Resampling.BILINEAR), (c * w, r * h))
    return grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local PrismaStereo Inference & Visualization Demo")
    p.add_argument("--left", type=str, default="", help="Path to custom left RGB image")
    p.add_argument("--right", type=str, default="", help="Path to custom right RGB image")
    p.add_argument("--version", type=str, default="v3_1", choices=["v3", "v3_1"])
    p.add_argument("--ckpt", type=str, default=str(ROOT / "checkpoints/v3_1/best_deploy.pth"))
    p.add_argument("--v3_ckpt", type=str, default=str(ROOT / "checkpoints/v3/best_deploy.pth"))
    p.add_argument("--samples_dir", type=str, default=str(ROOT / "demo_samples"))
    p.add_argument("--out_dir", type=str, default=str(ROOT / "demo_outputs"))
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Demo] Device={device} | Output={out_dir}")

    # Mode 1: Single custom stereo image pair
    if args.left and args.right:
        model = load_deployed_model(args.version, Path(args.ckpt), device)
        left_rgb = np.array(Image.open(args.left).convert("RGB"), dtype=np.uint8)
        right_rgb = np.array(Image.open(args.right).convert("RGB"), dtype=np.uint8)
        res, ms = run_pair(model, left_rgb, right_rgb, device)
        vmax = float(np.percentile(res["disp"][res["disp"] > 0], 98)) if (res["disp"] > 0).any() else 64.0
        disp_col = colorize_disparity(res["disp"], 0.0, vmax)
        bg_col = colorize_disparity(res["disp_bg"], 0.0, vmax)
        tom_col = colorize_prob(res["p_tom"])

        stem = Path(args.left).stem
        Image.fromarray(disp_col).save(out_dir / f"{stem}_{args.version}_disp.png")
        np.save(out_dir / f"{stem}_{args.version}_disp.npy", res["disp"].astype(np.float32))
        grid = make_grid(
            [
                add_banner(left_rgb, f"Left RGB ({left_rgb.shape[1]}x{left_rgb.shape[0]})"),
                add_banner(disp_col, f"PrismaStereo-{args.version.upper()} Foreground Disp ({ms:.1f} ms)"),
                add_banner(bg_col, f"Dual-Layer Background Disp"),
                add_banner(tom_col, f"Predicted Non-Lambertian (ToM) Probability"),
            ],
            cols=2,
        )
        grid_path = out_dir / f"{stem}_{args.version}_panel.png"
        grid.save(grid_path)
        print(f"[Saved] {grid_path} ({ms:.1f} ms)")
        return 0

    # Mode 2: Batch side-by-side comparison on demo_samples/ (V3 vs V3.1 vs GT)
    samples_dir = Path(args.samples_dir)
    sample_folders = sorted([p for p in samples_dir.iterdir() if p.is_dir() and (p / "left.png").exists()])
    if not sample_folders:
        print(f"[Error] No stereo sample folders found in {samples_dir}. Pass --left and --right for custom images.")
        return 1

    m_v31 = load_deployed_model("v3_1", Path(args.ckpt), device)
    m_v3 = load_deployed_model("v3", Path(args.v3_ckpt), device) if Path(args.v3_ckpt).exists() else None

    for sf in sample_folders:
        left_rgb = np.array(Image.open(sf / "left.png").convert("RGB"), dtype=np.uint8)
        right_rgb = np.array(Image.open(sf / "right.png").convert("RGB"), dtype=np.uint8)
        gt = np.load(sf / "disp_gt.npy").astype(np.float32) if (sf / "disp_gt.npy").exists() else None
        tom_m = np.array(Image.open(sf / "mask_cat.png").convert("L"), dtype=np.int64) if (sf / "mask_cat.png").exists() else None

        res31, ms31 = run_pair(m_v31, left_rgb, right_rgb, device)
        ref_arr = gt if (gt is not None and (gt > 0).any()) else res31["disp"]
        vmax = float(np.percentile(ref_arr[ref_arr > 0], 98)) if (ref_arr > 0).any() else 64.0

        tiles = [add_banner(left_rgb, f"{sf.name} | Left RGB ({left_rgb.shape[1]}x{left_rgb.shape[0]})")]
        if gt is not None:
            tiles.append(add_banner(colorize_disparity(gt, 0.0, vmax), f"Ground Truth Disparity (vmax={vmax:.1f}px)"))
        else:
            tiles.append(add_banner(colorize_prob(res31["p_tom"]), "PrismaStereo-V3.1 ToM Heatmap"))

        if m_v3 is not None:
            res3, ms3 = run_pair(m_v3, left_rgb, right_rgb, device)
            m3_str = compute_metrics(res3["disp"], gt, tom_m) if gt is not None else f"{ms3:.1f}ms"
            tiles.append(add_banner(colorize_disparity(res3["disp"], 0.0, vmax), f"PrismaStereo-V3 (2.07M) | {m3_str}"))
        else:
            tiles.append(add_banner(colorize_prob(res31["p_tom"]), "PrismaStereo-V3.1 ToM Heatmap"))

        m31_str = compute_metrics(res31["disp"], gt, tom_m) if gt is not None else f"{ms31:.1f}ms"
        tiles.append(add_banner(colorize_disparity(res31["disp"], 0.0, vmax), f"PrismaStereo-V3.1 (4.52M) | {m31_str}"))

        out_panel = out_dir / f"{sf.name}_comparison.png"
        make_grid(tiles, cols=2).save(out_panel)
        Image.fromarray(colorize_disparity(res31["disp"], 0.0, vmax)).save(out_dir / f"{sf.name}_v3_1_disp.png")
        print(f"[OK] {sf.name:18s} | V3.1: {m31_str:32s} | saved -> {out_panel.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
