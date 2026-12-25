#!/usr/bin/env python3
"""Offline FoundationStereo (ViT-L, 374.5M) Dense Disparity Teacher Pre-Cache for Training Splits Only.

Generates float16 .npy disparity teacher maps strictly for split="train" of:
  - BoosterCachedDataset (30 train scenes, 188 pairs; zero overlap with the 8 val scenes)
  - PublicLiteDataset (kitti15 + middlebury_q + eth3d train 85% split; 206 pairs)

Uses an offline dependency shim (huggingface_hub, Utils, einops, local dinov2 repo) so it runs
100% offline on the 3090 server without network access or installing extra packages.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.datasets import (
    BOOSTER_VAL_SCENES,
    MIDDLEBURY14_VAL_FORBIDDEN,
    BoosterCachedDataset,
    Middlebury2014ExtraDataset,
    PublicLiteDataset,
    get_booster_fs_cache_relpath,
    get_mb14_fs_cache_relpath,
    get_public_fs_cache_relpath,
)


def _install_offline_shims(fs_code_dir: str, dinov2_repo: str) -> None:
    """Install lightweight offline module shims for FoundationStereo in py39."""
    if "huggingface_hub" not in sys.modules:
        m_hf = types.ModuleType("huggingface_hub")
        m_hf.__spec__ = importlib.machinery.ModuleSpec("huggingface_hub", None)

        class PyTorchModelHubMixin:
            pass

        m_hf.PyTorchModelHubMixin = PyTorchModelHubMixin
        sys.modules["huggingface_hub"] = m_hf

    if "Utils" not in sys.modules:
        m_utils = types.ModuleType("Utils")
        m_utils.__spec__ = importlib.machinery.ModuleSpec("Utils", None)

        def freeze_model(model):
            model = model.eval()
            for p in model.parameters():
                p.requires_grad = False
            for p in model.buffers():
                p.requires_grad = False
            return model

        def get_resize_keep_aspect_ratio(H, W, divider=16, max_H=1232, max_W=1232):
            def round_by_divider(x):
                return int(np.ceil(x / divider) * divider)

            H_r, W_r = round_by_divider(H), round_by_divider(W)
            if H_r > max_H or W_r > max_W:
                if H_r > W_r:
                    W_r = round_by_divider(W_r * max_H / H_r)
                    H_r = max_H
                else:
                    H_r = round_by_divider(H_r * max_W / W_r)
                    W_r = max_W
            return int(H_r), int(W_r)

        m_utils.freeze_model = freeze_model
        m_utils.get_resize_keep_aspect_ratio = get_resize_keep_aspect_ratio
        sys.modules["Utils"] = m_utils

    try:
        import einops  # noqa: F401
    except ImportError:
        m_ein = types.ModuleType("einops")
        m_ein.__spec__ = importlib.machinery.ModuleSpec("einops", None)

        def rearrange(x, pattern, **axes):
            p = " ".join(pattern.strip().split())
            if p == "b c d h w -> (b h w) d c":
                b, c, d, h, w = x.shape
                return x.permute(0, 3, 4, 2, 1).contiguous().view(b * h * w, d, c)
            if p == "(b h w) d c -> b c d h w":
                h, w = axes["h"], axes["w"]
                bhw, d, c = x.shape
                b = bhw // (h * w)
                return x.view(b, h, w, d, c).permute(0, 4, 3, 1, 2).contiguous()
            if p == "b c h w -> b (h w) c":
                b, c, h, w = x.shape
                return x.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)
            if p == "b (h w) c -> b c h w":
                h, w = axes["h"], axes["w"]
                b, _, c = x.shape
                return x.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
            if p == "b (h d) y x -> b h (y x) d":
                h = axes["h"]
                b, hd, y, x_sz = x.shape
                d = hd // h
                return x.view(b, h, d, y * x_sz).permute(0, 1, 3, 2).contiguous()
            if p == "b h (y x) d -> b (h d) y x":
                y, x_sz = axes["y"], axes["x"]
                b, h, _, d = x.shape
                return x.permute(0, 1, 3, 2).contiguous().view(b, h * d, y, x_sz)
            raise NotImplementedError(f"Unsupported einops rearrange pattern: {p}")

        m_ein.rearrange = rearrange
        sys.modules["einops"] = m_ein

    if fs_code_dir not in sys.path:
        sys.path.insert(0, fs_code_dir)

    orig_hub_load = torch.hub.load

    def _local_dinov2_load(repo_or_dir, model, *args, **kwargs):
        if "dinov2" in str(repo_or_dir):
            return orig_hub_load(dinov2_repo, model, source="local", pretrained=False)
        return orig_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = _local_dinov2_load


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-cache FoundationStereo-374.5M dense disparity for training sets")
    p.add_argument("--booster_cache", type=str, default="/mnt/sda1/liushubin/datasets/booster_cache")
    p.add_argument("--public_lite_json", type=str, default="/mnt/sda1/liushubin/ffs_remote/data_public_lite/dataset_index.json")
    p.add_argument("--mb14_cache", type=str, default="/mnt/sda1/liushubin/datasets/middlebury14_train_cache")
    p.add_argument("--out_dir", type=str, default="/mnt/sda1/liushubin/datasets/fs374_teacher_cache")
    p.add_argument("--fs_code_dir", type=str, default="/mnt/sda1/zhangtianxin/code/FoundationStereo")
    p.add_argument("--fs_ckpt_dir", type=str, default="/mnt/sda1/zhangtianxin/code/FoundationStereo/pretrained_models/23-51-11")
    p.add_argument("--dinov2_repo", type=str, default="/mnt/sda1/liushubin/.cache/torch/hub/facebookresearch_dinov2_main")
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--max_disp", type=float, default=192.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ready_file = out_dir / "_READY.json"

    booster_tr = BoosterCachedDataset(args.booster_cache, split="train", augmentor=None)
    public_tr = PublicLiteDataset(
        args.public_lite_json, subsets=("kitti15", "middlebury_q", "eth3d"), split="train", augmentor=None
    )
    mb14_tr = (
        Middlebury2014ExtraDataset(args.mb14_cache, augmentor=None)
        if (args.mb14_cache and Path(args.mb14_cache).exists())
        else None
    )

    # Strict validation-leakage assertions
    for s in booster_tr.samples:
        assert s["scene"] not in BOOSTER_VAL_SCENES, f"Leakage detected: {s['scene']}"
    if mb14_tr is not None:
        for s in mb14_tr.samples:
            for forbidden in MIDDLEBURY14_VAL_FORBIDDEN:
                assert forbidden.lower() not in s["scene"].lower(), f"Leakage detected: {s['scene']}"

    tasks = []
    for idx, s in enumerate(booster_tr.samples):
        rel = get_booster_fs_cache_relpath(s["scene"], s["left"])
        tasks.append(("booster", idx, booster_tr, out_dir / rel))
    for idx, s in enumerate(public_tr.samples):
        rel = get_public_fs_cache_relpath(s["subset"], s["left_rel"])
        tasks.append((s["subset"], idx, public_tr, out_dir / rel))
    if mb14_tr is not None:
        for idx, s in enumerate(mb14_tr.samples):
            rel = get_mb14_fs_cache_relpath(s["scene"], s["right_name"])
            tasks.append(("mb14", idx, mb14_tr, out_dir / rel))

    missing = [t for t in tasks if not t[3].exists()]
    if ready_file.exists() and len(missing) == 0:
        print(f"[FS-Cache] Already complete ({len(tasks)} train pairs) at {out_dir}", flush=True)
        return 0

    n_mb14 = len(mb14_tr) if mb14_tr is not None else 0
    print(
        f"[FS-Cache] Total train pairs={len(tasks)} (Booster={len(booster_tr)}, PublicLite={len(public_tr)}, "
        f"MB14={n_mb14}) | Missing={len(missing)} | iters={args.iters}",
        flush=True,
    )

    _install_offline_shims(args.fs_code_dir, args.dinov2_repo)

    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(os.path.join(args.fs_ckpt_dir, "cfg.yaml"))
    cfg.setdefault("vit_size", "vitl")
    cfg.use_refraction = False
    model = FoundationStereo(cfg)
    ckpt = torch.load(os.path.join(args.fs_ckpt_dir, "model_best_bp2.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[FS-Cache] Loaded FoundationStereo ({n_params:.3f}M params) on {device}", flush=True)

    t0 = time.perf_counter()
    generated = 0
    for i, (tag, idx, ds, dst_path) in enumerate(missing, start=1):
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        sample = ds[idx]
        left = sample["left"].unsqueeze(0).to(device) * 255.0
        right = sample["right"].unsqueeze(0).to(device) * 255.0
        padder = InputPadder(left.shape[-2:], divis_by=32, force_square=False)
        p1, p2 = padder.pad(left, right)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            pred = model(p1, p2, iters=args.iters, test_mode=True)
        disp = padder.unpad(pred.float())[0, 0].cpu().numpy()
        disp = np.where(np.isfinite(disp) & (disp > 0.0) & (disp < args.max_disp), disp, 0.0).astype(np.float16)

        tmp_path = dst_path.with_suffix(".tmp.npy")
        np.save(tmp_path, disp)
        os.replace(tmp_path, dst_path)
        generated += 1

        if i % 25 == 0 or i == len(missing):
            dt = time.perf_counter() - t0
            eta = (dt / i) * (len(missing) - i)
            print(
                f"  [FS-Cache] {i:4d}/{len(missing):4d} ({tag}) | elapsed={dt:.1f}s | ETA={eta:.1f}s",
                flush=True,
            )

    total_sec = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    meta = {
        "total_train_pairs": len(tasks),
        "booster_train_pairs": len(booster_tr),
        "public_train_pairs": len(public_tr),
        "mb14_train_pairs": n_mb14,
        "newly_generated": generated,
        "iters": args.iters,
        "max_disp": args.max_disp,
        "elapsed_sec": round(total_sec, 1),
        "peak_vram_gb": round(peak_gb, 2),
    }
    ready_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[FS-Cache] DONE! Saved {len(tasks)} dense teacher maps in {total_sec:.1f}s (peak VRAM={peak_gb:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
