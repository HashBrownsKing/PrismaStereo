#!/usr/bin/env python3
"""Three-Stage Non-Lambertian & Ordinary-Scene SOTA Trainer for PrismaStereo V1-V4 & V3.1.

Stage 1: Large-scale synthetic pretraining (VKITTI2 + SceneFlow Driving/Monkaa) at standard
         320x736 crop with dichromatic specular synthesis, occlusion erasing, and frozen
         Depth Anything V2 privileged monocular distillation.
Stage 2: Joint Ordinary + Non-Lambertian specialization:
         - For V3.1: 50% Non-Lambertian (Booster + virtual-stereo mirror & glass synthesis)
           + 50% Clean Ordinary (KITTI-15 + Middlebury-Q + ETH3D + clean synthetic replay with
           offline FoundationStereo-374.5M dense completion on missing LiDAR/holes).
Stage 3: High-precision Sim-to-Real refinement mixing Booster + Clean KITTI/Middlebury/ETH3D
         + clean synthetic replay, evaluated every epoch across ALL 4 held-out benchmarks.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.augmentations import StereoAugmentor
from training.datasets import (
    BoosterCachedDataset,
    CREStereoDataset,
    Middlebury2014ExtraDataset,
    PublicLiteDataset,
    SceneFlowDataset,
    VKITTI2Dataset,
    prepare_booster_cache,
    prepare_middlebury14_train_cache,
)
from training.teacher_distill import PrivilegedMonoTeacher
from versions.v1_rep_channel_base import PrismaStereoLossV1, PrismaStereoV1, PrismaV1Config
from versions.v2_optical_ray_transmittance import PrismaStereoLossV2, PrismaStereoV2, PrismaV2Config
from versions.v3_1_sota_planar_gru import PrismaStereoLossV31, PrismaStereoV31, PrismaV31Config
from versions.v3_2_dino_border_planar_gru import PrismaStereoLossV32, PrismaStereoV32, PrismaV32Config
from versions.v3_3_dinov3_25d_halfcorr import PrismaStereoLossV33, PrismaStereoV33, PrismaV33Config
from versions.v3_planar_scan_mirror import PrismaStereoLossV3, PrismaStereoV3, PrismaV3Config
from versions.v4_pro_evidential_refiner import PrismaStereoLossV4, PrismaStereoV4Pro, PrismaV4Config


class ModelEMA:
    """Exponential Moving Average (EMA) model weights with step-count warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_version(
    version: str,
    max_disp: int = 192,
    teacher_dpt_dim: Optional[int] = None,
    teacher_dino_dim: Optional[int] = None,
) -> Tuple[nn.Module, nn.Module]:
    v = version.lower()
    if v == "v1":
        return PrismaStereoV1(PrismaV1Config(max_disp=max_disp)), PrismaStereoLossV1(max_disp=max_disp)
    if v == "v2":
        return PrismaStereoV2(PrismaV2Config(max_disp=max_disp)), PrismaStereoLossV2(max_disp=max_disp)
    if v == "v3":
        return PrismaStereoV3(PrismaV3Config(max_disp=max_disp)), PrismaStereoLossV3(max_disp=max_disp)
    if v == "v3_1":
        return PrismaStereoV31(PrismaV31Config(max_disp=max_disp)), PrismaStereoLossV31(max_disp=max_disp)
    if v == "v3_2":
        return PrismaStereoV32(PrismaV32Config(max_disp=max_disp)), PrismaStereoLossV32(max_disp=max_disp)
    if v == "v3_3":
        cfg = PrismaV33Config(max_disp=max_disp)
        if teacher_dpt_dim is not None:
            cfg.teacher_dpt_dim = teacher_dpt_dim
        if teacher_dino_dim is not None:
            cfg.teacher_dino_dim = teacher_dino_dim
        return PrismaStereoV33(cfg), PrismaStereoLossV33(max_disp=max_disp)
    if v in ("v4", "v4_pro"):
        return PrismaStereoV4Pro(PrismaV4Config(max_disp=max_disp)), PrismaStereoLossV4(max_disp=max_disp)
    raise ValueError(f"Unknown version: {version}")


def partial_load_weights(model: nn.Module, ckpt_path: str | Path) -> Tuple[int, int]:
    """Transfer all name- and shape-matched tensors from a prior version checkpoint."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    src = ckpt.get("model", ckpt)
    dst = model.state_dict()
    matched = {}
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            matched[k] = v
    model.load_state_dict(matched, strict=False)
    return len(matched), len(dst)


class SubsampleDataset(Dataset):
    """Deterministic subsampler to balance large synthetic datasets cleanly."""

    def __init__(self, dataset: Dataset, max_samples: int, seed: int = 42) -> None:
        self.dataset = dataset
        self.max_samples = min(max_samples, len(dataset))
        rng = random.Random(seed)
        self.indices = (
            rng.sample(range(len(dataset)), self.max_samples)
            if self.max_samples < len(dataset)
            else list(range(len(dataset)))
        )

    def __len__(self) -> int:
        return self.max_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.dataset[self.indices[idx]]


@torch.no_grad()
def evaluate_stereo(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    max_disp: float = 192.0,
    use_bf16: bool = True,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    all_epe_sum = 0.0
    all_sq_sum = 0.0
    all_bad1_sum = 0.0
    all_bad2_sum = 0.0
    all_bad3_sum = 0.0
    all_d1_sum = 0.0
    all_px = 0

    tom_epe_sum = 0.0
    tom_bad3_sum = 0.0
    tom_px = 0

    cat0_epe_sum = 0.0
    cat0_px = 0
    cat3_epe_sum = 0.0
    cat3_px = 0

    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        left = batch["left"].to(device, non_blocking=True)
        right = batch["right"].to(device, non_blocking=True)
        disp_gt = batch["disp_gt"].to(device, non_blocking=True).float()
        tom_mask = batch.get("tom_mask")
        if tom_mask is not None:
            tom_mask = tom_mask.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_bf16)):
            out = model(left, right)
        pred = out["disp"].float()

        valid = (disp_gt > 0.0) & (disp_gt < max_disp)
        if valid.any():
            gt_v = disp_gt[valid]
            err = (pred[valid] - gt_v).abs()
            n_v = err.numel()
            all_epe_sum += err.sum().item()
            all_sq_sum += (err * err).sum().item()
            all_bad1_sum += (err > 1.0).float().sum().item()
            all_bad2_sum += (err > 2.0).float().sum().item()
            all_bad3_sum += (err > 3.0).float().sum().item()
            all_d1_sum += ((err > 3.0) & ((err / gt_v.clamp(min=1e-6)) > 0.05)).float().sum().item()
            all_px += n_v

            if tom_mask is not None:
                tom_valid = valid & (tom_mask > 0)
                if tom_valid.any():
                    t_err = (pred - disp_gt).abs()[tom_valid]
                    tom_epe_sum += t_err.sum().item()
                    tom_bad3_sum += (t_err > 3.0).float().sum().item()
                    tom_px += t_err.numel()

                c0_valid = valid & (tom_mask == 0)
                if c0_valid.any():
                    c0_err = (pred - disp_gt).abs()[c0_valid]
                    cat0_epe_sum += c0_err.sum().item()
                    cat0_px += c0_err.numel()

                c3_valid = valid & (tom_mask == 3)
                if c3_valid.any():
                    c3_err = (pred - disp_gt).abs()[c3_valid]
                    cat3_epe_sum += c3_err.sum().item()
                    cat3_px += c3_err.numel()

    denom = max(all_px, 1)
    metrics = {
        "epe": all_epe_sum / denom,
        "rmse": math.sqrt(all_sq_sum / denom),
        "bad1": 100.0 * all_bad1_sum / denom,
        "bad2": 100.0 * all_bad2_sum / denom,
        "bad3": 100.0 * all_bad3_sum / denom,
        "d1": 100.0 * all_d1_sum / denom,
    }
    if tom_px > 0:
        metrics["tom_epe"] = tom_epe_sum / tom_px
        metrics["tom_bad3"] = 100.0 * tom_bad3_sum / tom_px
    if cat0_px > 0:
        metrics["cat0_epe"] = cat0_epe_sum / cat0_px
    if cat3_px > 0:
        metrics["cat3_epe"] = cat3_epe_sum / cat3_px
    return metrics


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    stage: int,
    epoch: int,
    metrics: Dict[str, Any],
    path: Path,
    also_save_deploy: Optional[Path] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, str(path))
    if also_save_deploy is not None:
        dep = copy.deepcopy(model).cpu().eval()
        dep.switch_to_deploy()
        torch.save({"model": dep.state_dict(), "metrics": metrics}, str(also_save_deploy))


def run_stage(
    stage_idx: int,
    model: nn.Module,
    criterion: nn.Module,
    teacher: Optional[PrivilegedMonoTeacher],
    train_dataset: Dataset,
    val_loaders: Dict[str, DataLoader],
    device: torch.device,
    save_dir: Path,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    max_lr: float,
    num_workers: int,
    max_disp: int,
    use_bf16: bool,
    metrics_history: List[Dict[str, Any]],
    best_score_ref: List[float],
    best_general_ref: List[float],
    use_rich_teacher: bool = False,
    max_steps_override: Optional[int] = None,
    ema: Optional[ModelEMA] = None,
    backbone_lr_mult: float = 0.25,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n{'=' * 96}\n"
        f"[Stage {stage_idx}] Samples={len(train_dataset)} | Epochs={epochs} | "
        f"Batch={batch_size}x{grad_accum} | MaxLR={max_lr:.1e} | BackboneMult={backbone_lr_mult:.2f} | EMA={ema is not None}\n"
        f"{'=' * 96}",
        flush=True,
    )
    if len(train_dataset) == 0:
        print(f"[Stage {stage_idx}] WARNING: Empty training dataset, skipping stage.", flush=True)
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(train_dataset) >= batch_size),
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_opt_steps = max(1, epochs * steps_per_epoch if max_steps_override is None else max_steps_override)

    if hasattr(model, "get_param_groups"):
        param_groups = model.get_param_groups(base_lr=max_lr, backbone_lr_mult=backbone_lr_mult, weight_decay=1e-4)
        max_lrs: Any = [g["lr"] for g in param_groups]
    else:
        param_groups = model.parameters()
        max_lrs = max_lr

    optimizer = torch.optim.AdamW(param_groups, lr=max_lr, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        total_steps=total_opt_steps,
        pct_start=min(0.15, 2.0 / max(total_opt_steps, 10)),
        anneal_strategy="cos",
    )

    global_opt_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        running_loss = 0.0
        running_full = 0.0
        num_batches = 0

        for step, batch in enumerate(train_loader, start=1):
            left = batch["left"].to(device, non_blocking=True)
            right = batch["right"].to(device, non_blocking=True)
            targets = {
                k: v.to(device, non_blocking=True)
                for k, v in batch.items()
                if k not in ("left", "right")
            }
            targets["left"] = left

            if teacher is not None and teacher.enabled:
                if use_rich_teacher:
                    t_rich = teacher.infer_rich(left)
                    if t_rich is not None:
                        targets.update(t_rich)
                else:
                    t_mono = teacher.infer(left)
                    if t_mono is not None:
                        targets["teacher_mono_disp"] = t_mono

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_bf16)):
                outputs = model(left, right)
                loss_dict = criterion(outputs, targets)
                loss = loss_dict["total_loss"] / float(grad_accum)

            if not torch.isfinite(loss):
                print(f"  [Warn] Stage {stage_idx} Ep {epoch} step {step}: non-finite loss, skipping step.", flush=True)
                optimizer.zero_grad(set_to_none=True)
                continue

            loss.backward()
            running_loss += loss_dict["total_loss"].item()
            running_full += loss_dict["loss_full"].item()
            num_batches += 1

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
                if global_opt_step < total_opt_steps:
                    scheduler.step()
                global_opt_step += 1

                if max_steps_override is not None and global_opt_step >= max_steps_override:
                    break

            if step % max(1, len(train_loader) // 5) == 0 or step == 1:
                avg_l = running_loss / max(num_batches, 1)
                avg_f = running_full / max(num_batches, 1)
                cur_lr = optimizer.param_groups[-1]["lr"]
                print(
                    f"  [S{stage_idx} E{epoch:02d}/{epochs:02d}] batch {step:4d}/{len(train_loader):4d} | "
                    f"loss={avg_l:.3f} | full_l1={avg_f:.3f} | lr={cur_lr:.2e}",
                    flush=True,
                )

        dt = time.perf_counter() - t0
        val_max_b = 2 if max_steps_override is not None else None

        def _eval_all(m: nn.Module) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float], float, float]:
            bm = evaluate_stereo(m, val_loaders["booster"], device, float(max_disp), use_bf16, max_batches=val_max_b)
            km = evaluate_stereo(m, val_loaders["kitti"], device, float(max_disp), use_bf16, max_batches=val_max_b)
            em = evaluate_stereo(m, val_loaders["eth3d"], device, float(max_disp), use_bf16, max_batches=val_max_b)
            mm = evaluate_stereo(m, val_loaders["middlebury"], device, float(max_disp), use_bf16, max_batches=val_max_b)
            t_epe = bm.get("tom_epe", bm["epe"])
            c0_epe = bm.get("cat0_epe", bm["epe"])
            c_score = 0.35 * t_epe + 0.20 * bm["epe"] + 0.25 * km["epe"] + 0.10 * em["epe"] + 0.10 * mm["epe"]
            g_score = 0.35 * c0_epe + 0.35 * km["epe"] + 0.15 * em["epe"] + 0.15 * mm["epe"]
            return bm, km, em, mm, c_score, g_score

        booster_m, kitti_m, eth3d_m, mb_m, composite_score, general_score = _eval_all(model)

        record: Dict[str, Any] = {
            "stage": stage_idx,
            "epoch": epoch,
            "train_loss": running_loss / max(num_batches, 1),
            "train_full_l1": running_full / max(num_batches, 1),
            "booster_val": booster_m,
            "kitti_val": kitti_m,
            "eth3d_val": eth3d_m,
            "middlebury_val": mb_m,
            "epoch_sec": round(dt, 1),
        }

        tom_epe = booster_m.get("tom_epe", booster_m["epe"])
        cat0_epe = booster_m.get("cat0_epe", booster_m["epe"])
        cat3_epe = booster_m.get("cat3_epe", tom_epe)
        print(
            f"[S{stage_idx} E{epoch:02d} Done ({dt:.1f}s)] "
            f"Booster All={booster_m['epe']:.3f} (BP3={booster_m['bad3']:.2f}%) "
            f"ToM={tom_epe:.3f} (Cat0={cat0_epe:.3f}, Cat3={cat3_epe:.3f}) | "
            f"KITTI={kitti_m['epe']:.3f} (D1={kitti_m['d1']:.2f}%) | "
            f"ETH3D={eth3d_m['epe']:.3f} (BP1={eth3d_m['bad1']:.2f}%) | "
            f"MB-Q={mb_m['epe']:.3f} (BP2={mb_m['bad2']:.2f}%)",
            flush=True,
        )

        # Evaluate EMA weights alongside live model and save whichever is stronger
        cand_models: List[Tuple[str, nn.Module, float, float, Dict[str, Any]]] = [
            ("raw", model, composite_score, general_score, record)
        ]
        if ema is not None:
            e_bm, e_km, e_em, e_mm, e_comp, e_gen = _eval_all(ema.ema)
            record["ema_booster_val"] = e_bm
            record["ema_kitti_val"] = e_km
            record["ema_eth3d_val"] = e_em
            record["ema_middlebury_val"] = e_mm
            e_tom = e_bm.get("tom_epe", e_bm["epe"])
            e_c0 = e_bm.get("cat0_epe", e_bm["epe"])
            e_c3 = e_bm.get("cat3_epe", e_tom)
            print(
                f"  [S{stage_idx} E{epoch:02d} EMA ] "
                f"Booster All={e_bm['epe']:.3f} (BP3={e_bm['bad3']:.2f}%) "
                f"ToM={e_tom:.3f} (Cat0={e_c0:.3f}, Cat3={e_c3:.3f}) | "
                f"KITTI={e_km['epe']:.3f} (D1={e_km['d1']:.2f}%) | "
                f"ETH3D={e_em['epe']:.3f} (BP1={e_em['bad1']:.2f}%) | "
                f"MB-Q={e_mm['epe']:.3f} (BP2={e_mm['bad2']:.2f}%)",
                flush=True,
            )
            ema_rec = dict(record, selected="ema")
            cand_models.append(("ema", ema.ema, e_comp, e_gen, ema_rec))
            save_checkpoint(ema.ema, optimizer, stage_idx, epoch, ema_rec, save_dir / "latest_ema.pth")

        metrics_history.append(record)
        (save_dir / "metrics_history.json").write_text(json.dumps(metrics_history, indent=2), encoding="utf-8")
        save_checkpoint(model, optimizer, stage_idx, epoch, record, save_dir / "latest.pth")

        for tag, cand_m, c_sc, g_sc, c_rec in cand_models:
            if c_sc < best_score_ref[0]:
                best_score_ref[0] = c_sc
                save_checkpoint(
                    cand_m,
                    optimizer,
                    stage_idx,
                    epoch,
                    c_rec,
                    save_dir / "best_tom.pth",
                    also_save_deploy=save_dir / "best_deploy.pth",
                )
                print(
                    f"  -> New Best Balanced Checkpoint saved ({tag}, composite_score={c_sc:.3f})",
                    flush=True,
                )
            if g_sc < best_general_ref[0]:
                best_general_ref[0] = g_sc
                save_checkpoint(cand_m, optimizer, stage_idx, epoch, c_rec, save_dir / "best_general.pth")
                print(
                    f"  -> New Best Ordinary-Scene Checkpoint saved ({tag}, general_score={g_sc:.3f})",
                    flush=True,
                )

        if max_steps_override is not None:
            break


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PrismaStereo Multi-Stage Ordinary + Non-Lambertian Trainer")
    p.add_argument("--version", type=str, default="v3_3", choices=["v1", "v2", "v3", "v3_1", "v3_2", "v3_3", "v4"])
    p.add_argument("--stage", type=str, default="all", choices=["1", "2", "3", "4", "all", "smoke_test"])
    p.add_argument("--max_disp", type=int, default=192)
    p.add_argument("--crop_h", type=int, default=320)
    p.add_argument("--crop_w", type=int, default=736)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--hr_crop_h", type=int, default=416)
    p.add_argument("--hr_crop_w", type=int, default=768)
    p.add_argument("--hr_batch_size", type=int, default=2)
    p.add_argument("--hr_grad_accum", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs_s1", type=int, default=6)
    p.add_argument("--epochs_s2", type=int, default=18)
    p.add_argument("--epochs_s3", type=int, default=26)
    p.add_argument("--epochs_s4", type=int, default=10)
    p.add_argument("--lr_s1", type=float, default=3.0e-4)
    p.add_argument("--lr_s2", type=float, default=2.0e-4)
    p.add_argument("--lr_s3", type=float, default=1.0e-4)
    p.add_argument("--lr_s4", type=float, default=4.0e-5)
    p.add_argument("--backbone_lr_mult", type=float, default=0.25)
    p.add_argument("--use_ema", action="store_true")
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_root", type=str, default="/mnt/sda1/liushubin/datasets")
    p.add_argument("--booster_raw", type=str, default="/mnt/sda1/zhangtianxin/data/booster/gt/train/balanced")
    p.add_argument("--mb14_raw", type=str, default="/mnt/sda1/zhangtianxin/data/middlebury/zip")
    p.add_argument("--public_lite_json", type=str, default="/mnt/sda1/liushubin/ffs_remote/data_public_lite/dataset_index.json")
    p.add_argument("--fs_cache_dir", type=str, default="/mnt/sda1/liushubin/datasets/fs374_teacher_cache")
    p.add_argument("--mono_teacher_ckpt", type=str, default="/mnt/sda1/zhangtianxin/ckpt/mono/depth_anything_v2_vits.pth")
    p.add_argument("--teacher_encoder", type=str, default="vits", choices=["vits", "vitl"])
    p.add_argument("--fs_ckpt", type=str, default="/mnt/sda1/zhangtianxin/code/FoundationStereo/pretrained_models/23-51-11/model_best_bp2.pth")
    p.add_argument("--vitl_cache_path", type=str, default="/mnt/sda1/liushubin/.cache/pretrained/depth_anything_v2_vitl_fp16.pth")
    p.add_argument("--fs_code_dir", type=str, default="/mnt/sda1/zhangtianxin/code/FoundationStereo")
    p.add_argument("--dinov2_repo", type=str, default="/mnt/sda1/liushubin/.cache/torch/hub/facebookresearch_dinov2_main")
    p.add_argument("--pretrained_backbone", type=str, default="")
    p.add_argument("--save_dir", type=str, default="/mnt/sda1/liushubin/PrismaStereo/checkpoints/v3_3")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--init_from", type=str, default="")
    p.add_argument("--disable_teacher", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    fs_cache = args.fs_cache_dir if (args.fs_cache_dir and Path(args.fs_cache_dir).exists()) else None

    is_v33 = args.version == "v3_3"
    is_v32_plus = args.version in ("v3_2", "v3_3")
    is_v31_plus = args.version in ("v3_1", "v3_2", "v3_3")

    print(
        f"PrismaStereo Trainer | Version={args.version} | Stage={args.stage} | "
        f"Device={device} | BF16={use_bf16} | Crop={args.crop_h}x{args.crop_w} | "
        f"EMA={args.use_ema} | Teacher={args.teacher_encoder} | FS-Cache={fs_cache} | SaveDir={save_dir}",
        flush=True,
    )

    # 1. Prepare Booster Quarter-res cache
    booster_cache_dir = data_root / "booster_cache"
    if args.stage == "smoke_test" and not (booster_cache_dir / "_READY_FULL.json").exists():
        prepare_booster_cache(
            args.booster_raw,
            booster_cache_dir,
            only_scenes=["TV1", "Bucket", "Bedroom", "TV"],
        )
    else:
        print("[Data] Ensuring full 38-scene Booster Quarter cache...", flush=True)
        prepare_booster_cache(args.booster_raw, booster_cache_dir)

    # 2. Initialize Frozen Privileged Monocular Teacher first so student adapter dims match automatically
    teacher = None
    if not args.disable_teacher and args.version in ("v3", "v3_1", "v3_2", "v3_3", "v4"):
        teacher = PrivilegedMonoTeacher(
            ckpt_path=args.mono_teacher_ckpt,
            fs_code_dir=args.fs_code_dir,
            local_dinov2_repo=args.dinov2_repo,
            device=device,
            encoder=args.teacher_encoder,
            fs_ckpt_path=args.fs_ckpt,
            vitl_cache_path=args.vitl_cache_path,
        )

    # 3. Build Model & Loss
    t_dpt_dim = teacher.dpt_dim if (teacher is not None and teacher.enabled) else (256 if args.teacher_encoder == "vitl" else 64)
    t_dino_dim = teacher.dino_dim if (teacher is not None and teacher.enabled) else (1024 if args.teacher_encoder == "vitl" else 384)
    model, criterion = build_version(
        args.version, max_disp=args.max_disp, teacher_dpt_dim=t_dpt_dim, teacher_dino_dim=t_dino_dim
    )
    model = model.to(device)
    criterion = criterion.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Model] {model.__class__.__name__} initialized ({n_params:.3f}M train params)", flush=True)

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"[Resume] Loaded exact weights from {args.resume}", flush=True)
    else:
        if args.pretrained_backbone and Path(args.pretrained_backbone).exists() and hasattr(model, "load_pretrained_backbone"):
            n_ok, n_tot = model.load_pretrained_backbone(args.pretrained_backbone)
            print(
                f"[PretrainedBackbone] Loaded {n_ok}/{n_tot} DINOv3 ConvNeXt tensors from {args.pretrained_backbone}",
                flush=True,
            )
        if args.init_from and Path(args.init_from).exists():
            n_ok, n_tot = partial_load_weights(model, args.init_from)
            print(f"[WarmStart] Transferred {n_ok}/{n_tot} shape-matched tensors from {args.init_from}", flush=True)

    ema = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None

    mb14_cache_dir: Optional[Path] = None
    if is_v32_plus and args.mb14_raw and Path(args.mb14_raw).exists():
        print("[Data] Ensuring leak-free Middlebury-2014 indoor train cache (excluding Teddy & Vintage)...", flush=True)
        mb14_cache_dir = prepare_middlebury14_train_cache(args.mb14_raw, data_root / "middlebury14_train_cache")

    # 4. Build All 4 Validation Loaders (Zero Train-Val Leakage)
    booster_val_ds = BoosterCachedDataset(booster_cache_dir, split="val", augmentor=None)
    kitti_val_ds = PublicLiteDataset(args.public_lite_json, subsets=("kitti15",), split="val", augmentor=None)
    eth3d_val_ds = PublicLiteDataset(args.public_lite_json, subsets=("eth3d",), split="val", augmentor=None)
    mb_val_ds = PublicLiteDataset(args.public_lite_json, subsets=("middlebury_q",), split="val", augmentor=None)
    val_loaders = {
        "booster": DataLoader(booster_val_ds, batch_size=1, shuffle=False, num_workers=2),
        "kitti": DataLoader(kitti_val_ds, batch_size=1, shuffle=False, num_workers=2),
        "eth3d": DataLoader(eth3d_val_ds, batch_size=1, shuffle=False, num_workers=2),
        "middlebury": DataLoader(mb_val_ds, batch_size=1, shuffle=False, num_workers=2),
    }
    print(
        f"[Val] Booster={len(booster_val_ds)} | KITTI15={len(kitti_val_ds)} | "
        f"ETH3D={len(eth3d_val_ds)} | Middlebury-Q={len(mb_val_ds)}",
        flush=True,
    )

    metrics_history: List[Dict[str, Any]] = []
    best_score_ref = [float("inf")]
    best_general_ref = [float("inf")]

    # Fast GPU Smoke Test Mode (also verifies peak VRAM at real batch_size)
    if args.stage == "smoke_test":
        aug_nl = StereoAugmentor(
            crop_h=args.crop_h,
            crop_w=args.crop_w,
            max_disp=float(args.max_disp),
            enable_specular_synth=True,
            enable_transparent_compositing=True,
            enable_mirror_compositing=is_v31_plus,
            enable_dark_glass_compositing=is_v32_plus,
            enable_occ_erasing=is_v31_plus,
            p_border_mirror=0.35 if is_v32_plus else 0.0,
            scale_x_range=(0.48, 1.15) if is_v31_plus else (0.82, 1.15),
            scale_y_range=(0.48, 1.15) if is_v31_plus else (0.88, 1.15),
            unlabeled_tom_ignore=is_v33,
        )
        aug_clean = StereoAugmentor(
            crop_h=args.crop_h,
            crop_w=args.crop_w,
            max_disp=float(args.max_disp),
            enable_specular_synth=True,
            enable_transparent_compositing=False,
            enable_mirror_compositing=False,
            enable_dark_glass_compositing=False,
            enable_occ_erasing=True,
            p_specular=0.18,
            scale_x_range=(0.62, 1.15),
            scale_y_range=(0.62, 1.15),
            unlabeled_tom_ignore=is_v33,
        )
        b_tr = BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_nl, repeat=2, fs_cache_dir=fs_cache)
        p_tr = PublicLiteDataset(args.public_lite_json, split="train", augmentor=aug_clean, fs_cache_dir=fs_cache)
        smoke_parts: List[Dataset] = [b_tr, p_tr]
        if mb14_cache_dir is not None:
            mb14_tr = Middlebury2014ExtraDataset(mb14_cache_dir, augmentor=aug_clean, repeat=1, fs_cache_dir=fs_cache)
            if len(mb14_tr) > 0:
                smoke_parts.append(mb14_tr)
        smoke_ds = ConcatDataset(smoke_parts)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        run_stage(
            stage_idx=0,
            model=model,
            criterion=criterion,
            teacher=teacher,
            train_dataset=smoke_ds,
            val_loaders=val_loaders,
            device=device,
            save_dir=save_dir / "smoke_test",
            epochs=1,
            batch_size=args.batch_size,
            grad_accum=1,
            max_lr=args.lr_s1,
            num_workers=2,
            max_disp=args.max_disp,
            use_bf16=use_bf16,
            metrics_history=metrics_history,
            best_score_ref=best_score_ref,
            best_general_ref=best_general_ref,
            use_rich_teacher=is_v32_plus,
            max_steps_override=4,
            ema=ema,
            backbone_lr_mult=args.backbone_lr_mult,
        )
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
        print(f"[PASS] RTX 3090 CUDA Smoke Test completed cleanly! Peak VRAM (BS={args.batch_size})={peak_gb:.2f} GB", flush=True)
        return 0

    if args.stage == "all":
        stages_to_run = [1, 2, 3, 4] if (is_v33 and args.epochs_s4 > 0) else [1, 2, 3]
    else:
        stages_to_run = [int(args.stage)]

    vkitti_dir = data_root / "vkitti2"
    sf_dir = data_root / "sceneflow"
    cre_dir = data_root / "crestereo"

    for st in stages_to_run:
        if st == 1:
            aug_s1 = StereoAugmentor(
                crop_h=args.crop_h,
                crop_w=args.crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=False,
                enable_mirror_compositing=False,
                enable_dark_glass_compositing=False,
                enable_occ_erasing=is_v31_plus,
                p_specular=0.30,
                p_erasing=0.40,
                scale_x_range=(0.60, 1.15) if is_v31_plus else (0.82, 1.15),
                scale_y_range=(0.60, 1.15) if is_v31_plus else (0.88, 1.15),
                unlabeled_tom_ignore=is_v33,
            )
            parts: List[Dataset] = []
            vk = VKITTI2Dataset(vkitti_dir, augmentor=aug_s1)
            sf = SceneFlowDataset(sf_dir, augmentor=aug_s1)
            cre = CREStereoDataset(cre_dir, augmentor=aug_s1)
            print(
                f"[Stage 1 Data] VKITTI2={len(vk)} | SceneFlow={len(sf)} | CREStereo={len(cre)}",
                flush=True,
            )
            if len(vk) > 0:
                parts.append(vk)
            if len(sf) > 0:
                parts.append(sf)
            if len(cre) > 0:
                parts.append(SubsampleDataset(cre, max_samples=16000, seed=args.seed + 1))
            if not parts:
                parts.append(BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_s1, repeat=10, fs_cache_dir=fs_cache))
                parts.append(PublicLiteDataset(args.public_lite_json, split="train", augmentor=aug_s1, repeat=8, fs_cache_dir=fs_cache))
            train_ds = ConcatDataset(parts)
            run_stage(
                stage_idx=1,
                model=model,
                criterion=criterion,
                teacher=teacher,
                train_dataset=train_ds,
                val_loaders=val_loaders,
                device=device,
                save_dir=save_dir,
                epochs=args.epochs_s1,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                max_lr=args.lr_s1,
                num_workers=args.num_workers,
                max_disp=args.max_disp,
                use_bf16=use_bf16,
                metrics_history=metrics_history,
                best_score_ref=best_score_ref,
                best_general_ref=best_general_ref,
                use_rich_teacher=is_v32_plus,
                ema=ema,
                backbone_lr_mult=args.backbone_lr_mult,
            )

        elif st == 2:
            aug_nonlam = StereoAugmentor(
                crop_h=args.crop_h,
                crop_w=args.crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=True,
                enable_mirror_compositing=is_v31_plus,
                enable_dark_glass_compositing=is_v32_plus,
                enable_occ_erasing=is_v31_plus,
                p_specular=0.45,
                p_transparent=0.25 if is_v32_plus else (0.30 if is_v31_plus else 0.35),
                p_dark_glass=0.28,
                p_mirror=0.32 if is_v32_plus else 0.30,
                p_border_mirror=0.40 if is_v32_plus else 0.0,
                p_erasing=0.40,
                scale_x_range=(0.48, 1.15) if is_v31_plus else (0.82, 1.15),
                scale_y_range=(0.48, 1.15) if is_v31_plus else (0.88, 1.15),
                unlabeled_tom_ignore=is_v33,
            )
            if is_v31_plus:
                aug_clean = StereoAugmentor(
                    crop_h=args.crop_h,
                    crop_w=args.crop_w,
                    max_disp=float(args.max_disp),
                    enable_specular_synth=True,
                    enable_transparent_compositing=False,
                    enable_mirror_compositing=False,
                    enable_dark_glass_compositing=False,
                    enable_occ_erasing=True,
                    p_specular=0.18,
                    p_erasing=0.45,
                    scale_x_range=(0.62, 1.15),
                    scale_y_range=(0.62, 1.15),
                    unlabeled_tom_ignore=is_v33,
                )
                parts = [
                    BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_nonlam, repeat=14, fs_cache_dir=fs_cache),
                    PublicLiteDataset(args.public_lite_json, subsets=("kitti15",), split="train", augmentor=aug_clean, repeat=8, fs_cache_dir=fs_cache),
                    PublicLiteDataset(args.public_lite_json, subsets=("middlebury_q", "eth3d"), split="train", augmentor=aug_clean, repeat=20, fs_cache_dir=fs_cache),
                ]
                if mb14_cache_dir is not None:
                    mb14_s2 = Middlebury2014ExtraDataset(mb14_cache_dir, augmentor=aug_clean, repeat=10, fs_cache_dir=fs_cache)
                    if len(mb14_s2) > 0:
                        print(f"[Stage 2 Data] Added leak-free Middlebury-2014 Extra={len(mb14_s2)} samples", flush=True)
                        parts.append(mb14_s2)
                vk_nl = VKITTI2Dataset(vkitti_dir, augmentor=aug_nonlam)
                sf_nl = SceneFlowDataset(sf_dir, augmentor=aug_nonlam)
                vk_cl = VKITTI2Dataset(vkitti_dir, augmentor=aug_clean)
                sf_cl = SceneFlowDataset(sf_dir, augmentor=aug_clean)
                cre_nl = CREStereoDataset(cre_dir, augmentor=aug_nonlam)
                cre_cl = CREStereoDataset(cre_dir, augmentor=aug_clean)
                if len(vk_nl) > 0:
                    parts.append(SubsampleDataset(vk_nl, max_samples=1800, seed=args.seed + 2))
                    parts.append(SubsampleDataset(vk_cl, max_samples=1800, seed=args.seed + 12))
                if len(sf_nl) > 0:
                    parts.append(SubsampleDataset(sf_nl, max_samples=1800, seed=args.seed + 3))
                    parts.append(SubsampleDataset(sf_cl, max_samples=1800, seed=args.seed + 13))
                if len(cre_nl) > 0:
                    parts.append(SubsampleDataset(cre_nl, max_samples=1800, seed=args.seed + 22))
                    parts.append(SubsampleDataset(cre_cl, max_samples=1800, seed=args.seed + 23))
            else:
                parts = [BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_nonlam, repeat=16, fs_cache_dir=fs_cache)]
                vk = VKITTI2Dataset(vkitti_dir, augmentor=aug_nonlam)
                sf = SceneFlowDataset(sf_dir, augmentor=aug_nonlam)
                if len(vk) > 0:
                    parts.append(SubsampleDataset(vk, max_samples=4000, seed=args.seed + 2))
                if len(sf) > 0:
                    parts.append(SubsampleDataset(sf, max_samples=4000, seed=args.seed + 3))

            train_ds = ConcatDataset(parts)
            run_stage(
                stage_idx=2,
                model=model,
                criterion=criterion,
                teacher=teacher,
                train_dataset=train_ds,
                val_loaders=val_loaders,
                device=device,
                save_dir=save_dir,
                epochs=args.epochs_s2,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                max_lr=args.lr_s2,
                num_workers=args.num_workers,
                max_disp=args.max_disp,
                use_bf16=use_bf16,
                metrics_history=metrics_history,
                best_score_ref=best_score_ref,
                best_general_ref=best_general_ref,
                use_rich_teacher=is_v32_plus,
                ema=ema,
                backbone_lr_mult=min(0.35, args.backbone_lr_mult * 1.2),
            )

        elif st == 3:
            aug_s3_nl = StereoAugmentor(
                crop_h=args.crop_h,
                crop_w=args.crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=True,
                enable_mirror_compositing=is_v31_plus,
                enable_dark_glass_compositing=is_v32_plus,
                enable_occ_erasing=is_v31_plus,
                p_specular=0.30,
                p_transparent=0.18 if is_v32_plus else (0.20 if is_v31_plus else 0.25),
                p_dark_glass=0.24,
                p_mirror=0.28 if is_v32_plus else 0.25,
                p_border_mirror=0.40 if is_v32_plus else 0.0,
                p_erasing=0.35,
                scale_x_range=(0.48, 1.15) if is_v31_plus else (0.82, 1.15),
                scale_y_range=(0.48, 1.15) if is_v31_plus else (0.88, 1.15),
                unlabeled_tom_ignore=is_v33,
            )
            aug_s3_real_clean = (
                StereoAugmentor(
                    crop_h=args.crop_h,
                    crop_w=args.crop_w,
                    max_disp=float(args.max_disp),
                    enable_specular_synth=True,
                    enable_transparent_compositing=False,
                    enable_mirror_compositing=False,
                    enable_dark_glass_compositing=False,
                    enable_occ_erasing=True,
                    p_specular=0.15,
                    p_erasing=0.40,
                    scale_x_range=(0.65, 1.15),
                    scale_y_range=(0.65, 1.15),
                    unlabeled_tom_ignore=is_v33,
                )
                if is_v31_plus
                else aug_s3_nl
            )
            parts = [
                BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_s3_nl, repeat=16 if is_v31_plus else 20, fs_cache_dir=fs_cache),
                PublicLiteDataset(args.public_lite_json, subsets=("kitti15",), split="train", augmentor=aug_s3_real_clean, repeat=12 if is_v31_plus else 10, fs_cache_dir=fs_cache),
                PublicLiteDataset(args.public_lite_json, subsets=("middlebury_q", "eth3d"), split="train", augmentor=aug_s3_real_clean, repeat=30 if is_v31_plus else 25, fs_cache_dir=fs_cache),
            ]
            if mb14_cache_dir is not None:
                mb14_s3 = Middlebury2014ExtraDataset(mb14_cache_dir, augmentor=aug_s3_real_clean, repeat=12, fs_cache_dir=fs_cache)
                if len(mb14_s3) > 0:
                    print(f"[Stage 3 Data] Added leak-free Middlebury-2014 Extra={len(mb14_s3)} samples", flush=True)
                    parts.append(mb14_s3)
            vk = VKITTI2Dataset(vkitti_dir, augmentor=aug_s3_real_clean)
            sf = SceneFlowDataset(sf_dir, augmentor=aug_s3_real_clean)
            cre = CREStereoDataset(cre_dir, augmentor=aug_s3_real_clean)
            if len(vk) > 0:
                parts.append(SubsampleDataset(vk, max_samples=1500, seed=args.seed + 4))
            if len(sf) > 0:
                parts.append(SubsampleDataset(sf, max_samples=2000 if is_v31_plus else 1500, seed=args.seed + 5))
            if len(cre) > 0:
                parts.append(SubsampleDataset(cre, max_samples=2000, seed=args.seed + 6))
            train_ds = ConcatDataset(parts)
            run_stage(
                stage_idx=3,
                model=model,
                criterion=criterion,
                teacher=teacher,
                train_dataset=train_ds,
                val_loaders=val_loaders,
                device=device,
                save_dir=save_dir,
                epochs=args.epochs_s3,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                max_lr=args.lr_s3,
                num_workers=args.num_workers,
                max_disp=args.max_disp,
                use_bf16=use_bf16,
                metrics_history=metrics_history,
                best_score_ref=best_score_ref,
                best_general_ref=best_general_ref,
                use_rich_teacher=is_v32_plus,
                ema=ema,
                backbone_lr_mult=min(0.35, args.backbone_lr_mult * 1.2),
            )

        elif st == 4:
            # Stage 4: High-Resolution Sim-to-Real Fine-Tuning (416x768) closing FOV gap to Booster 752x1028
            aug_s4_nl = StereoAugmentor(
                crop_h=args.hr_crop_h,
                crop_w=args.hr_crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=True,
                enable_mirror_compositing=True,
                enable_dark_glass_compositing=True,
                enable_occ_erasing=True,
                p_specular=0.22,
                p_transparent=0.14,
                p_dark_glass=0.20,
                p_mirror=0.22,
                p_border_mirror=0.40,
                p_erasing=0.30,
                scale_x_range=(0.55, 1.15),
                scale_y_range=(0.55, 1.15),
                unlabeled_tom_ignore=is_v33,
            )
            aug_s4_clean = StereoAugmentor(
                crop_h=args.hr_crop_h,
                crop_w=args.hr_crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=False,
                enable_mirror_compositing=False,
                enable_dark_glass_compositing=False,
                enable_occ_erasing=True,
                p_specular=0.12,
                p_erasing=0.30,
                scale_x_range=(0.70, 1.15),
                scale_y_range=(0.70, 1.15),
                unlabeled_tom_ignore=is_v33,
            )
            parts = [
                BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_s4_nl, repeat=12, fs_cache_dir=fs_cache),
                PublicLiteDataset(args.public_lite_json, subsets=("kitti15",), split="train", augmentor=aug_s4_clean, repeat=8, fs_cache_dir=fs_cache),
                PublicLiteDataset(args.public_lite_json, subsets=("middlebury_q", "eth3d"), split="train", augmentor=aug_s4_clean, repeat=24, fs_cache_dir=fs_cache),
            ]
            if mb14_cache_dir is not None:
                mb14_s4 = Middlebury2014ExtraDataset(mb14_cache_dir, augmentor=aug_s4_clean, repeat=10, fs_cache_dir=fs_cache)
                if len(mb14_s4) > 0:
                    parts.append(mb14_s4)
            cre = CREStereoDataset(cre_dir, augmentor=aug_s4_clean)
            if len(cre) > 0:
                parts.append(SubsampleDataset(cre, max_samples=1200, seed=args.seed + 7))
            sf = SceneFlowDataset(sf_dir, augmentor=aug_s4_clean)
            if len(sf) > 0:
                parts.append(SubsampleDataset(sf, max_samples=800, seed=args.seed + 8))
            train_ds = ConcatDataset(parts)
            run_stage(
                stage_idx=4,
                model=model,
                criterion=criterion,
                teacher=teacher,
                train_dataset=train_ds,
                val_loaders=val_loaders,
                device=device,
                save_dir=save_dir,
                epochs=args.epochs_s4,
                batch_size=args.hr_batch_size,
                grad_accum=args.hr_grad_accum,
                max_lr=args.lr_s4,
                num_workers=args.num_workers,
                max_disp=args.max_disp,
                use_bf16=use_bf16,
                metrics_history=metrics_history,
                best_score_ref=best_score_ref,
                best_general_ref=best_general_ref,
                use_rich_teacher=is_v32_plus,
                ema=ema,
                backbone_lr_mult=args.backbone_lr_mult,
            )

    print(
        f"\n[DONE] All requested stages completed! "
        f"Best balanced score={best_score_ref[0]:.3f} | Best general score={best_general_ref[0]:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
