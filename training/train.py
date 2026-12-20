#!/usr/bin/env python3
"""Three-Stage Non-Lambertian & Privileged Distillation Trainer for PrismaStereo V1-V4.

Stage 1: Large-scale synthetic pretraining (VKITTI2 + SceneFlow Driving/Monkaa) at standard
         320x736 crop with dichromatic specular synthesis, analytical surface normals, and
         frozen Depth Anything V2 privileged monocular distillation.
Stage 2: Non-Lambertian specialization mixing synthetic dual-layer transparent compositing
         with real Booster multi-illumination Mirror/Transparent/Specular training scenes.
Stage 3: Real-world Sim-to-Real refinement mixing Booster + KITTI-15 + Middlebury-Q + ETH3D
         with synthetic replay and privileged teacher distillation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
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
    BOOSTER_VAL_SCENES,
    BoosterCachedDataset,
    PublicLiteDataset,
    SceneFlowDataset,
    VKITTI2Dataset,
    prepare_booster_cache,
)
from training.teacher_distill import PrivilegedMonoTeacher
from versions.v1_rep_channel_base import PrismaStereoLossV1, PrismaStereoV1, PrismaV1Config
from versions.v2_optical_ray_transmittance import PrismaStereoLossV2, PrismaStereoV2, PrismaV2Config
from versions.v3_planar_scan_mirror import PrismaStereoLossV3, PrismaStereoV3, PrismaV3Config
from versions.v4_pro_evidential_refiner import PrismaStereoLossV4, PrismaStereoV4Pro, PrismaV4Config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_version(version: str, max_disp: int = 192) -> Tuple[nn.Module, nn.Module]:
    v = version.lower()
    if v == "v1":
        return PrismaStereoV1(PrismaV1Config(max_disp=max_disp)), PrismaStereoLossV1(max_disp=max_disp)
    if v == "v2":
        return PrismaStereoV2(PrismaV2Config(max_disp=max_disp)), PrismaStereoLossV2(max_disp=max_disp)
    if v == "v3":
        return PrismaStereoV3(PrismaV3Config(max_disp=max_disp)), PrismaStereoLossV3(max_disp=max_disp)
    if v in ("v4", "v4_pro"):
        return PrismaStereoV4Pro(PrismaV4Config(max_disp=max_disp)), PrismaStereoLossV4(max_disp=max_disp)
    raise ValueError(f"Unknown version: {version}")


class SubsampleDataset(Dataset):
    """Deterministic or random per-epoch subsampler to cap huge synthetic datasets cleanly."""

    def __init__(self, dataset: Dataset, max_samples: int, seed: int = 42) -> None:
        self.dataset = dataset
        self.max_samples = min(max_samples, len(dataset))
        rng = random.Random(seed)
        self.indices = rng.sample(range(len(dataset)), self.max_samples) if self.max_samples < len(dataset) else list(range(len(dataset)))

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
    all_bad2_sum = 0.0
    all_bad3_sum = 0.0
    all_px = 0

    tom_epe_sum = 0.0
    tom_bad3_sum = 0.0
    tom_px = 0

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
            err = (pred - disp_gt).abs()[valid]
            n_v = err.numel()
            all_epe_sum += err.sum().item()
            all_bad2_sum += (err > 2.0).float().sum().item()
            all_bad3_sum += (err > 3.0).float().sum().item()
            all_px += n_v

            if tom_mask is not None:
                tom_valid = valid & (tom_mask > 0)
                if tom_valid.any():
                    t_err = (pred - disp_gt).abs()[tom_valid]
                    n_t = t_err.numel()
                    tom_epe_sum += t_err.sum().item()
                    tom_bad3_sum += (t_err > 3.0).float().sum().item()
                    tom_px += n_t

    metrics = {
        "epe": all_epe_sum / max(all_px, 1),
        "bad2": 100.0 * all_bad2_sum / max(all_px, 1),
        "bad3": 100.0 * all_bad3_sum / max(all_px, 1),
    }
    if tom_px > 0:
        metrics["tom_epe"] = tom_epe_sum / tom_px
        metrics["tom_bad3"] = 100.0 * tom_bad3_sum / tom_px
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
    booster_val_loader: DataLoader,
    kitti_val_loader: DataLoader,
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
    max_steps_override: Optional[int] = None,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n{'=' * 90}\n"
        f"[Stage {stage_idx}] Samples={len(train_dataset)} | Epochs={epochs} | "
        f"Batch={batch_size}x{grad_accum} | MaxLR={max_lr:.1e}\n"
        f"{'=' * 90}",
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=1e-4, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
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
                if global_opt_step < total_opt_steps:
                    scheduler.step()
                global_opt_step += 1

                if max_steps_override is not None and global_opt_step >= max_steps_override:
                    break

            if step % max(1, len(train_loader) // 5) == 0 or step == 1:
                avg_l = running_loss / max(num_batches, 1)
                avg_f = running_full / max(num_batches, 1)
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"  [S{stage_idx} E{epoch:02d}/{epochs:02d}] batch {step:4d}/{len(train_loader):4d} | "
                    f"loss={avg_l:.3f} | full_l1={avg_f:.3f} | lr={cur_lr:.2e}",
                    flush=True,
                )

        dt = time.perf_counter() - t0
        val_max_b = 2 if max_steps_override is not None else None
        booster_m = evaluate_stereo(model, booster_val_loader, device, float(max_disp), use_bf16, max_batches=val_max_b)
        kitti_m = evaluate_stereo(model, kitti_val_loader, device, float(max_disp), use_bf16, max_batches=val_max_b)

        record = {
            "stage": stage_idx,
            "epoch": epoch,
            "train_loss": running_loss / max(num_batches, 1),
            "train_full_l1": running_full / max(num_batches, 1),
            "booster_val": booster_m,
            "kitti_val": kitti_m,
            "epoch_sec": round(dt, 1),
        }
        metrics_history.append(record)
        (save_dir / "metrics_history.json").write_text(json.dumps(metrics_history, indent=2), encoding="utf-8")

        tom_epe = booster_m.get("tom_epe", booster_m["epe"])
        print(
            f"[S{stage_idx} E{epoch:02d} Done ({dt:.1f}s)] "
            f"Booster-Val All-EPE={booster_m['epe']:.3f} Bad3={booster_m['bad3']:.2f}% | "
            f"ToM-EPE={tom_epe:.3f} ToM-Bad3={booster_m.get('tom_bad3', 0.0):.2f}% | "
            f"KITTI-Val EPE={kitti_m['epe']:.3f} Bad3={kitti_m['bad3']:.2f}%",
            flush=True,
        )

        save_checkpoint(model, optimizer, stage_idx, epoch, record, save_dir / "latest.pth")
        composite_score = 0.65 * tom_epe + 0.35 * kitti_m["epe"]
        if composite_score < best_score_ref[0]:
            best_score_ref[0] = composite_score
            save_checkpoint(
                model,
                optimizer,
                stage_idx,
                epoch,
                record,
                save_dir / "best_tom.pth",
                also_save_deploy=save_dir / "best_deploy.pth",
            )
            print(f"  -> New Best Checkpoint saved (composite_score={composite_score:.3f})", flush=True)

        if max_steps_override is not None:
            break


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PrismaStereo 3-Stage Non-Lambertian Trainer")
    p.add_argument("--version", type=str, default="v3", choices=["v1", "v2", "v3", "v4"])
    p.add_argument("--stage", type=str, default="all", choices=["1", "2", "3", "all", "smoke_test"])
    p.add_argument("--max_disp", type=int, default=192)
    p.add_argument("--crop_h", type=int, default=320)
    p.add_argument("--crop_w", type=int, default=736)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs_s1", type=int, default=16)
    p.add_argument("--epochs_s2", type=int, default=24)
    p.add_argument("--epochs_s3", type=int, default=30)
    p.add_argument("--lr_s1", type=float, default=4e-4)
    p.add_argument("--lr_s2", type=float, default=2e-4)
    p.add_argument("--lr_s3", type=float, default=8e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data_root", type=str, default="/mnt/sda1/liushubin/datasets")
    p.add_argument("--booster_raw", type=str, default="/mnt/sda1/zhangtianxin/data/booster/gt/train/balanced")
    p.add_argument("--public_lite_json", type=str, default="/mnt/sda1/liushubin/ffs_remote/data_public_lite/dataset_index.json")
    p.add_argument("--mono_teacher_ckpt", type=str, default="/mnt/sda1/zhangtianxin/ckpt/mono/depth_anything_v2_vits.pth")
    p.add_argument("--fs_code_dir", type=str, default="/mnt/sda1/zhangtianxin/code/FoundationStereo")
    p.add_argument("--dinov2_repo", type=str, default="/mnt/sda1/liushubin/.cache/torch/hub/facebookresearch_dinov2_main")
    p.add_argument("--save_dir", type=str, default="/mnt/sda1/liushubin/PrismaStereo/checkpoints/v3")
    p.add_argument("--resume", type=str, default="")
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

    print(
        f"PrismaStereo Trainer | Version={args.version} | Stage={args.stage} | "
        f"Device={device} | BF16={use_bf16} | Crop={args.crop_h}x{args.crop_w} | SaveDir={save_dir}",
        flush=True,
    )

    # 1. Prepare Booster Quarter-res cache
    booster_cache_dir = data_root / "booster_cache"
    if args.stage == "smoke_test":
        # Fast subset cache (2 train scenes + 2 val scenes) for quick end-to-end GPU smoke test
        prepare_booster_cache(
            args.booster_raw,
            booster_cache_dir,
            only_scenes=["TV1", "Bucket", "Bedroom", "TV"],
        )
    else:
        print("[Data] Ensuring full 38-scene Booster Quarter cache...", flush=True)
        prepare_booster_cache(args.booster_raw, booster_cache_dir)

    # 2. Build Model, Loss, and Frozen Privileged Monocular Teacher
    model, criterion = build_version(args.version, max_disp=args.max_disp)
    model = model.to(device)
    criterion = criterion.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Model] {model.__class__.__name__} initialized ({n_params:.3f}M train params)", flush=True)

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"[Resume] Loaded weights from {args.resume}", flush=True)

    teacher = None
    if not args.disable_teacher and args.version in ("v3", "v4"):
        teacher = PrivilegedMonoTeacher(
            ckpt_path=args.mono_teacher_ckpt,
            fs_code_dir=args.fs_code_dir,
            local_dinov2_repo=args.dinov2_repo,
            device=device,
        )

    # 3. Build Validation Loaders (Zero Train-Val Leakage)
    booster_val_ds = BoosterCachedDataset(booster_cache_dir, split="val", augmentor=None)
    kitti_val_ds = PublicLiteDataset(args.public_lite_json, subsets=("kitti15",), split="val", augmentor=None)
    booster_val_loader = DataLoader(booster_val_ds, batch_size=1, shuffle=False, num_workers=2)
    kitti_val_loader = DataLoader(kitti_val_ds, batch_size=1, shuffle=False, num_workers=2)
    print(f"[Val] Booster-Val={len(booster_val_ds)} pairs | KITTI15-Val={len(kitti_val_ds)} pairs", flush=True)

    metrics_history: List[Dict[str, Any]] = []
    best_score_ref = [float("inf")]

    # Fast GPU Smoke Test Mode
    if args.stage == "smoke_test":
        aug = StereoAugmentor(
            crop_h=args.crop_h,
            crop_w=args.crop_w,
            max_disp=float(args.max_disp),
            enable_specular_synth=True,
            enable_transparent_compositing=True,
        )
        b_tr = BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug, repeat=2)
        p_tr = PublicLiteDataset(args.public_lite_json, split="train", augmentor=aug)
        smoke_ds = ConcatDataset([b_tr, p_tr])
        run_stage(
            stage_idx=0,
            model=model,
            criterion=criterion,
            teacher=teacher,
            train_dataset=smoke_ds,
            booster_val_loader=booster_val_loader,
            kitti_val_loader=kitti_val_loader,
            device=device,
            save_dir=save_dir / "smoke_test",
            epochs=1,
            batch_size=min(args.batch_size, 4),
            grad_accum=1,
            max_lr=args.lr_s1,
            num_workers=2,
            max_disp=args.max_disp,
            use_bf16=use_bf16,
            metrics_history=metrics_history,
            best_score_ref=best_score_ref,
            max_steps_override=4,
        )
        print("[PASS] RTX 3090 CUDA Smoke Test completed cleanly!", flush=True)
        return 0

    stages_to_run = [1, 2, 3] if args.stage == "all" else [int(args.stage)]

    # Discover downloaded synthetic datasets
    vkitti_dir = data_root / "vkitti2"
    sf_dir = data_root / "sceneflow"

    for st in stages_to_run:
        if st == 1:
            aug_s1 = StereoAugmentor(
                crop_h=args.crop_h,
                crop_w=args.crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=False,
            )
            parts: List[Dataset] = []
            vk = VKITTI2Dataset(vkitti_dir, augmentor=aug_s1)
            sf = SceneFlowDataset(sf_dir, augmentor=aug_s1)
            print(f"[Stage 1 Data] VKITTI2={len(vk)} pairs | SceneFlow(Driving+Monkaa)={len(sf)} pairs", flush=True)
            if len(vk) > 0:
                parts.append(vk)
            if len(sf) > 0:
                parts.append(sf)
            if not parts:
                print("[Stage 1] No synthetic datasets found; falling back to Booster+PublicLite warmup.", flush=True)
                parts.append(BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_s1, repeat=10))
                parts.append(PublicLiteDataset(args.public_lite_json, split="train", augmentor=aug_s1, repeat=8))
            train_ds = ConcatDataset(parts)
            run_stage(
                stage_idx=1,
                model=model,
                criterion=criterion,
                teacher=teacher,
                train_dataset=train_ds,
                booster_val_loader=booster_val_loader,
                kitti_val_loader=kitti_val_loader,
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
            )

        elif st == 2:
            aug_s2 = StereoAugmentor(
                crop_h=args.crop_h,
                crop_w=args.crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=True,
                p_specular=0.45,
                p_transparent=0.35,
            )
            parts = [BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_s2, repeat=16)]
            vk = VKITTI2Dataset(vkitti_dir, augmentor=aug_s2)
            sf = SceneFlowDataset(sf_dir, augmentor=aug_s2)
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
                booster_val_loader=booster_val_loader,
                kitti_val_loader=kitti_val_loader,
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
            )

        elif st == 3:
            aug_s3 = StereoAugmentor(
                crop_h=args.crop_h,
                crop_w=args.crop_w,
                max_disp=float(args.max_disp),
                enable_specular_synth=True,
                enable_transparent_compositing=True,
                p_specular=0.30,
                p_transparent=0.25,
            )
            parts = [
                BoosterCachedDataset(booster_cache_dir, split="train", augmentor=aug_s3, repeat=20),
                PublicLiteDataset(args.public_lite_json, subsets=("kitti15",), split="train", augmentor=aug_s3, repeat=10),
                PublicLiteDataset(args.public_lite_json, subsets=("middlebury_q", "eth3d"), split="train", augmentor=aug_s3, repeat=25),
            ]
            vk = VKITTI2Dataset(vkitti_dir, augmentor=aug_s3)
            sf = SceneFlowDataset(sf_dir, augmentor=aug_s3)
            if len(vk) > 0:
                parts.append(SubsampleDataset(vk, max_samples=1500, seed=args.seed + 4))
            if len(sf) > 0:
                parts.append(SubsampleDataset(sf, max_samples=1500, seed=args.seed + 5))
            train_ds = ConcatDataset(parts)
            run_stage(
                stage_idx=3,
                model=model,
                criterion=criterion,
                teacher=teacher,
                train_dataset=train_ds,
                booster_val_loader=booster_val_loader,
                kitti_val_loader=kitti_val_loader,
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
            )

    print(f"\n[DONE] All requested stages completed! Best composite score={best_score_ref[0]:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
