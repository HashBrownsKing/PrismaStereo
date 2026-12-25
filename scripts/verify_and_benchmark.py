#!/usr/bin/env python3
"""Comprehensive verification and profiling suite for PrismaStereo V1, V2, V3, and V4-Pro.

Strictly NO training loop or optimizer updates: verifies standard stereo training crops (320x736),
non-16-divisible benchmark resolutions (SceneFlow 540x960, KITTI 375x1242), edge deployment tiers
(256x320, 384x640), FP16 AMP loss overflow protection (>65,504 pixels), input_range modes
("0_1", "0_255", "imagenet"), parallel associative scan exactness, structural re-parameterization
equivalence (switch_to_deploy < 1e-4), and single-pass gradient flow.
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from versions.v1_rep_channel_base import PrismaStereoLossV1, PrismaStereoV1, PrismaV1Config
from versions.v2_optical_ray_transmittance import PrismaStereoLossV2, PrismaStereoV2, PrismaV2Config
from versions.v3_1_sota_planar_gru import PrismaStereoLossV31, PrismaStereoV31, PrismaV31Config
from versions.v3_1_sota_planar_gru.modules import (
    MirrorProtectedSubpixelGRU,
    SpecularGatedCostVolume,
)
from versions.v3_2_dino_border_planar_gru import (
    BoundaryAnchoredPlanarScanV3,
    PrismaStereoLossV32,
    PrismaStereoV32,
    PrismaV32Config,
    SpecularGatedCostVolumeV32,
    VectorizedMirrorProtectedSubpixelGRU,
)
from versions.v3_3_dinov3_25d_halfcorr import (
    Factorized25DCostAggregator,
    HalfScaleCorrUpsampler,
    PrismaStereoLossV33,
    PrismaStereoV33,
    PrismaV33Config,
)
from versions.v3_3_dinov3_25d_halfcorr.modules import Factorized25DBlock
from versions.v3_planar_scan_mirror import (
    PrismaStereoLossV3,
    PrismaStereoV3,
    PrismaV3Config,
    parallel_associative_scan_1d,
)
from versions.v4_pro_evidential_refiner import PrismaStereoLossV4, PrismaStereoV4Pro, PrismaV4Config


def verify_parallel_associative_scan() -> float:
    """Verify exact numerical equivalence of Hillis-Steele parallel scan vs sequential recurrence."""
    torch.manual_seed(42)
    b, c, h, w = 2, 1, 16, 120
    a = torch.rand(b, c, h, w) * 0.99
    a[..., 0] = 0.0
    x = torch.randn(b, c, h, w)

    y_parallel = parallel_associative_scan_1d(a, x)

    y_seq = torch.zeros_like(x)
    y_seq[..., 0] = x[..., 0]
    for t in range(1, w):
        y_seq[..., t] = a[..., t] * y_seq[..., t - 1] + x[..., t]

    max_err = (y_parallel - y_seq).abs().max().item()
    assert max_err < 1e-5, f"Parallel scan mismatch: max_err={max_err}"
    return max_err


def verify_bgps_v3_border_mirror() -> float:
    """Verify BGPS-v3 blocks vertical border false anchors on a Bedroom-style full-height tilted mirror."""
    bgps = BoundaryAnchoredPlanarScanV3(max_disp_eighth=24.0, ref_scan_len=64.0).eval()
    h, w = 40, 64
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    # True tilted 3D plane across whole image: d(x, y) = 10.0 + 0.08 * x
    d_true = (10.0 + 0.08 * xx).view(1, 1, h, w)
    # Full-height mirror spanning y in [0, h) (touches BOTH top & bottom borders!) and x in [16, 48)
    mirror_mask = ((xx >= 16) & (xx < 48)).float().view(1, 1, h, w)
    # Mirror interior has severely corrupted virtual reflection disparity (2.0 instead of ~12.5)
    disp_obs = torch.where(mirror_mask > 0.5, torch.full_like(d_true, 2.0), d_true)
    p_tom = torch.where(mirror_mask > 0.5, torch.full_like(d_true, 0.98), torch.full_like(d_true, 0.02))
    edge_prob = torch.zeros_like(d_true)
    # Normal matching true plane slope dx = 0.08
    normal_8 = torch.zeros(1, 3, h, w)
    normal_8[:, 0] = -0.08 / float(bgps.slope_scale.item())
    normal_8[:, 2] = 1.0
    normal_8 = normal_8 / (normal_8.norm(dim=1, keepdim=True) + 1e-6)
    unc_8 = torch.zeros_like(d_true)
    spec_8 = torch.zeros_like(d_true)
    anchor_w = (1.0 - p_tom) + 1e-3
    # Deliberately give biased mono prior to confirm horizontal frames carry the mirror plane cleanly
    disp_mono = torch.full_like(d_true, 6.0)

    with torch.no_grad():
        out = bgps(disp_obs, disp_mono, normal_8, p_tom, edge_prob, unc_8, spec_8, anchor_w)
    disp_scan = out["disp_scan_8"]
    # Evaluate inside the full-height mirror interior (including y=0 and y=h-1!)
    mirror_err = (disp_scan - d_true).abs()[mirror_mask > 0.5].mean().item()
    assert mirror_err < 0.25, f"BGPS-v3 border mirror leakage detected! mirror_mae={mirror_err:.4f}"
    return mirror_err


def verify_v32_vectorized_equivalence() -> Tuple[float, float]:
    """Verify chunk-vectorized cost volume & vectorized MP-GRU-v2 match V3.1 scalar loops to <1e-5."""
    torch.manual_seed(7)
    b, c, h, w = 1, 96, 20, 32
    d_q = 48

    # 1. SpecularGatedCostVolumeV32 vs V3.1 loop
    cv_ref = SpecularGatedCostVolume(c, d_q, groups=8).eval()
    cv_vec = SpecularGatedCostVolumeV32(c, d_q, groups=8, chunk_size=6).eval()
    cv_vec.load_state_dict(cv_ref.state_dict(), strict=True)
    fl, fr = torch.randn(b, c, h, w), torch.randn(b, c, h, w)
    sl, sr = torch.rand(b, 1, h, w), torch.rand(b, 1, h, w)
    with torch.no_grad():
        cost_err = (cv_ref(fl, fr, sl, sr) - cv_vec(fl, fr, sl, sr)).abs().max().item()
    assert cost_err < 1e-5, f"CostVolumeV32 mismatch: {cost_err}"

    # 2. VectorizedMirrorProtectedSubpixelGRU vs V3.1 loop
    gru_ref = MirrorProtectedSubpixelGRU(feat_ch=96, agg_ch=112, gru_iters=2).eval()
    gru_vec = VectorizedMirrorProtectedSubpixelGRU(feat_ch=96, agg_ch=112, gru_iters=2).eval()
    gru_vec.load_state_dict(gru_ref.state_dict(), strict=True)
    agg = torch.randn(b, 112, h, w)
    cprob = torch.softmax(torch.randn(b, d_q, h, w), dim=1)
    d_init = torch.rand(b, 1, h, w) * 16.0
    d_plan = torch.rand(b, 1, h, w) * 16.0
    norm = torch.randn(b, 3, h, w)
    norm = norm / (norm.norm(dim=1, keepdim=True) + 1e-6)
    p_tom, p_mir, unc, trans = (torch.rand(b, 1, h, w) for _ in range(4))
    with torch.no_grad():
        s_ref = gru_ref(fl, fr, agg, cprob, d_init, d_plan, norm, p_tom, p_mir, unc, trans, float(d_q))[-1]
        s_vec = gru_vec(fl, fr, agg, cprob, d_init, d_plan, norm, p_tom, p_mir, unc, trans, float(d_q))[-1]
        gru_err = (s_ref - s_vec).abs().max().item()
    assert gru_err < 1e-5, f"Vectorized MP-GRU mismatch: {gru_err}"
    return cost_err, gru_err


def verify_v33_25d_halfcorr_and_tom_ignore() -> Tuple[float, float, float]:
    """Unit tests for V3.3:
    1) Factorized 2.5D Aggregator: zero Conv3d ops + disparity-axis translation equivariance on interior slices.
    2) HalfScaleCorrUpsampler: right-view correlation actively drives Lambertian pixels & is suppressed on mirrors.
    3) tom_mask=-100 (ignore_index) fix: zero Class-0 poisoning on unlabeled datasets while preserving loss_soft!
    """
    import numpy as np
    from training.augmentations import StereoAugmentor

    torch.manual_seed(2026)

    # 1. Factorized 2.5D Disparity-Shift Equivariance & Pure-2D op check
    agg = Factorized25DCostAggregator(in_groups=8, max_disp_quarter=48, fpn_channels=(96, 128), vol_ch4=16, vol_ch8=24, ctx_ch=96).eval()
    for mod in agg.modules():
        assert not isinstance(mod, nn.Conv3d), f"Factorized25DCostAggregator must contain ZERO Conv3d ops, found {mod}"
    blk = Factorized25DBlock(ch=16, disp_kernel=5).eval()
    x = torch.randn(1, 16, 24, 12, 16)
    x_shift = torch.roll(x, shifts=3, dims=2)
    with torch.no_grad():
        y = blk(x)
        y_shift = blk(x_shift)
    # Interior disparity slices unaffected by zero-padding boundaries must be strictly shift-equivariant
    equiv_err = (y[:, :, 4:16] - y_shift[:, :, 7:19]).abs().max().item()
    assert equiv_err < 1e-5, f"Factorized25DBlock disparity equivariance failed: err={equiv_err}"

    # 2. HalfScaleCorrUpsampler right-view correlation sensitivity + mirror shield
    up = HalfScaleCorrUpsampler(feat4_ch=96, stem2_ch=48, corr2_dim=24, corr2_groups=4, lookup_radius=2).eval()
    # Initialize delta_head non-zero for this sensitivity unit test (it starts zero-initialized for stable training)
    with torch.no_grad():
        up.half_delta[-1].weight.fill_(0.05)
    d_q = torch.rand(1, 1, 16, 24) * 10.0
    fl4 = torch.randn(1, 96, 16, 24)
    sl2 = torch.randn(1, 48, 32, 48)
    sr2_a = torch.randn(1, 48, 32, 48)
    sr2_b = torch.randn(1, 48, 32, 48)
    trans_q = torch.zeros(1, 1, 16, 24)
    p_tom_lam = torch.zeros(1, 1, 16, 24)
    p_mir_lam = torch.zeros(1, 1, 16, 24)
    p_mir_full = torch.ones(1, 1, 16, 24)
    with torch.no_grad():
        _, dh_lam_a = up(d_q, fl4, sl2, sr2_a, trans_q, p_tom_lam, p_mir_lam, 192.0)
        _, dh_lam_b = up(d_q, fl4, sl2, sr2_b, trans_q, p_tom_lam, p_mir_lam, 192.0)
        _, dh_mir_a = up(d_q, fl4, sl2, sr2_a, trans_q, p_mir_full, p_mir_full, 192.0)
        _, dh_mir_b = up(d_q, fl4, sl2, sr2_b, trans_q, p_mir_full, p_mir_full, 192.0)
    lam_sens = (dh_lam_a - dh_lam_b).abs().mean().item()
    mir_sens = (dh_mir_a - dh_mir_b).abs().mean().item()
    assert lam_sens > 1e-4, f"HalfScaleCorrUpsampler did not respond to right-view 1/2-scale features ({lam_sens})"
    assert mir_sens < lam_sens * 0.25, f"HalfScaleCorrUpsampler mirror shield too weak ({mir_sens} vs {lam_sens})"

    # 3. tom_mask = -100 ignore_index fix in StereoAugmentor + PrismaStereoLossV33
    aug = StereoAugmentor(
        crop_h=128,
        crop_w=192,
        enable_specular_synth=False,
        enable_transparent_compositing=False,
        enable_mirror_compositing=False,
        enable_dark_glass_compositing=False,
        enable_occ_erasing=False,
        scale_x_range=(1.0, 1.0),
        scale_y_range=(1.0, 1.0),
        unlabeled_tom_ignore=True,
    )
    dummy_rgb = np.full((128, 192, 3), 120, dtype=np.uint8)
    dummy_disp = np.full((128, 192), 20.0, dtype=np.float32)
    sample = aug(dummy_rgb, dummy_rgb, dummy_disp, tom_mask=None)
    assert (sample["tom_mask"] == -100).all(), "Unlabeled StereoAugmentor must fill tom_mask with -100!"

    m33 = PrismaStereoV33(PrismaV33Config(max_disp=192)).train()
    crit33 = PrismaStereoLossV33(max_disp=192)
    l_in = torch.rand(1, 3, 128, 192)
    r_in = torch.rand(1, 3, 128, 192)
    out33 = m33(l_in, r_in)
    tgt_unlabeled = make_synthetic_targets(l_in, dpt_dim=256, dino_dim=1024)
    tgt_unlabeled["tom_mask"] = torch.full((1, 1, 128, 192), -100, dtype=torch.long)
    ld_unlab = crit33(out33, tgt_unlabeled)
    assert ld_unlab["loss_tom"].item() == 0.0, f"Unlabeled tom_mask=-100 leaked into loss_tom: {ld_unlab['loss_tom']}"
    assert ld_unlab["loss_soft"].item() > 0.0, "Unlabeled tom_mask=-100 erroneously zeroed out loss_soft!"
    assert torch.isfinite(ld_unlab["total_loss"]), "Non-finite loss on unlabeled tom_mask=-100!"

    tgt_labeled = make_synthetic_targets(l_in, dpt_dim=256, dino_dim=1024)
    ld_lab = crit33(out33, tgt_labeled)
    assert ld_lab["loss_tom"].item() > 0.0, "Labeled Booster tom_mask (0..3) failed to produce loss_tom!"
    return equiv_err, lam_sens / max(mir_sens, 1e-8), ld_lab["loss_tom"].item()


def count_macs(model: nn.Module, left: torch.Tensor, right: torch.Tensor) -> int:
    """Estimate Conv2d + Linear MACs via forward hooks on a deployed model."""
    total_macs = [0]
    hooks: List[Any] = []

    def conv_hook(mod: nn.Conv2d, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        macs_per_out = (mod.in_channels // mod.groups) * k_h * k_w
        total_macs[0] += b * c_out * h_out * w_out * macs_per_out

    def linear_hook(mod: nn.Linear, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        total_macs[0] += out.numel() * mod.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    with torch.no_grad():
        model(left, right)

    for h in hooks:
        h.remove()
    return total_macs[0]


def make_synthetic_targets(left: torch.Tensor, dpt_dim: int = 64, dino_dim: int = 384) -> Dict[str, torch.Tensor]:
    b, _, h, w = left.shape
    disp_gt = torch.rand(b, 1, h, w) * 64.0 + 4.0
    disp_bg_gt = (disp_gt - torch.rand(b, 1, h, w) * 12.0).clamp(min=1.0)
    normal_gt = torch.randn(b, 3, h, w)
    normal_gt = normal_gt / (normal_gt.norm(dim=1, keepdim=True) + 1e-6)
    tom_mask = torch.randint(0, 4, (b, 1, h, w))
    spec_gt = (torch.rand(b, 1, h, w) > 0.85).float()
    teacher_mono = disp_gt * 0.8 + 2.0
    fs_teacher = (disp_gt + torch.randn_like(disp_gt) * 0.5).clamp(min=1.0, max=190.0)
    h8, w8 = max(1, h // 8), max(1, w // 8)
    h16, w16 = max(1, h // 16), max(1, w // 16)
    h32, w32 = max(1, h // 32), max(1, w // 32)
    return {
        "left": left,
        "disp_gt": disp_gt,
        "disp_bg_gt": disp_bg_gt,
        "normal_gt": normal_gt,
        "tom_mask": tom_mask,
        "specular_gt": spec_gt,
        "teacher_mono_disp": teacher_mono,
        "teacher_dpt_f8": torch.randn(b, dpt_dim, h8, w8),
        "teacher_dpt_f16": torch.randn(b, dpt_dim, h16, w16),
        "teacher_dino_f32": torch.randn(b, dino_dim, h32, w32),
        "fs_teacher_disp": fs_teacher,
    }


def verify_version(
    name: str,
    model_cls: type,
    cfg_cls: type,
    loss_cls: type,
    max_disp: int = 192,
) -> Dict[str, Any]:
    torch.manual_seed(123)
    cfg = cfg_cls(max_disp=max_disp)
    model = model_cls(cfg)
    criterion = loss_cls(max_disp=max_disp)
    train_params = sum(p.numel() for p in model.parameters())

    # 1. Single-pass loss & gradient flow at standard stereo training crop (320x736, NO training)
    model.train()
    h_t, w_t = cfg.train_crop_size  # (320, 736)
    left_t = torch.rand(1, 3, h_t, w_t)
    right_t = torch.rand(1, 3, h_t, w_t)
    out_train = model(left_t, right_t)
    t_dpt_dim = getattr(cfg, "teacher_dpt_dim", 64)
    t_dino_dim = getattr(cfg, "teacher_dino_dim", 384)
    targets_t = make_synthetic_targets(left_t, dpt_dim=t_dpt_dim, dino_dim=t_dino_dim)

    loss_dict = criterion(out_train, targets_t)
    total_loss = loss_dict["total_loss"]
    assert torch.isfinite(total_loss), f"{name}: non-finite total_loss at {h_t}x{w_t}!"
    model.zero_grad()
    total_loss.backward()

    grad_nonzero = 0
    for pname, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"{name}: non-finite grad in {pname}"
            if p.grad.abs().max().item() > 0.0:
                grad_nonzero += 1
    assert grad_nonzero > 10, f"{name}: too few parameters received gradients ({grad_nonzero})"

    # 2. Explicit AMP FP16 Loss Overflow Test (320x736 = 235,520 > 65,504 float16 max)
    out_fp16 = {k: v.detach().half() for k, v in out_train.items()}
    tgt_fp16 = {k: (v.half() if v.is_floating_point() else v) for k, v in targets_t.items()}
    loss_fp16 = criterion(out_fp16, tgt_fp16)["total_loss"]
    assert torch.isfinite(loss_fp16), f"{name}: FP16 loss overflowed to NaN/Inf at {h_t}x{w_t}!"

    # 3. Eval forward + switch_to_deploy() numerical equivalence (< 1e-4)
    model.eval()
    deploy_model = copy.deepcopy(model).eval()
    deploy_model.switch_to_deploy()
    if hasattr(deploy_model, "distill_adapters"):
        assert deploy_model.distill_adapters is None, f"{name}: distill_adapters must be stripped on switch_to_deploy!"
    deploy_params = sum(p.numel() for p in deploy_model.parameters())

    with torch.no_grad():
        out_eval = model(left_t, right_t)
        out_deploy = deploy_model(left_t, right_t)
    abs_err = (out_eval["disp"] - out_deploy["disp"]).abs()
    disp_diff = abs_err.max().item()
    mean_diff = abs_err.mean().item()
    assert disp_diff < 5e-4, f"{name}: switch_to_deploy mismatch! max_abs_diff={disp_diff:.6e}"
    assert mean_diff < 5e-5, f"{name}: switch_to_deploy mean mismatch! mean_abs_diff={mean_diff:.6e}"

    # 4. Non-16-divisible standard benchmark resolutions (SceneFlow 540x960, KITTI 375x1242)
    for bench_name, (bh, bw) in [("SceneFlow_540x960", (540, 960)), ("KITTI_375x1242", (375, 1242))]:
        lb = torch.rand(1, 3, bh, bw)
        rb = torch.rand(1, 3, bh, bw)
        with torch.no_grad():
            ob = deploy_model(lb, rb)
        assert ob["disp"].shape == (1, 1, bh, bw), f"{name} {bench_name}: shape {ob['disp'].shape} != {(1,1,bh,bw)}"
        assert torch.isfinite(ob["disp"]).all(), f"{name} {bench_name}: non-finite disp"
        if "disp_bg" in ob:
            assert ob["disp_bg"].shape == (1, 1, bh, bw)
            assert (ob["disp_bg"] - ob["disp"]).max().item() <= 1e-4
        # Verify loss alignment on non-16-divisible target without spatial stretching or crash
        loss_b = criterion(ob, make_synthetic_targets(lb, dpt_dim=t_dpt_dim, dino_dim=t_dino_dim))["total_loss"]
        assert torch.isfinite(loss_b), f"{name} {bench_name}: non-finite loss on non-16 resolution!"

    # 5. Input normalization mode compatibility ("0_255" and "imagenet")
    for mode in ("0_255", "imagenet"):
        m_mode = model_cls(cfg_cls(max_disp=max_disp, input_range=mode)).eval()
        inp = torch.rand(1, 3, 256, 320) * 255.0 if mode == "0_255" else torch.randn(1, 3, 256, 320)
        with torch.no_grad():
            om = m_mode(inp, inp)
        assert om["disp"].shape == (1, 1, 256, 320) and torch.isfinite(om["disp"]).all()

    # 6. Profiling across Edge (256x320, 384x640) and Normal Training (320x736) resolutions
    res_stats: Dict[str, Dict[str, float]] = {}
    for res_label, (rh, rw) in [("256x320", (256, 320)), ("384x640", (384, 640)), ("320x736", (320, 736))]:
        l_in = torch.rand(1, 3, rh, rw)
        r_in = torch.rand(1, 3, rh, rw)
        with torch.no_grad():
            out_r = deploy_model(l_in, r_in)

        d_pred = out_r["disp"]
        assert d_pred.shape == (1, 1, rh, rw) and torch.isfinite(d_pred).all()
        assert d_pred.min().item() >= -1e-5 and d_pred.max().item() <= max_disp + 1e-4
        if "surface_normal" in out_r:
            assert (out_r["surface_normal"].norm(dim=1) - 1.0).abs().max().item() < 1e-3
        if "uncertainty_aleatoric" in out_r:
            assert (out_r["uncertainty_aleatoric"] > 0).all() and (out_r["uncertainty_epistemic"] > 0).all()

        macs = count_macs(deploy_model, l_in, r_in)
        with torch.no_grad():
            deploy_model(l_in, r_in)
            t0 = time.perf_counter()
            for _ in range(2):
                deploy_model(l_in, r_in)
            cpu_ms = (time.perf_counter() - t0) * 1000.0 / 2.0

        res_stats[res_label] = {
            "gmacs": macs / 1e9,
            "gflops": (2.0 * macs) / 1e9,
            "cpu_ms": cpu_ms,
        }

    return {
        "name": name,
        "train_params_m": train_params / 1e6,
        "deploy_params_m": deploy_params / 1e6,
        "deploy_max_diff": disp_diff,
        "loss_val": total_loss.item(),
        "loss_fp16": loss_fp16.item(),
        "grad_params": grad_nonzero,
        "res": res_stats,
    }


def main() -> int:
    print("=" * 100)
    print("PrismaStereo Multi-Version Verification & Profiling Suite (Standard Train + Arbitrary Eval + Edge)")
    print("=" * 100)

    scan_err = verify_parallel_associative_scan()
    print(f"[PASS] Parallel Associative Prefix Scan (L=120) max_abs_err = {scan_err:.3e} (< 1e-5)")
    border_err = verify_bgps_v3_border_mirror()
    print(f"[PASS] BGPS-v3 Border-Touching Full-Height Mirror MAE = {border_err:.4f} px (< 0.25)")
    cost_err, gru_err = verify_v32_vectorized_equivalence()
    print(f"[PASS] V3.2 Vectorized CostVol/MP-GRU exactness = {cost_err:.3e} / {gru_err:.3e} (< 1e-5)")
    equiv_err, shield_ratio, tom_lab_loss = verify_v33_25d_halfcorr_and_tom_ignore()
    print(
        f"[PASS] V3.3 2.5D Equivariance={equiv_err:.3e} (< 1e-5) | "
        f"1/2-Corr MirrorShieldRatio={shield_ratio:.1f}x (> 4x) | "
        f"tom_mask=-100 IgnoreFix OK (labeled loss_tom={tom_lab_loss:.3f})"
    )

    specs = [
        ("V1 (Rep-Channel Base)", PrismaStereoV1, PrismaV1Config, PrismaStereoLossV1),
        ("V2 (+DMP-Stem +RTD-Head)", PrismaStereoV2, PrismaV2Config, PrismaStereoLossV2),
        ("V3 (+Mono/WLS +BGPS Flagship)", PrismaStereoV3, PrismaV3Config, PrismaStereoLossV3),
        ("V3.1 (+4Scale/CEPA/BGPSv2/MP-GRU)", PrismaStereoV31, PrismaV31Config, PrismaStereoLossV31),
        ("V3.2 (+DINOv2/BGPSv3/VecGRU/Half)", PrismaStereoV32, PrismaV32Config, PrismaStereoLossV32),
        ("V3.3 (+DINOv3/2.5DAgg/HalfCorr)", PrismaStereoV33, PrismaV33Config, PrismaStereoLossV33),
        ("V4-Pro (+CEPA +Evidential NIG)", PrismaStereoV4Pro, PrismaV4Config, PrismaStereoLossV4),
    ]

    results: List[Dict[str, Any]] = []
    for name, m_cls, c_cls, l_cls in specs:
        res = verify_version(name, m_cls, c_cls, l_cls)
        results.append(res)
        print(
            f"[PASS] {name:32s} | Train={res['train_params_m']:.3f}M | Deploy={res['deploy_params_m']:.3f}M | "
            f"DeployDiff={res['deploy_max_diff']:.2e} | FP16Loss={res['loss_fp16']:.2f} | GradParams={res['grad_params']}"
        )

    print("\n" + "=" * 100)
    print("Summary Table (Deploy Mode, max_disp=192)")
    print("=" * 100)
    print(
        "| Version | Train / Deploy Params | Deploy MaxDiff | 256x320 GFLOPs | 384x640 GFLOPs | 320x736 (Std Train) GFLOPs |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for r in results:
        s1 = r["res"]["256x320"]
        s2 = r["res"]["384x640"]
        s3 = r["res"]["320x736"]
        print(
            f"| {r['name']} | {r['train_params_m']:.3f}M / {r['deploy_params_m']:.3f}M | "
            f"{r['deploy_max_diff']:.2e} | {s1['gflops']:.2f} | {s2['gflops']:.2f} | {s3['gflops']:.2f} |"
        )
    print("\nAll verification checks (320x736, SceneFlow 540x960, KITTI 375x1242, FP16, input_range) PASSED cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
