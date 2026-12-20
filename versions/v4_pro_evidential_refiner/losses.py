"""Loss functions for PrismaStereo-V4-Pro (V3 losses + Student-t Normal-Inverse-Gamma Evidential Loss)."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrismaStereoLossV4(nn.Module):
    """Multi-task + Privileged Distillation + Deep Evidential NIG Regression Loss for PrismaStereo-V4-Pro."""

    def __init__(
        self,
        max_disp: int = 192,
        w_full: float = 1.0,
        w_quarter: float = 0.45,
        w_planar: float = 0.4,
        w_bg: float = 0.35,
        w_order: float = 0.25,
        w_cvc: float = 0.35,
        w_normal: float = 0.3,
        w_tom: float = 0.25,
        w_distill: float = 0.3,
        w_nig: float = 0.25,
        nig_reg_lambda: float = 0.01,
        cvc_sigma: float = 1.2,
    ) -> None:
        super().__init__()
        self.max_disp = float(max_disp)
        self.max_disp_quarter = max_disp // 4
        self.w_full = w_full
        self.w_quarter = w_quarter
        self.w_planar = w_planar
        self.w_bg = w_bg
        self.w_order = w_order
        self.w_cvc = w_cvc
        self.w_normal = w_normal
        self.w_tom = w_tom
        self.w_distill = w_distill
        self.w_nig = w_nig
        self.nig_reg_lambda = nig_reg_lambda
        self.cvc_sigma = cvc_sigma

    def _bimodal_cvc_loss(
        self,
        cost_logits: torch.Tensor,
        disp_fg_q: torch.Tensor,
        valid_q: torch.Tensor,
        disp_bg_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        d_bins = torch.arange(self.max_disp_quarter, device=cost_logits.device, dtype=cost_logits.dtype).view(
            1, -1, 1, 1
        )
        fg_dist = torch.exp(-torch.abs(d_bins - disp_fg_q) / self.cvc_sigma)
        if disp_bg_q is not None:
            has_bg = ((disp_bg_q > 0.0) & (disp_bg_q < disp_fg_q - 0.5)).to(cost_logits.dtype)
            target_dist = fg_dist + 0.5 * has_bg * torch.exp(-torch.abs(d_bins - disp_bg_q) / self.cvc_sigma)
        else:
            target_dist = fg_dist
        target_prob = target_dist / (target_dist.sum(dim=1, keepdim=True) + 1e-6)
        kl = -(target_prob * F.log_softmax(cost_logits, dim=1)).sum(dim=1, keepdim=True)
        return (kl * valid_q).sum() / (valid_q.sum() + 1e-6)

    @staticmethod
    def _ssi_gradient_distillation_loss(pred: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        b = pred.shape[0]
        p_flat = pred.view(b, -1)
        t_flat = teacher.view(b, -1)
        p_norm = (pred - p_flat.mean(dim=1).view(b, 1, 1, 1)) / (p_flat.std(dim=1).view(b, 1, 1, 1) + 1e-5)
        t_norm = (teacher - t_flat.mean(dim=1).view(b, 1, 1, 1)) / (t_flat.std(dim=1).view(b, 1, 1, 1) + 1e-5)
        l_val = F.l1_loss(p_norm, t_norm)
        l_dx = F.l1_loss(p_norm[:, :, :, 1:] - p_norm[:, :, :, :-1], t_norm[:, :, :, 1:] - t_norm[:, :, :, :-1])
        l_dy = F.l1_loss(p_norm[:, :, 1:, :] - p_norm[:, :, :-1, :], t_norm[:, :, 1:, :] - t_norm[:, :, :-1, :])
        return l_val + 0.5 * (l_dx + l_dy)

    def _evidential_nig_loss(
        self,
        gamma: torch.Tensor,
        nu: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Student-t NIG Negative Log-Likelihood + Evidence Regularizer (Amini et al., NeurIPS 2020)."""
        # Operate in normalized quarter-scale disparity units for numerical stability
        err = (target - gamma) / 4.0
        two_b_lam = 2.0 * beta * (1.0 + nu)
        nll = (
            0.5 * torch.log(math.pi / nu)
            - alpha * torch.log(two_b_lam.clamp(min=1e-6))
            + (alpha + 0.5) * torch.log((err * err * nu + two_b_lam).clamp(min=1e-6))
            + torch.lgamma(alpha)
            - torch.lgamma(alpha + 0.5)
        )
        reg = torch.abs(err) * (2.0 * nu + alpha)
        loss = nll + self.nig_reg_lambda * reg
        return (loss * valid).sum() / (valid.sum() + 1e-6)

    def forward(
        self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        disp_gt = targets["disp_gt"].float()
        disp_pred = outputs["disp"].float()
        disp_q_pred = outputs["disp_fg_quarter"].float()
        disp_p_pred = outputs["disp_planar"].float()
        disp_bg_pred = outputs["disp_bg"].float()
        cost_logits = outputs["cost_logits"].float()

        valid = ((disp_gt > 0.0) & (disp_gt < self.max_disp)).float()
        loss_full = (F.smooth_l1_loss(disp_pred, disp_gt, reduction="none", beta=1.0) * valid).sum() / (
            valid.sum() + 1e-6
        )

        pad_h = disp_q_pred.shape[-2] * 4 - disp_gt.shape[-2]
        pad_w = disp_q_pred.shape[-1] * 4 - disp_gt.shape[-1]
        need_pad = pad_h > 0 or pad_w > 0
        disp_gt_aligned = F.pad(disp_gt, (0, pad_w, pad_h, 0), mode="constant", value=0.0) if need_pad else disp_gt

        disp_gt_q = F.interpolate(disp_gt_aligned, size=disp_q_pred.shape[-2:], mode="nearest")
        valid_q = ((disp_gt_q > 0.0) & (disp_gt_q < self.max_disp)).float()
        loss_q = (
            F.smooth_l1_loss(disp_q_pred, disp_gt_q, reduction="none", beta=1.0) * valid_q
        ).sum() / (valid_q.sum() + 1e-6)

        disp_gt_8 = F.interpolate(disp_gt_aligned, size=disp_p_pred.shape[-2:], mode="nearest")
        valid_8 = ((disp_gt_8 > 0.0) & (disp_gt_8 < self.max_disp)).float()
        loss_planar = (
            F.smooth_l1_loss(disp_p_pred, disp_gt_8, reduction="none", beta=1.0) * valid_8
        ).sum() / (valid_8.sum() + 1e-6)

        loss_bg = torch.tensor(0.0, device=disp_gt.device, dtype=torch.float32)
        disp_bg_q_gt = None
        if "disp_bg_gt" in targets:
            disp_bg_gt = targets["disp_bg_gt"].float()
            valid_bg = ((disp_bg_gt > 0.0) & (disp_bg_gt < self.max_disp)).float()
            loss_bg = (
                F.smooth_l1_loss(disp_bg_pred, disp_bg_gt, reduction="none", beta=1.0) * valid_bg
            ).sum() / (valid_bg.sum() + 1e-6)
            disp_bg_aligned = F.pad(disp_bg_gt, (0, pad_w, pad_h, 0), mode="constant", value=0.0) if need_pad else disp_bg_gt
            disp_bg_q_gt = F.interpolate(disp_bg_aligned, size=disp_gt_q.shape[-2:], mode="nearest") / 4.0

        loss_order = F.relu(disp_bg_pred - disp_pred).mean()
        loss_cvc = self._bimodal_cvc_loss(cost_logits, disp_gt_q / 4.0, valid_q, disp_bg_q_gt)

        loss_normal = torch.tensor(0.0, device=disp_gt.device, dtype=torch.float32)
        if "normal_gt" in targets:
            normal_pred = outputs["surface_normal"].float()
            normal_gt_src = targets["normal_gt"].float()
            if need_pad:
                normal_gt_src = F.pad(normal_gt_src, (0, pad_w, pad_h, 0), mode="replicate")
            normal_gt_8 = F.normalize(
                F.interpolate(normal_gt_src, size=normal_pred.shape[-2:], mode="bilinear", align_corners=False),
                p=2,
                dim=1,
                eps=1e-6,
            )
            loss_normal = (1.0 - (normal_pred * normal_gt_8).sum(dim=1, keepdim=True)).mean()

        loss_tom = torch.tensor(0.0, device=disp_gt.device, dtype=torch.float32)
        tom_logits = outputs["tom_logits"].float()
        if "tom_mask" in targets:
            tom_src = targets["tom_mask"].float()
            if tom_src.dim() == 3:
                tom_src = tom_src.unsqueeze(1)
            if need_pad:
                tom_src = F.pad(tom_src, (0, pad_w, pad_h, 0), mode="constant", value=-100.0)
            tom_gt_8 = F.interpolate(tom_src, size=tom_logits.shape[-2:], mode="nearest").squeeze(1).long()
            valid_cls = (tom_gt_8 >= 0) & (tom_gt_8 <= 3)
            tom_gt_8 = torch.where(valid_cls, tom_gt_8, torch.full_like(tom_gt_8, -100))
            if valid_cls.any():
                loss_tom = F.cross_entropy(tom_logits, tom_gt_8, ignore_index=-100)

        loss_distill = torch.tensor(0.0, device=disp_gt.device, dtype=torch.float32)
        if "teacher_mono_disp" in targets:
            t_src = targets["teacher_mono_disp"].float()
            if need_pad:
                t_src = F.pad(t_src, (0, pad_w, pad_h, 0), mode="replicate")
            t_mono_8 = F.interpolate(
                t_src, size=outputs["disp_mono_aligned"].shape[-2:], mode="bilinear", align_corners=False
            )
            loss_distill = self._ssi_gradient_distillation_loss(outputs["disp_mono_aligned"].float(), t_mono_8)

        loss_nig = self._evidential_nig_loss(
            outputs["nig_gamma"].float(),
            outputs["nig_nu"].float(),
            outputs["nig_alpha"].float(),
            outputs["nig_beta"].float(),
            disp_gt_q,
            valid_q,
        )

        total = (
            self.w_full * loss_full
            + self.w_quarter * loss_q
            + self.w_planar * loss_planar
            + self.w_bg * loss_bg
            + self.w_order * loss_order
            + self.w_cvc * loss_cvc
            + self.w_normal * loss_normal
            + self.w_tom * loss_tom
            + self.w_distill * loss_distill
            + self.w_nig * loss_nig
        )
        return {
            "total_loss": total,
            "loss_full": loss_full.detach(),
            "loss_quarter": loss_q.detach(),
            "loss_planar": loss_planar.detach(),
            "loss_bg": loss_bg.detach(),
            "loss_order": loss_order.detach(),
            "loss_cvc": loss_cvc.detach(),
            "loss_normal": loss_normal.detach(),
            "loss_tom": loss_tom.detach(),
            "loss_distill": loss_distill.detach(),
            "loss_nig": loss_nig.detach(),
        }
