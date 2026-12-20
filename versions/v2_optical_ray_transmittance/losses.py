"""Loss functions for PrismaStereo-V2 (Dual-Layer Foreground/Background + Physical Order + Bimodal CVC)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrismaStereoLossV2(nn.Module):
    """Training loss suite for PrismaStereo-V2 with dual-layer transparency & specular supervision."""

    def __init__(
        self,
        max_disp: int = 192,
        w_full: float = 1.0,
        w_quarter: float = 0.5,
        w_bg: float = 0.4,
        w_order: float = 0.3,
        w_cvc: float = 0.4,
        w_spec: float = 0.15,
        cvc_sigma: float = 1.2,
    ) -> None:
        super().__init__()
        self.max_disp = float(max_disp)
        self.max_disp_quarter = max_disp // 4
        self.w_full = w_full
        self.w_quarter = w_quarter
        self.w_bg = w_bg
        self.w_order = w_order
        self.w_cvc = w_cvc
        self.w_spec = w_spec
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
            bg_dist = torch.exp(-torch.abs(d_bins - disp_bg_q) / self.cvc_sigma)
            target_dist = fg_dist + 0.5 * has_bg * bg_dist
        else:
            target_dist = fg_dist
        target_prob = target_dist / (target_dist.sum(dim=1, keepdim=True) + 1e-6)
        log_prob = F.log_softmax(cost_logits, dim=1)
        kl = -(target_prob * log_prob).sum(dim=1, keepdim=True)
        return (kl * valid_q).sum() / (valid_q.sum() + 1e-6)

    def forward(
        self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        disp_gt = targets["disp_gt"].float()
        disp_pred = outputs["disp"].float()
        disp_q_pred = outputs["disp_fg_quarter"].float()
        disp_bg_pred = outputs["disp_bg"].float()
        cost_logits = outputs["cost_logits"].float()

        valid = ((disp_gt > 0.0) & (disp_gt < self.max_disp)).float()
        loss_full = (F.smooth_l1_loss(disp_pred, disp_gt, reduction="none", beta=1.0) * valid).sum() / (
            valid.sum() + 1e-6
        )

        pad_h = disp_q_pred.shape[-2] * 4 - disp_gt.shape[-2]
        pad_w = disp_q_pred.shape[-1] * 4 - disp_gt.shape[-1]
        disp_gt_aligned = F.pad(disp_gt, (0, pad_w, pad_h, 0), mode="constant", value=0.0) if (pad_h > 0 or pad_w > 0) else disp_gt

        disp_gt_q = F.interpolate(disp_gt_aligned, size=disp_q_pred.shape[-2:], mode="nearest")
        valid_q = ((disp_gt_q > 0.0) & (disp_gt_q < self.max_disp)).float()
        loss_q = (
            F.smooth_l1_loss(disp_q_pred, disp_gt_q, reduction="none", beta=1.0) * valid_q
        ).sum() / (valid_q.sum() + 1e-6)

        loss_bg = torch.tensor(0.0, device=disp_gt.device, dtype=torch.float32)
        disp_bg_q_gt = None
        if "disp_bg_gt" in targets:
            disp_bg_gt = targets["disp_bg_gt"].float()
            valid_bg = ((disp_bg_gt > 0.0) & (disp_bg_gt < self.max_disp)).float()
            loss_bg = (
                F.smooth_l1_loss(disp_bg_pred, disp_bg_gt, reduction="none", beta=1.0) * valid_bg
            ).sum() / (valid_bg.sum() + 1e-6)
            disp_bg_aligned = F.pad(disp_bg_gt, (0, pad_w, pad_h, 0), mode="constant", value=0.0) if (pad_h > 0 or pad_w > 0) else disp_bg_gt
            disp_bg_q_gt = F.interpolate(disp_bg_aligned, size=disp_gt_q.shape[-2:], mode="nearest") / 4.0

        loss_order = F.relu(disp_bg_pred - disp_pred).mean()
        loss_cvc = self._bimodal_cvc_loss(cost_logits, disp_gt_q / 4.0, valid_q, disp_bg_q_gt)

        loss_spec = torch.tensor(0.0, device=disp_gt.device, dtype=torch.float32)
        if "specular_gt" in targets:
            spec_pred = outputs["specular_mask"].float().clamp(1e-5, 1.0 - 1e-5)
            loss_spec = F.binary_cross_entropy(spec_pred, targets["specular_gt"].float())

        total = (
            self.w_full * loss_full
            + self.w_quarter * loss_q
            + self.w_bg * loss_bg
            + self.w_order * loss_order
            + self.w_cvc * loss_cvc
            + self.w_spec * loss_spec
        )
        return {
            "total_loss": total,
            "loss_full": loss_full.detach(),
            "loss_quarter": loss_q.detach(),
            "loss_bg": loss_bg.detach(),
            "loss_order": loss_order.detach(),
            "loss_cvc": loss_cvc.detach(),
            "loss_spec": loss_spec.detach(),
        }
