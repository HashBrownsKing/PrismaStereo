"""Loss functions for PrismaStereo-V1 (Multi-Scale Smooth-L1 + Cost Volume Consistency + Edge Smoothness)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrismaStereoLossV1(nn.Module):
    """Training loss suite for PrismaStereo-V1."""

    def __init__(
        self,
        max_disp: int = 192,
        w_full: float = 1.0,
        w_quarter: float = 0.5,
        w_cvc: float = 0.4,
        w_smooth: float = 0.05,
        cvc_sigma: float = 1.2,
    ) -> None:
        super().__init__()
        self.max_disp = float(max_disp)
        self.max_disp_quarter = max_disp // 4
        self.w_full = w_full
        self.w_quarter = w_quarter
        self.w_cvc = w_cvc
        self.w_smooth = w_smooth
        self.cvc_sigma = cvc_sigma

    def _cost_volume_consistency_loss(
        self, cost_logits: torch.Tensor, disp_gt_quarter: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        d_bins = torch.arange(self.max_disp_quarter, device=cost_logits.device, dtype=cost_logits.dtype).view(
            1, -1, 1, 1
        )
        target_dist = torch.exp(-torch.abs(d_bins - disp_gt_quarter) / self.cvc_sigma)
        target_prob = target_dist / (target_dist.sum(dim=1, keepdim=True) + 1e-6)
        log_prob = F.log_softmax(cost_logits, dim=1)
        kl = -(target_prob * log_prob).sum(dim=1, keepdim=True)
        return (kl * valid_mask).sum() / (valid_mask.sum() + 1e-6)

    @staticmethod
    def _edge_aware_smoothness(disp: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        dx_d = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
        dy_d = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])
        dx_i = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), dim=1, keepdim=True)
        dy_i = torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), dim=1, keepdim=True)
        return (dx_d * torch.exp(-4.0 * dx_i)).mean() + (dy_d * torch.exp(-4.0 * dy_i)).mean()

    def forward(
        self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        # Compute all reductions in float32 to avoid FP16 sum overflow at normal resolutions
        disp_gt = targets["disp_gt"].float()
        disp_pred = outputs["disp"].float()
        disp_q_pred = outputs["disp_fg_quarter"].float()
        cost_logits = outputs["cost_logits"].float()

        valid = ((disp_gt > 0.0) & (disp_gt < self.max_disp)).float()
        loss_full = F.smooth_l1_loss(disp_pred, disp_gt, reduction="none", beta=1.0)
        loss_full = (loss_full * valid).sum() / (valid.sum() + 1e-6)

        # Align target grid with top-right auto-padded 1/4 predictions when H/W not divisible by 16
        pad_h = disp_q_pred.shape[-2] * 4 - disp_gt.shape[-2]
        pad_w = disp_q_pred.shape[-1] * 4 - disp_gt.shape[-1]
        disp_gt_aligned = F.pad(disp_gt, (0, pad_w, pad_h, 0), mode="constant", value=0.0) if (pad_h > 0 or pad_w > 0) else disp_gt

        disp_gt_q = F.interpolate(disp_gt_aligned, size=disp_q_pred.shape[-2:], mode="nearest")
        valid_q = ((disp_gt_q > 0.0) & (disp_gt_q < self.max_disp)).float()
        loss_q = F.smooth_l1_loss(disp_q_pred, disp_gt_q, reduction="none", beta=1.0)
        loss_q = (loss_q * valid_q).sum() / (valid_q.sum() + 1e-6)

        loss_cvc = self._cost_volume_consistency_loss(cost_logits, disp_gt_q / 4.0, valid_q)

        loss_smooth = torch.tensor(0.0, device=disp_gt.device, dtype=torch.float32)
        if "left" in targets:
            loss_smooth = self._edge_aware_smoothness(disp_pred, targets["left"].float())

        total = (
            self.w_full * loss_full
            + self.w_quarter * loss_q
            + self.w_cvc * loss_cvc
            + self.w_smooth * loss_smooth
        )
        return {
            "total_loss": total,
            "loss_full": loss_full.detach(),
            "loss_quarter": loss_q.detach(),
            "loss_cvc": loss_cvc.detach(),
            "loss_smooth": loss_smooth.detach(),
        }
