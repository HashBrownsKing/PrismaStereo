"""Self-contained core modules for PrismaStereo-V1 (RepMobile + Channel-Boosted 2D Cost Aggregation)."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv2d(nn.Module):
    """MobileOne / RepVGG-style 3x3 + 1x1 + Identity multi-branch conv with lossless deploy fusion."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.groups = groups
        self.deploy = deploy
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

        if deploy:
            self.reparam_conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1, groups=groups, bias=True
            )
        else:
            self.branch_3x3 = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=3, stride=stride, padding=1, groups=groups, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
            self.branch_1x1 = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, padding=0, groups=groups, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
            self.branch_id = (
                nn.BatchNorm2d(in_channels) if (out_channels == in_channels and stride == 1) else None
            )

    @staticmethod
    def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
        kernel = conv.weight.double()
        running_mean = bn.running_mean.double()
        running_var = bn.running_var.double()
        gamma = bn.weight.double()
        beta = bn.bias.double()
        std = torch.sqrt(running_var + bn.eps)
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * scale, beta - running_mean * gamma / std

    def _fuse_identity_bn(self, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
        input_dim = self.in_channels // self.groups
        kernel = torch.zeros(
            (self.in_channels, input_dim, 3, 3), dtype=torch.float64, device=bn.weight.device
        )
        for i in range(self.in_channels):
            kernel[i, i % input_dim, 1, 1] = 1.0
        std = torch.sqrt(bn.running_var.double() + bn.eps)
        gamma = bn.weight.double()
        scale = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * scale, bn.bias.double() - bn.running_mean.double() * gamma / std

    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = self.branch_3x3[0].weight.dtype
        k3, b3 = self._fuse_conv_bn(self.branch_3x3[0], self.branch_3x3[1])
        k1, b1 = self._fuse_conv_bn(self.branch_1x1[0], self.branch_1x1[1])
        k1_pad = F.pad(k1, [1, 1, 1, 1])
        kernel = k3 + k1_pad
        bias = b3 + b1
        if self.branch_id is not None:
            kid, bid = self._fuse_identity_bn(self.branch_id)
            kernel = kernel + kid
            bias = bias + bid
        return kernel.to(orig_dtype), bias.to(orig_dtype)

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.reparam_conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.groups,
            bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        self.reparam_conv.weight.data.copy_(kernel)
        self.reparam_conv.bias.data.copy_(bias)
        delattr(self, "branch_3x3")
        delattr(self, "branch_1x1")
        if hasattr(self, "branch_id"):
            delattr(self, "branch_id")
        self.deploy = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam_conv(x))
        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.branch_id is not None:
            out = out + self.branch_id(x)
        return self.act(out)


class RepDSBlock(nn.Module):
    """Depthwise RepConv2d + Pointwise 1x1 mixing block with optional residual connection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, deploy: bool = False) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        self.dw = RepConv2d(in_ch, in_ch, stride=stride, groups=in_ch, act=True, deploy=deploy)
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw(self.dw(x))
        return out + x if self.use_res else out


class FPNFeatureExtractor(nn.Module):
    """Lightweight RepMobile Feature Pyramid outputting 1/4, 1/8, 1/16 stereo features."""

    def __init__(
        self,
        in_channels: int = 3,
        stem_channels: int = 24,
        fpn_channels: Tuple[int, int, int] = (48, 64, 96),
        deploy: bool = False,
    ) -> None:
        super().__init__()
        c4, c8, c16 = fpn_channels
        self.stem = nn.Sequential(
            RepConv2d(in_channels, stem_channels, stride=2, deploy=deploy),
            RepConv2d(stem_channels, c4, stride=2, deploy=deploy),
        )
        self.stage4 = nn.Sequential(
            RepDSBlock(c4, c4, stride=1, deploy=deploy),
            RepDSBlock(c4, c4, stride=1, deploy=deploy),
        )
        self.stage8 = nn.Sequential(
            RepConv2d(c4, c8, stride=2, deploy=deploy),
            RepDSBlock(c8, c8, stride=1, deploy=deploy),
            RepDSBlock(c8, c8, stride=1, deploy=deploy),
        )
        self.stage16 = nn.Sequential(
            RepConv2d(c8, c16, stride=2, deploy=deploy),
            RepDSBlock(c16, c16, stride=1, deploy=deploy),
            RepDSBlock(c16, c16, stride=1, deploy=deploy),
        )
        self.lat16_to_8 = nn.Conv2d(c16, c8, kernel_size=1)
        self.fuse8 = RepDSBlock(c8, c8, stride=1, deploy=deploy)
        self.lat8_to_4 = nn.Conv2d(c8, c4, kernel_size=1)
        self.fuse4 = RepDSBlock(c4, c4, stride=1, deploy=deploy)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s4 = self.stage4(self.stem(x))
        s8 = self.stage8(s4)
        s16 = self.stage16(s8)
        f8 = self.fuse8(s8 + F.interpolate(self.lat16_to_8(s16), size=s8.shape[-2:], mode="bilinear", align_corners=False))
        f4 = self.fuse4(s4 + F.interpolate(self.lat8_to_4(f8), size=s4.shape[-2:], mode="bilinear", align_corners=False))
        return f4, f8, s16


class GroupNormCorrelationVolume(nn.Module):
    """Builds 3D correlation cost volume (B, D_4, H/4, W/4) via L2-normalized group correlation."""

    def __init__(self, feat_channels: int, max_disp_quarter: int, groups: int = 8) -> None:
        super().__init__()
        self.max_disp_quarter = max_disp_quarter
        self.groups = groups
        self.group_weights = nn.Parameter(torch.ones(1, groups, 1, 1, 1) / float(groups))
        self.proj = nn.Conv2d(feat_channels, feat_channels, kernel_size=1, bias=False)

    def forward(self, feat_l: torch.Tensor, feat_r: torch.Tensor) -> torch.Tensor:
        fl = self.proj(feat_l)
        fr = self.proj(feat_r)
        b, c, h, w = fl.shape
        g = self.groups
        cg = c // g
        fl_g = F.normalize(fl.view(b, g, cg, h, w), p=2, dim=2, eps=1e-6)
        fr_g = F.normalize(fr.view(b, g, cg, h, w), p=2, dim=2, eps=1e-6)
        gw = F.softmax(self.group_weights, dim=1)  # (1, G, 1, 1, 1)

        cost_slices: List[torch.Tensor] = []
        for d in range(self.max_disp_quarter):
            if d == 0:
                sim = (fl_g * fr_g).sum(dim=2)  # (B, G, H, W)
                weighted = (sim * gw.squeeze(-1)).sum(dim=1, keepdim=True)
            elif d >= w:
                weighted = torch.zeros((b, 1, h, w), dtype=fl.dtype, device=fl.device)
            else:
                sim_valid = (fl_g[:, :, :, :, d:] * fr_g[:, :, :, :, :-d]).sum(dim=2)
                sim = F.pad(sim_valid, (d, 0, 0, 0), mode="constant", value=0.0)
                weighted = (sim * gw.squeeze(-1)).sum(dim=1, keepdim=True)  # (B, 1, H, W)
            cost_slices.append(weighted)
        return torch.cat(cost_slices, dim=1)


class LeftContextExcitation(nn.Module):
    """CoEx / CGI-Stereo style lightweight left-feature channel excitation over disparity channels."""

    def __init__(self, feat_ch: int, cost_ch: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(feat_ch, cost_ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, cost: torch.Tensor, feat_l: torch.Tensor) -> torch.Tensor:
        return cost * (0.5 + self.gate(feat_l))


class ChannelBoosted2DAggregator(nn.Module):
    """Pure-2D multi-scale channel-boosted hourglass aggregator (Zero Conv3d)."""

    def __init__(
        self,
        max_disp_quarter: int,
        fpn_channels: Tuple[int, int, int],
        agg_channels: Tuple[int, int, int],
        deploy: bool = False,
    ) -> None:
        super().__init__()
        c4, c8, c16 = fpn_channels
        a4, a8, a16 = agg_channels

        self.in_proj = RepConv2d(max_disp_quarter, a4, stride=1, deploy=deploy)
        self.excite4 = LeftContextExcitation(c4, a4)
        self.enc4 = nn.Sequential(
            RepDSBlock(a4, a4, deploy=deploy),
            RepDSBlock(a4, a4, deploy=deploy),
        )

        self.down8 = RepConv2d(a4, a8, stride=2, deploy=deploy)
        self.excite8 = LeftContextExcitation(c8, a8)
        self.enc8 = nn.Sequential(
            RepDSBlock(a8, a8, deploy=deploy),
            RepDSBlock(a8, a8, deploy=deploy),
        )

        self.down16 = RepConv2d(a8, a16, stride=2, deploy=deploy)
        self.excite16 = LeftContextExcitation(c16, a16)
        self.bottleneck = nn.Sequential(
            RepDSBlock(a16, a16, deploy=deploy),
            RepDSBlock(a16, a16, deploy=deploy),
        )

        self.up8 = nn.Sequential(
            nn.Conv2d(a16 + a8, a8, kernel_size=1, bias=False),
            nn.BatchNorm2d(a8),
            nn.SiLU(inplace=True),
            RepDSBlock(a8, a8, deploy=deploy),
        )
        self.up4 = nn.Sequential(
            nn.Conv2d(a8 + a4, a4, kernel_size=1, bias=False),
            nn.BatchNorm2d(a4),
            nn.SiLU(inplace=True),
            RepDSBlock(a4, a4, deploy=deploy),
        )
        self.out_head = nn.Conv2d(a4, max_disp_quarter, kernel_size=3, padding=1)

    def forward(
        self, cost: torch.Tensor, f4: torch.Tensor, f8: torch.Tensor, f16: torch.Tensor
    ) -> torch.Tensor:
        x4 = self.enc4(self.excite4(self.in_proj(cost), f4))
        x8 = self.enc8(self.excite8(self.down8(x4), f8))
        x16 = self.bottleneck(self.excite16(self.down16(x8), f16))

        u8 = F.interpolate(x16, size=x8.shape[-2:], mode="bilinear", align_corners=False)
        u8 = self.up8(torch.cat([u8, x8], dim=1))
        u4 = F.interpolate(u8, size=x4.shape[-2:], mode="bilinear", align_corners=False)
        u4 = self.up4(torch.cat([u4, x4], dim=1))
        return self.out_head(u4)


class ConvexMaskUpsampler(nn.Module):
    """RAFT-style 4x learned 3x3 convex mask upsampler for crisp occlusion boundaries."""

    def __init__(self, feat_ch: int, hidden_ch: int = 48, scale: int = 4) -> None:
        super().__init__()
        self.scale = scale
        self.mask_net = nn.Sequential(
            nn.Conv2d(feat_ch + 1, hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, 9 * scale * scale, kernel_size=1),
        )

    def forward(self, disp_quarter: torch.Tensor, feat_l4: torch.Tensor) -> torch.Tensor:
        b, _, h, w = disp_quarter.shape
        s = self.scale
        mask = self.mask_net(torch.cat([feat_l4, disp_quarter], dim=1))
        mask = mask.view(b, 1, 9, s, s, h, w)
        mask = F.softmax(mask, dim=2)

        unfolded = F.unfold(disp_quarter * float(s), kernel_size=3, padding=1)
        unfolded = unfolded.view(b, 1, 9, 1, 1, h, w)
        up = (mask * unfolded).sum(dim=2)  # (B, 1, s, s, h, w)
        up = up.permute(0, 1, 4, 2, 5, 3).contiguous().view(b, 1, h * s, w * s)
        return up
