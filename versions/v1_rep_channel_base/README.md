# PrismaStereo-V1 (`v1_rep_channel_base`)

## 版本定位
**极速端侧重参数化基线版（Ultra-Light Edge Baseline）**：确立零 `Conv3d`、零串行 `ConvGRU`、部署期可无损结构重参数化（`switch_to_deploy()`）的高速端侧双目架构基础，同时作为后续 V2/V3/V4 非朗伯创新模块的消融基准对照组。

## 核心组件
1. **`RepConv2d` & `FPNFeatureExtractor`**：训练期 $3\times 3 + 1\times 1 + \text{Identity}$ 三分支 + 部署期无损合并为单路 $3\times 3$ 卷积，输出 $1/4, 1/8, 1/16$ 多尺度立体特征。
2. **`GroupNormCorrelationVolume`**：$L_2$ 归一化分组相关性构造 3D 代价体 $(B, D/4, H/4, W/4)$。
3. **`ChannelBoosted2DAggregator`**：纯 2D 多尺度通道增强沙漏聚合网络 + 左图上下文门控通道激发（Left Context Excitation）。
4. **`ConvexMaskUpsampler`**：$4\times$ 学习型 $3\times 3$ 凸组合掩码上采样，保持锐利遮挡边缘。

## 快速调用示例
```python
import torch
from versions.v1_rep_channel_base import PrismaStereoV1, PrismaV1Config

model = PrismaStereoV1(PrismaV1Config(max_disp=192)).eval()
left = torch.rand(1, 3, 384, 640)
right = torch.rand(1, 3, 384, 640)
out = model(left, right)
print(out["disp"].shape)  # [1, 1, 384, 640]

# 部署前无损重参数化融合
model.switch_to_deploy()
```
