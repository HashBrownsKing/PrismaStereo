# PrismaStereo-V4-Pro (`v4_pro_evidential_refiner`) — 高精度端侧专业版

## 版本定位
**高精度端侧专业版（High-Precision Edge-Pro Stereo with Calibrated Evidential Uncertainty）**：面向较高端侧算力平台（Jetson Orin NX / AGX、Apple M 系列等），在 V3 全套镜面/透明/反光物理模块之上进一步强化精细弯曲反光边缘的亚像素精度，并输出严格校准的**偶然不确定性（Aleatoric）**与**认知不确定性（Epistemic）**。

## 相对 V3 的核心新增创新
1. **`CrossViewEpipolarPhaseAttention` (`CEPA` 跨视图极线相位注意力)**：在 $1/8$ 尺度仅沿同一水平极线行执行带物理视差范围约束（$-1 \le x_L - x_R \le D/8$）的多头跨视图注意力，并融合局部相位相似度偏置与右目高光令牌抑制，显著增强弱纹理弯曲金属与玻璃边缘对应能力。
2. **`EvidentialNormalLookupRefiner`（1 步静态局部查表 + 证据 NIG 亚像素细化器）**：围绕 V3 平面校正视差在固定半径 $r=4$（共 $9$ 偏移）进行单步相关查表，融合表面法向与上下文输出 Normal-Inverse-Gamma 参数 $(\gamma, \nu, \alpha, \beta)$，单次前向同步得到亚像素精细视差、`uncertainty_aleatoric` 与 `uncertainty_epistemic`。

## 快速调用示例
```python
import torch
from versions.v4_pro_evidential_refiner import PrismaStereoV4Pro, PrismaV4Config

model = PrismaStereoV4Pro(PrismaV4Config(max_disp=192)).eval()
left = torch.rand(1, 3, 384, 640)
right = torch.rand(1, 3, 384, 640)
out = model(left, right)
print(out["disp"].shape, out["uncertainty_aleatoric"].shape, out["uncertainty_epistemic"].shape)
model.switch_to_deploy()
```
