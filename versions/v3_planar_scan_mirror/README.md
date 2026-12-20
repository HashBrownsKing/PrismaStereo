# PrismaStereo-V3 (`v3_planar_scan_mirror`) — 主推旗舰均衡版

## 版本定位
**全场景非朗伯端侧旗舰版（Flagship Mirror, Transparent & Specular Stereo）**：在 V2 攻克高光与透明双层混叠的基础上，系统性破解**平面/曲面镜虚像深坑**与**大面积玻璃幕墙**难题，同时保持 ~2.3M 超轻参数量与全纯 2D + 向量化前缀扫描算子（端侧部署 $\ge 30\text{ FPS}$）。

## 相对 V2 的核心新增创新
1. **`AsymmetricMonocularNormalHead`（非对称轻量左目单目-法向-材质头）**：仅处理左目 $1/8$ 与 $1/16$ 特征，同步输出单位表面法向 `surface_normal`、相对单目视差先验、4 类材质 logits（`Lambertian / Specular / Transparent / Mirror`）与镜框/遮挡边界概率 `edge_prob`；训练期可零推理开销吸收冻结 `Depth Anything V2` 教师的特权蒸馏。
2. **`ClosedFormWLSAlign`（闭式岭回归 $2\times 2$ 加权最小二乘对齐）**：在前向传播内解析地用高置信度朗伯锚点权重将单目先验对齐至双目度量视差空间（零参数、抗奇异值不发散）。
3. **`BoundaryAnchoredPlanarScan` (`BGPS` 四向并行前缀平面扫描)**：以 $\lceil \log_2 L \rceil$ 步纯向量化 Hillis-Steele 并行结合前缀扫描（零 Python 串行循环、零自定义 CUDA 核），在仿射切平面空间 $(d, \partial_x d, \partial_y d)$ 沿四方向传播镜框锚点深度与方向可达置信度，一键填平平面镜虚像。
4. **`NormalGuidedResidualRefiner`**：$1/4$ 尺度法向引导轻量残差细化 + 凸组合 $4\times$ 上采样。

## 快速调用示例
```python
import torch
from versions.v3_planar_scan_mirror import PrismaStereoV3, PrismaV3Config

model = PrismaStereoV3(PrismaV3Config(max_disp=192)).eval()
left = torch.rand(1, 3, 384, 640)
right = torch.rand(1, 3, 384, 640)
out = model(left, right)
print(out["disp"].shape, out["surface_normal"].shape, out["tom_logits"].shape)
model.switch_to_deploy()
```
