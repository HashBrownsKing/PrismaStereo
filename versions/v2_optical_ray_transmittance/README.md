# PrismaStereo-V2 (`v2_optical_ray_transmittance`)

## 版本定位
**光学双色相位不变 + 射线透射率双层视差版（Optical Invariance & Ray-Transmittance Stereo）**：在 V1 纯 2D 重参数化高速骨架上，以极低算力代价解决**强反光高光错位**与**透明玻璃双层混叠**两大光学物理难题。

## 相对 V1 的核心新增创新
1. **`DMP-Stem`（可微双色反射正交分解 + 2D 单演 Riesz 局部相位前端）**：
   - 预测每图主光源色度单位向量 $\hat{\mathbf{e}}_s$，解析计算正交漫反射分量 $I_\perp = I - \langle I, \hat{\mathbf{e}}_s \rangle \hat{\mathbf{e}}_s$（精确消去视角相关高光）与高光置信度图 $S_{\text{spec}}$；
   - 纯 2D 多尺度 Riesz-Scharr 正交核提取透射衰减/眩光不变的局部相位单位向量 $(\cos\phi, \sin\phi_x, \sin\phi_y)$ 与局部能量 $E$（零 FFT）。
2. **`SpecularGatedCostVolume`（高光门控双流代价体）**：利用单侧高光掩码差异动态压制外观通道中的高光干扰，同时强化局部相位结构相关性。
3. **`RTD-Head`（Beer-Lambert 前向-后向累积透射率双层读出头）**：用单次 `torch.cumsum` 替代 `Softmax`，配合高消光首击探针 $T_j^{(\gamma)}$ 同步输出前景物理表面视差 `disp`、透射背景视差 `disp_bg`、透明混叠度 `transparency` 与归一化射线熵 `stereo_uncertainty`。

## 快速调用示例
```python
import torch
from versions.v2_optical_ray_transmittance import PrismaStereoV2, PrismaV2Config

model = PrismaStereoV2(PrismaV2Config(max_disp=192)).eval()
left = torch.rand(1, 3, 384, 640)
right = torch.rand(1, 3, 384, 640)
out = model(left, right)
print(out["disp"].shape, out["disp_bg"].shape, out["transparency"].shape)
model.switch_to_deploy()
```
