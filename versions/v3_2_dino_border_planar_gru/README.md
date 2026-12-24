# PrismaStereo-V3.2 (`v3_2_dino_border_planar_gru`)

`PrismaStereo-V3.2` 是面向**全面冲刺反超 `FoundationStereo (CVPR 2025, 374.5M)` 与 `Fast-FoundationStereo (17.66M)`** 打造的纯 2D 轻量化迭代版本，直击 `V3.1` 遗留的四大精准短板，同时保持与 `V3.1 best_tom.pth` 超过 90% 的张量形状兼容以实现无损热启动。

## 四大核心架构与训练升级（相对 V3.1）
1. **零推理成本多尺度 DINOv2 + DPT 特征与空间亲和度蒸馏 (`MultiScaleDistillAdapters`)**：
   - 在训练期单次前向中从已冻结的 `Depth Anything V2 (DINOv2 ViT-S)` 提取 `1/8`、`1/16` DPT 深度感知特征及 `1/32` DINOv2 语义 Token，通过余弦对齐 + 空间自亲和度（Gram）矩阵蒸馏注入纯 2D `OpticalFPNExtractorV32`。
   - `switch_to_deploy()` 自动剥离所有蒸馏适配器，**推理期零增量参数、零增量 FLOPs**，直击 `Booster Cat 0`、`ETH3D` 弱纹理墙面与 `Oven2` 暗玻璃语义缺失短板。
2. **画幅边界锚点屏蔽的齐次仿射平面扫描 (`BoundaryAnchoredPlanarScanV3 / BGPS-v3`)**：
   - 彻底修复 `V3.1` 首像素 `t=0` 令 `a_0=0` 把图像边缘镜面误当锚点的缺陷：边界像素注入权重受 `(1 - sharp_tom)^2 * 0.25` 严格门控，触边大镜面注入权重归零。
   - 采用归一化坐标下的三路齐次仿射截距并行前缀扫描 `(W, B, M)` 与对数可达度 4 向融合，自动将失效的触边扫描方向权重压至 `0.000%`，专攻 `Bedroom` 全高穿衣镜等 `Cat 3` 强镜面。
3. **单次张量化批量偏移 `MP-GRU-v2` + 分块向量化代价体**：
   - 彻底消除 `MP-GRU` 内 `108` 次 Python `for dz` 偏移循环，改写为单次广播 `torch.gather`，大幅降低 PyTorch Eager 调度开销与训练耗时，同时 100% 兼容 `V3.1` 权重热启动。
4. **`1/2` 尺度光学边缘引导双阶段上采样 (`HalfScaleEdgeUpsampler`) + 暗玻璃/触边镜物理合成 + 零泄漏 Middlebury-2014 室内扩增**：
   - 零成本复用 `stem[0]` 的 `1/2` 分辨率光学特征（含高分辨率 Riesz 相位与无高光色度）执行镜面保护残差精修；
   - 在线新增 `Oven2` 风格暗色半反半透玻璃合成与 `Bedroom` 风格触边全高穿衣镜合成，并引入严格排除 `Teddy / Vintage` 验证集的 18 场景 Middlebury-2014 室内多光照实拍数据。
