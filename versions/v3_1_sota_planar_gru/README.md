# PrismaStereo-V3.1 (`v3_1_sota_planar_gru`)

`PrismaStereo-V3.1` 是面向**普通朗伯场景亚像素高精度（`KITTI-15 / ETH3D / Middlebury / Booster Cat 0`）与高难非朗伯场景（镜面/透明/反光）双优对标 `FoundationStereo` SOTA** 打造的纯 2D 轻量化迭代版本。

## 核心架构升级（相对 V3）
1. **4 尺度光学 FPN (`1/32`) + `CEPA` 1D 极线相位注意力 + `MSCA` 多尺度条带上下文**：扩大全局感受野以看清大面积镜框与弱纹理墙面，强化普通场景长距离与细结构匹配。
2. **双模无偏 `DualModeRayTransmittanceHead`**：在普通不透明场景 (`p_trans ≈ 0`) 走零前景偏置的标准亚像素 `Soft-Argmin`，彻底消除 `V3` Beer-Lambert 对普通朗伯表面的系统性偏置；在透明玻璃区自动融合 Beer-Lambert 双层前景锁定。
3. **`TileGridWLSAlign` (`4×4` 局部分块 + 全局回退 Ridge WLS) + `BGPS-v2` 朗伯旁路保护**：`max_retain = 0.994^scale_exp` 穿透 `480+ px` 大镜面，显式监督 `edge_prob` 视差跳变边界，并通过 `replace_alpha_q` 确保普通朗伯区在原生 `1/4` 尺度无损直通。
4. **4 步 `MirrorProtectedSubpixelGRU` (`MP-GRU`)**：在 `1/4` 分辨率执行可微 1D 水平亚像素特征关联查找（`radius=4`）+ 2 级代价金字塔查找 + `SCG` 表面法向一致性残差；普通场景满血精修，镜面内部受 `(1 - 0.85 * p_mirror)` 虚像屏蔽保护。
5. **离线 `FoundationStereo-374.5M` 稠密补全与难例挖掘 + 干净/非朗伯增强解耦**：补全真实稀疏 LiDAR 缺失像素，同时禁止向真实通用基准（`KITTI / ETH3D / Middlebury`）贴合成玻璃矩形。
