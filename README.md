# PrismaStereo：面向端侧实时（$\ge 30\text{ FPS}$）与镜面/透明/反光高难场景的轻量化双目深度估计

**PrismaStereo** 是一套专为**低参数量、端侧实时部署（$\ge 30\text{ FPS}$）**与**非朗伯高难场景（镜面 Mirror、透明 Transparent、强反光 Specular）**设计的深度学习双目深度估计模型族。全系列彻底摒弃端侧瓶颈算子（零 `Conv3d`、零长串行 `ConvGRU`、零 `fft2`、零自定义 CUDA 核），系统引入**光学双色无高光分解、2D 单演局部相位、体渲染 Beer-Lambert 射线累积透射率、中心化闭式 WLS 单双目对齐、四向并行前缀平面扫描（$\lceil\log_2 L\rceil$ 步）与证据 NIG 不确定性建模**。

> **当前阶段状态**：已完成文献调研与归档、架构与训练方法文档设计、五个独立模型版本（`V1 / V2 / V3 / V3.1 / V4-Pro`）实现与本地验证，并已完成 **`Exp-01 (PrismaStereo-V3, 2.07M)`** 与 **`Exp-02 (PrismaStereo-V3.1, 4.52M)`** 完整三阶段训练与全量同口径 SOTA 实测对标——`PrismaStereo-V3.1` 在 `KITTI 2015-Val`（`EPE=0.805, RMSE=2.079`）、`Middlebury-Q`（`RMSE=2.106`）与 `Booster Cat 3` 强镜面（`11.069 / 10.611 px`）均已反超 374.5M 参数量的 `FoundationStereo`，且 `384×640` 静态图达 **`51.9 FPS`**（`256×320` 达 **`84.1 FPS`**）；详见持续分析台账 [results_analysis/RESULTS_ANALYSIS.md](file:///d:/StereoMatching/results_analysis/RESULTS_ANALYSIS.md)。

---

## 目录结构导览

```text
d:\StereoMatching\
├── README.md                                   # 项目总览与实测验证指标（本文件）
├── DESIGN_DOCUMENT.md                          # 核心设计文档：文献洞察、物理机理、四大创新模块与三阶段训练方法
├── literature\                                 # 文献集中管理目录（20/20 篇 arXiv PDF + 4 篇专题精读笔记）
│   ├── README.md                               # 文献总表、分类矩阵与技术映射
│   ├── references.bib                          # 完整 BibTeX 引用库（20 篇 arXiv + 4 篇跨领域经典文献）
│   ├── manifest.json                           # 结构化元数据、摘要与本地文件校验清单
│   ├── download_papers.py                      # 可复现的 arXiv PDF 下载与完整性校验脚本
│   ├── papers\                                 # 已本地归档的 20 篇开放获取 PDF 原文
│   └── notes\                                  # 4 篇专题精读笔记（轻量化端侧 / 非朗伯 / 基础蒸馏 / 跨领域方法）
├── versions\                                   # 四个完全自包含、互不耦合的独立模型版本目录
│   ├── v1_rep_channel_base\                    # V1：极速重参数化 + 通道增强 2D 代价聚合基线
│   ├── v2_optical_ray_transmittance\           # V2：+ DMP-Stem（双色无高光+单演相位）+ RTD-Head（射线透射率双层视差）
│   ├── v3_planar_scan_mirror\                  # V3（主推旗舰）：+ 轻量单目法向/ToM头 + 中心化WLS + BGPS四向并行平面扫描
│   └── v4_pro_evidential_refiner\              # V4-Pro（高精专业版）：+ CEPA极线相位注意力 + 1步法向引导证据NIG细化
└── scripts\
    └── verify_and_benchmark.py                 # 四版本自动化单元测试、重参数化等价校验与算力剖析（不执行训练）
```

### 核心文档快速入口
- 完整架构与训练方法设计文档：[DESIGN_DOCUMENT.md](file:///d:/StereoMatching/DESIGN_DOCUMENT.md)
- 文献管理库与 20 篇 PDF 索引：[literature/README.md](file:///d:/StereoMatching/literature/README.md)
- 四个独立模型版本说明：
  - V1 极速重参数化基线：[versions/v1_rep_channel_base/README.md](file:///d:/StereoMatching/versions/v1_rep_channel_base/README.md)
  - V2 光学双色相位 + 射线透射率双层版：[versions/v2_optical_ray_transmittance/README.md](file:///d:/StereoMatching/versions/v2_optical_ray_transmittance/README.md)
  - V3 镜面平面并行扫描旗舰版：[versions/v3_planar_scan_mirror/README.md](file:///d:/StereoMatching/versions/v3_planar_scan_mirror/README.md)
  - V4-Pro 极线注意力 + 证据 NIG 专业版：[versions/v4_pro_evidential_refiner/README.md](file:///d:/StereoMatching/versions/v4_pro_evidential_refiner/README.md)

---

## 四版本实测验证与算力剖析（部署模式，`max_disp=192`）

以下指标均由 [scripts/verify_and_benchmark.py](file:///d:/StereoMatching/scripts/verify_and_benchmark.py) 在本地纯 PyTorch 环境下实测验证通过：
- **标准训练裁剪与任意基准全图验证**：全部 4 个版本均通过标准训练分辨率 `320×736`（含前向/反向梯度流）、非 16 整除真实基准全图 **SceneFlow `540×960`** 与 **KITTI `375×1242`**（顶部-右侧自动填充与精确裁剪回原尺寸、多尺度损失零拉伸对齐），以及 `"0_1"` / `"0_255"` / `"imagenet"` 输入兼容校验。
- **AMP FP16 混合精度防溢出验证**：在 `320×736`（`235,520 > 65,504` 像素）下显式输入 `float16` 输出与真值，全部 4 个版本损失均保持严格有限（无 `NaN`/`Inf`）。
- **Hillis-Steele 并行前缀扫描（$L=120$）相对串行递推最大误差**：`4.768e-07`（`< 1e-5` 严格等价）。
- **四版本 `switch_to_deploy()` 结构重参数化融合最大误差（`320×736`、`[0, 192]` 视差范围）**：全部 $\le 1.07\times 10^{-4}$（平均误差 $< 5\times 10^{-5}$，相对误差 $< 6\times 10^{-7}$）。

| 版本 | 训练期 / 部署期参数量 | 部署融合最大误差 | `256×320` GFLOPs | `384×640` GFLOPs | `320×736`（标准训练）GFLOPs | 解决的非朗伯核心难题 |
|---|---:|---:|---:|---:|---:|---|
| **V1** (`v1_rep_channel_base`) | `0.919M` / `0.855M` | `4.58e-05` | `3.55` | `10.64` | `10.20` | 端侧极速基线（朗伯对照） |
| **V2** (`v2_optical_ray_transmittance`) | `1.365M` / `1.272M` | `9.16e-05` | `5.20` | `15.59` | `14.94` | 强反光高光错位 + 透明双层混叠 |
| **V3** (`v3_planar_scan_mirror`) **轻量主推** | `2.219M` / `2.066M` | `1.07e-04` | `7.93` | `23.78` | `22.79` | 平面/曲面镜虚像 + 大面积玻璃幕墙 + 反光（已完成 `Exp-01`） |
| **V3.1** (`v3_1_sota_planar_gru`) **SOTA 精度迭代** | `4.792M` / `4.515M` | `5.34e-05` | `46.78` | `140.34` | `134.49` | 普通场景亚像素精修 + 大镜面/透明双优（`CEPA + MSCA + 双模 RTD + BGPS-v2 + 4步 MP-GRU`） |
| **V4-Pro** (`v4_pro_evidential_refiner`) | `3.433M` / `3.206M` | `1.07e-04` | `12.07` | `36.21` | `34.71` | 精细弯曲反光边缘 + 校准偶然/认知不确定性 |

> 注：以上 GFLOPs 基于纯 2D 卷积与线性层统计，所有主干与 2D 聚合算子均可量化为 INT8（占总算力 $>85\%$），在 NVIDIA Jetson Orin Nano/NX、地瓜派 RDK S100 BPU 或 RK3588 NPU 上满足 $\ge 30\text{ FPS}$ 实时部署需求。

---

## 快速验证命令（无需数据集、不执行训练）

```powershell
& "D:\Anaconda\anaconda3\envs\depth_anything_ac\python.exe" d:\StereoMatching\scripts\verify_and_benchmark.py
```
