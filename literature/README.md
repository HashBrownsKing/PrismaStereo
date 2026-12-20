# PrismaStereo 文献管理库（Literature Repository）

本目录集中管理用于设计**轻量化端侧实时（$\ge 30\text{ FPS}$）且面向镜面、透明、反光等高难非朗伯场景**双目深度估计模型（**PrismaStereo**）的全部核心文献、本地 PDF 原文、元数据清单、BibTeX 引用库与专题精读笔记。

## 目录结构

- [download_papers.py](file:///d:/StereoMatching/literature/download_papers.py)：可复现的 arXiv 元数据抓取与开放获取 PDF 下载脚本（支持断线重试与 `%PDF` 头校验）。
- [manifest.json](file:///d:/StereoMatching/literature/manifest.json)：全部 20 篇 arXiv 论文的结构化元数据、摘要与本地下载状态清单（20/20 全部下载完成）。
- [references.bib](file:///d:/StereoMatching/literature/references.bib)：涵盖 20 篇 arXiv 论文 + 4 篇经典光学物理/信号处理/体渲染奠基论文的完整 BibTeX 文献库。
- `papers/`：已本地归档的 20 篇开放获取论文 PDF 原文。
- `notes/`：按主题提炼的 4 篇核心技术精读笔记：
  1. [01_lightweight_realtime_edge_stereo.md](file:///d:/StereoMatching/literature/notes/01_lightweight_realtime_edge_stereo.md) — 轻量化与端侧实时双目硬件瓶颈与核心加速机制
  2. [02_non_lambertian_mirror_transparent_stereo.md](file:///d:/StereoMatching/literature/notes/02_non_lambertian_mirror_transparent_stereo.md) — 镜面、透明、反光三大物理失效机制与前沿对策
  3. [03_foundation_priors_and_distillation.md](file:///d:/StereoMatching/literature/notes/03_foundation_priors_and_distillation.md) — 基础模型单目先验、单双目互促与零推理开销特权蒸馏
  4. [04_cross_domain_underexplored_methods.md](file:///d:/StereoMatching/literature/notes/04_cross_domain_underexplored_methods.md) — 跨领域尚未充分运用于轻量化双目的四大物理/数学方法

---

## 核心文献总表（20 篇已归档 PDF）

### A 组：轻量化与端侧实时双目深度估计（8 篇）

| 编号 | 论文简称 | arXiv ID | 发表/日期 | 本地 PDF | 核心机制提取与对 PrismaStereo 的贡献 |
|---|---|---|---|---|---|
| A01 | **LightStereo** | `2406.19833` | ICRA 2025 | [A01_LightStereo_2406.19833.pdf](file:///d:/StereoMatching/literature/papers/A01_LightStereo_2406.19833.pdf) | 3D 代价体 + 通道增强纯 2D 聚合，彻底消除 `Conv3d` -> V1–V4 聚合骨架基础 |
| A02 | **Fast-FoundationStereo** | `2512.11130` | arXiv Dec 2025 | [A02_FastFoundationStereo_2512.11130.pdf](file:///d:/StereoMatching/literature/papers/A02_FastFoundationStereo_2512.11130.pdf) | 骨干蒸馏 + 分块 NAS + 1.4M 真实伪标签 -> Stage 3 特权蒸馏与伪标注范式 |
| A03 | **Lite Any Stereo** | `2511.16555` | CVPR 2026 | [A03_LiteAnyStereo_2511.16555.pdf](file:///d:/StereoMatching/literature/papers/A03_LiteAnyStereo_2511.16555.pdf) | 轻量零样本泛化 + 三阶段 Sim-to-Real 课程学习 -> 训练课程设计参考 |
| A04 | **LiteMatch** | `2606.31636` | arXiv Jun 2026 | [A04_LiteMatch_2606.31636.pdf](file:///d:/StereoMatching/literature/papers/A04_LiteMatch_2606.31636.pdf) | 无 3D 卷积 + CVC-Loss 代价体稳定监督 -> 指导免迭代单次收敛损失函数 |
| A05 | **CGI-Stereo** | `2301.02789` | BMVC 2023 | [A05_CGIStereo_2301.02789.pdf](file:///d:/StereoMatching/literature/papers/A05_CGIStereo_2301.02789.pdf) | 上下文与几何交互引导代价体激发 -> V1–V4 左图上下文通道门控激发 |
| A06 | **MobileStereoNet** | `2108.09770` | WACV 2022 | [A06_MobileStereoNet_2108.09770.pdf](file:///d:/StereoMatching/literature/papers/A06_MobileStereoNet_2108.09770.pdf) | MobileNet 风格深度可分离双目网络 -> 端侧轻量化算子预算基线参考 |
| A07 | **HITNet** | `2007.12140` | CVPR 2021 | [A07_HITNet_2007.12140.pdf](file:///d:/StereoMatching/literature/papers/A07_HITNet_2007.12140.pdf) | 倾斜平面假设 $(d, d_x, d_y)$ 层次传播 -> 启发 V3/V4 斜率平面扫描状态设计 |
| A08 | **LightEndoStereo** | `2503.00731` | arXiv Mar 2025 | [A08_LightEndoStereo_2503.00731.pdf](file:///d:/StereoMatching/literature/papers/A08_LightEndoStereo_2503.00731.pdf) | 状态空间注意力 + 高频边界优化 -> 启发线性复杂度长程上下文传播 |

### B 组：非朗伯（镜面、透明、反光 / ToM）双目深度估计（5 篇）

| 编号 | 论文简称 | arXiv ID | 发表/日期 | 本地 PDF | 核心机制提取与对 PrismaStereo 的贡献 |
|---|---|---|---|---|---|
| B01 | **Booster** | `2301.08245` | TPAMI 2024 | [B01_Booster_2301.08245.pdf](file:///d:/StereoMatching/literature/papers/B01_Booster_2301.08245.pdf) | 镜面/透明/反光真实评测基准与三大失效机理剖析 -> 核心问题定义与评测基准 |
| B02 | **SMD-Nets** | `2104.03866` | CVPR 2021 | [B02_SMDNets_2104.03866.pdf](file:///d:/StereoMatching/literature/papers/B02_SMDNets_2104.03866.pdf) | 双峰混合密度表示消除边界飞点与透明混淆 -> 启发无参双层读出设计 |
| B03 | **TranScene** | `2505.14008` | arXiv May 2025 | [B03_TranScene_2505.14008.pdf](file:///d:/StereoMatching/literature/papers/B03_TranScene_2505.14008.pdf) | 透明场景多标签深度估计（前景玻璃+背景） -> 启发 V2–V4 双层联合监督 |
| B04 | **ARStereo** | `2612.21621` | arXiv Dec 2026 | [B04_ARStereo_2612.21621.pdf](file:///d:/StereoMatching/literature/papers/B04_ARStereo_2612.21621.pdf) | 非朗伯单目几何先验适配（M2SA）+ ARS-25K 数据集 -> 指导单目结构支路与 Stage 2 数据 |
| B05 | **GREATEN** | `2604.09142` | arXiv Apr 2026 | [B05_GREATEN_2604.09142.pdf](file:///d:/StereoMatching/literature/papers/B05_GREATEN_2604.09142.pdf) | 域不变表面法向引导注意力抑制不可靠纹理 -> 启发 V3/V4 法向分支与斜率一致性损失 |

### C 组：双目基础模型与单目深度先验（4 篇）

| 编号 | 论文简称 | arXiv ID | 发表/日期 | 本地 PDF | 核心机制提取与对 PrismaStereo 的贡献 |
|---|---|---|---|---|---|
| C01 | **FoundationStereo** | `2501.09898` | CVPR 2025 | [C01_FoundationStereo_2501.09898.pdf](file:///d:/StereoMatching/literature/papers/C01_FoundationStereo_2501.09898.pdf) | 零样本双目基础模型 -> Stage 3 离线双目特权教师模型 |
| C02 | **MonSter++** | `2501.08643` | CVPR 2025 | [C02_MonSterPP_2501.08643.pdf](file:///d:/StereoMatching/literature/papers/C02_MonSterPP_2501.08643.pdf) | 单双目互促与尺度-平移对齐 -> 启发 V3 闭式岭回归 `WLS-Align` |
| C03 | **DEFOM-Stereo** | `2501.09466` | CVPR 2025 | [C03_DEFOMStereo_2501.09466.pdf](file:///d:/StereoMatching/literature/papers/C03_DEFOMStereo_2501.09466.pdf) | 深度基础模型驱动的鲁棒立体匹配 -> 单目语义先验在反光区价值验证 |
| C04 | **Depth Anything V2** | `2406.09414` | NeurIPS 2024 | [C04_DepthAnythingV2_2406.09414.pdf](file:///d:/StereoMatching/literature/papers/C04_DepthAnythingV2_2406.09414.pdf) | 高锐度单目深度基础模型 -> Stage 3 离线单目亲和力与 ToM 不一致挖掘教师 |

### D 组：跨领域核心使能方法（3 篇 arXiv + 4 篇经典奠基文献）

| 编号 | 论文简称 | arXiv ID / 出处 | 发表/日期 | 本地 PDF | 对 PrismaStereo 的跨领域迁移创新 |
|---|---|---|---|---|---|
| D01 | **MobileOne** | `2206.04040` | CVPR 2023 | [D01_MobileOne_2206.04040.pdf](file:///d:/StereoMatching/literature/papers/D01_MobileOne_2206.04040.pdf) | 训练多分支 + 推理单路重参数化 -> `RepConv2d.switch_to_deploy()` |
| D02 | **Mamba (SSM)** | `2312.00752` | arXiv 2023 | [D02_Mamba_2312.00752.pdf](file:///d:/StereoMatching/literature/papers/D02_Mamba_2312.00752.pdf) | 输入门控选择性状态递推 -> V3/V4 无自定义核的 $\log_2 L$ 并行前缀平面扫描 `BGPS` |
| D03 | **Deep Evidential Regression** | `1910.02600` | NeurIPS 2020 | [D03_DeepEvidentialRegression_1910.02600.pdf](file:///d:/StereoMatching/literature/papers/D03_DeepEvidentialRegression_1910.02600.pdf) | 单次前向 NIG 偶然/认知不确定性解耦 -> V4-Pro 证据亚像素细化器 |
| *Ref 1* | **Dichromatic Reflection & SUV** | Shafer 1985; Mallick CVPR 2005 | 光学物理 | 见 `references.bib` | `DMP-Stem` $O(1)$ 正交无高光色彩分解 |
| *Ref 2* | **The Monogenic Signal** | Felsberg & Sommer, IEEE TSP 2001 | 信号处理 | 见 `references.bib` | `DMP-Stem` 纯 2D Riesz 局部相位（免疫衰减/眩光） |
| *Ref 3* | **NeRF Volume Transmittance** | Mildenhall et al., ECCV 2020 | 神经渲染 | 见 `references.bib` | `RTD-Head` 前向-后向 Beer-Lambert 累积透射率双层视差头 |
