# PrismaStereo 跨版本实验结果持续分析台账（Results Analysis Ledger）

> **维护规范**：本文件为 `PrismaStereo` 全系列模型版本迭代的**唯一持续分析记录文件**。此后每一次模型架构修改、超参/损失调整或训练阶段更新，均在本文件中追加对应版本的定量指标对比、非朗伯（镜面/透明/反光）分项误差剖析、收敛曲线诊断与下一轮优化结论，便于纵向追踪性能演进。

---

## 一、统一评测基准与核心指标规范

为确保不同版本间的对比严格公平、无数据泄漏，所有实验统一采用以下固定划分与指标体系（`max_disp = 192`）：

| 评测基准 | 划分与样本数 | 分辨率 | 核心指标 | 考察能力重点 |
|---|---|---|---|---|
| **Booster-Val (Held-out 8 Scenes)** | 8 个独立场景（`Bedroom, Bottles1, CoffeeMaker, Fridge, Moka, Oven2, TV, Vodka`），与 30 个训练场景零重叠 | Quarter (`752×1028`) | `All-EPE`、`All-Bad2 (%)`、`All-Bad3 (%)`、**`ToM-EPE`**、**`ToM-Bad3 (%)`**（`mask_cat > 0` 镜面/透明/反光区） | **核心指标**：衡量镜面虚像抑制、透明玻璃前景锁定与强高光鲁棒性 |
| **KITTI 2015-Val (Held-out 15%)** | 30 对独立真实道路场景（`data_public_lite/kitti15` 后 15%） | 原始 `375×1242`（自动顶部-右侧填充裁剪） | `EPE`、`Bad3 / D1-all (%)` | 衡量通用户外刚体与长距离亚像素精度，防止过拟合非朗伯区 |
| **端侧效率指标** | 部署融合态 `model.eval().switch_to_deploy()` | `256×320` / `384×640` / `320×736` | 部署参数量 (`M`)、GFLOPs、重参数化融合最大误差 | 衡量是否满足端侧 $\ge 30\text{ FPS}$ 实时部署预算 |

---

## 二、各版本架构复杂度基线总表（已实测验证）

| 版本 ID | 目录 | 训练 / 部署参数量 | `256×320` GFLOPs | `384×640` GFLOPs | `320×736` GFLOPs | 核心新增模块 | 最新训练状态 |
|---|---|---:|---:|---:|---:|---|---|
| **V1** | `v1_rep_channel_base` | `0.919M` / `0.855M` | `3.55` | `10.64` | `10.20` | `RepMobile` + 通道增强 2D 聚合 | 待训练（消融基线） |
| **V2** | `v2_optical_ray_transmittance` | `1.365M` / `1.272M` | `5.20` | `15.59` | `14.94` | + `DMP-Stem` + `RTD-Head` | 待训练 |
| **V3 (主推)** | `v3_planar_scan_mirror` | `2.219M` / `2.066M` | `7.93` | `23.78` | `22.79` | + 轻量单目法向/ToM + 中心化 WLS + `BGPS` | **运行中（3090 GPU 0）** |
| **V4-Pro** | `v4_pro_evidential_refiner` | `3.433M` / `3.206M` | `12.07` | `36.21` | `34.71` | + `CEPA` 极线注意力 + 1 步 NIG 细化 | 待训练 |

---

## 三、跨版本性能对比总表（随训练完成持续追加）

| 实验编号 | 版本与变更说明 | 训练数据与阶段 | Booster `All-EPE` | Booster `All-Bad3` | Booster **`ToM-EPE`** | Booster **`ToM-Bad3`** | KITTI15 `EPE` | KITTI15 `Bad3` | 综合得分 (`0.65*ToM + 0.35*KITTI`) | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Exp-00` | `V3` 随机初始化（未训练冒烟基准） | 4 step smoke test | `120.981` | `99.99%` | `117.351` | `100.00%` | `135.460` | `100.00%` | `123.689` | 参考下界 |
| `Exp-01` | **`V3` 初始完整三阶段基线**（`320×736`, BF16, `Depth Anything V2` 离线蒸馏） | Stage 1→2→3 (`VKITTI2 + Driving + Monkaa + Booster + KITTI/MB/ETH3D`) | *待训练完成回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待回填* | *待回填* | **进行中** |

---

## 四、分版本详细实验分析日志

### [Exp-01] `PrismaStereo-V3` 初始三阶段训练（主推旗舰版）
- **记录日期**：`2026-12-21`
- **代码提交**：`b558ad4` $\to$ `frames_finalpass` 兼容修复提交
- **硬件与配置**：3090 GPU 0（`torch 2.8.0+cu128`，BF16 AMP），标准裁剪 `320×736`，`batch_size=8 × grad_accum=2`（等效 BS=16），离线冻结 `Depth Anything V2 ViT-S` 特权教师蒸馏。
- **数据准备与执行追踪**：
  - `2026-12-20 18:35`：完成全部 38 场景 Booster Quarter (`752×1028`) 缓存。
  - `2026-12-20 21:25`：通过 `hf-mirror.com` 16 线程下载完成 `VKITTI 2.0.3`（15 GB，平均 `~10.4 MB/s`）并全部解压。
  - `2026-12-20 22:03`：通过 `hf-mirror.com` 16 线程下载完成 `SceneFlow Driving`（24 GB，平均 `~10.4 MB/s`）并全部解压；因 `aeolusguan/SceneFlow` 归档内 RGB 子目录名为 `frames_finalpass` 而脚本原先仅校验 `frames_cleanpass`，流水线在此中止。
  - `2026-12-21 11:58`：已修复 `SceneFlowDataset` 同时支持 `frames_finalpass` / `frames_cleanpass` 并在解压管道加装 `pipefail` 保护，清理 24.8 GB 已解压分卷后从 `Monkaa`（~50 GB，预计 ~80 分钟）断点续跑并自动衔接 Stage 1 $\to$ Stage 2 $\to$ Stage 3 正式训练。
- **阶段定量指标（待训练完成后自动填入 `metrics_history.json` 并深度剖析）**：
  - **Stage 1（合成预热，16 epochs）**：*待回填*
  - **Stage 2（非朗伯透明合成 + Booster 强化，24 epochs）**：*待回填*
  - **Stage 3（真实域精调 + 蒸馏，30 epochs）**：*待回填*
- **分项误差诊断与下一版本改进方向**：*待 Stage 1–3 完成后结合 Booster-Val 各子场景（镜面/玻璃/高光）与 KITTI-Val 误差分布深入分析。*
