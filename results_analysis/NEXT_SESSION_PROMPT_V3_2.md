# 新对话启动提示词：迭代设计并训练 `PrismaStereo-V3.2`（全面冲刺反超 `FoundationStereo` SOTA）

> 直接复制下方代码块中的全部内容粘贴至新对话即可无缝衔接当前全部上下文、权重基线与 3090 环境。

```text
请继续我们的 PrismaStereo 轻量化双目深度估计项目，本轮任务目标是：**设计、实现、本地验证并拉起 3090 服务器训练 `PrismaStereo-V3.2 (Exp-03)`**，核心诉求是在保持低参数量（纯 2D 算子、端侧可实时部署 ≥30 FPS）的前提下，**优先提升精度，兼顾普通朗伯场景与高难非朗伯场景（镜面/透明/反光），全面冲刺反超 `FoundationStereo (CVPR 2025, 374.5M)` 与 `Fast-FoundationStereo (17.66M)` 的 SOTA**。

### 一、请先读取的关键项目文件（本地工作目录 `d:\StereoMatching`）
1. `d:\StereoMatching\results_analysis\RESULTS_ANALYSIS.md`（唯一持续实验分析台账：**此后每次版本迭代必须在此文件更新，并强制与 `FoundationStereo` 等 SOTA 模型同口径对比**）
2. `d:\StereoMatching\results_analysis\sota_baselines_3090_eval.json` & `exp02_v3_1_diagnostics.json`
3. `d:\StereoMatching\versions\v3_1_sota_planar_gru\`（当前最优版本 `V3.1`，请勿改动 `v1..v4` 与 `v3_1`，将 `V3.2` 放在独立隔离目录 `d:\StereoMatching\versions\v3_2_...\` 下）
4. `d:\StereoMatching\training\train.py`、`datasets.py`、`augmentations.py`、`precache_fs_teacher.py`、`run_v3_1_3090.sh`
5. `d:\StereoMatching\scripts\verify_and_benchmark.py`（本地 Python：`D:\Anaconda\anaconda3\envs\depth_anything_ac\python.exe`）

### 二、当前已完成基线（`Exp-02: PrismaStereo-V3.1`, 部署态 `4.515M / 18.0 MB`, `51.9 FPS` @ `384×640` 静态图）与 `FoundationStereo (374.5M)` 同口径实测对比
- **已反超 `FoundationStereo (374.5M)` 的项目**：
  - `KITTI15-Val`：`V3.1` `EPE=0.805 / RMSE=2.079` 🏆（`FS-374M`: `0.808 / 2.248`；`Fast-FS`: `0.875 / 2.430`），`D1=2.99%`（峰值 `2.91%` 胜 `Fast-FS 3.30%`）
  - `Middlebury-Q-Val`：`V3.1` `EPE=0.955`（`S3E16 BF16: 0.901` 胜 `Fast-FS 0.956`）、`RMSE=2.106` 🏆（远胜 `FS-374M 3.851` 与 `Fast-FS 5.349`）
  - `Booster-Val Cat 3` 强镜面：`V3.1` `EPE=11.069`（峰值 `10.611`）/ `BP-3=43.80%` 🏆（全面胜 `FS-374M 12.223 / 47.88%`）
  - `Booster-Val` 8 个未见场景中，在 `Bottles1 (ToM 0.806 / BP3 1.16%)`、`Moka (1.806)`、`Bedroom (24.57)`、`Vodka (BP3 1.15%~1.48%)` 已超越 `FS-374M`；`Cat 1` 高光反光达 `0.817~0.842 px`
- **仍落后于 `FoundationStereo (374.5M)` 的四大精准短板（`V3.2` 主攻目标）**：
  1. `Booster Cat 0` 普通朗伯室内（`1.240` vs `FS 0.243 px`）与 `ETH3D` 弱纹理墙面（`0.443` vs `FS 0.165 px`）
  2. `Booster Oven2` 暗色半反半透玻璃门（`ToM 6.587` vs `FS 0.676 px`，虽已较 `V3` 降 `-47.7%` 但仍受暗玻璃语义缺失限制）
  3. `Booster Bedroom` 上下直抵画幅边缘的全高穿衣镜（`ToM 24.57 px`，主因 `BGPS` 在首像素 `t=0` 令 `a_0=0`，把画幅边界处的镜面像素当成了虚假锚点）
  4. PyTorch Eager 模式因 `MP-GRU` 内 9 偏移 Python `for dz` 循环导致 `79.5 ms` 调度开销（静态图实际仅 `19.3 ms / 51.9 FPS`）

### 三、`PrismaStereo-V3.2` 期望落地的核心升级方向（可在此基础上进一步深化创新）
1. **零推理成本的多尺度基础模型特征亲和度蒸馏（DINOv2 / `FoundationStereo` Feature + Gram Affinity Distillation）+ `1/2` 尺度高频细化支路**：在训练期将冻结的 `Depth Anything V2` / `DINOv2` 多尺度语义与结构特征蒸馏进轻量化纯 2D 骨干（推理期零增量参数），同时补强 `1/2` 分辨率边缘引导，强力压低 `Booster Cat 0 (<0.45 px)`、`ETH3D (<0.22 px)`、`Middlebury-Q (<0.75 px)` 与 `Oven2 (<2.5 px)`。
2. **画幅边界锚点屏蔽的 `BGPS-v3`（Border-Aware Homogeneous Planar Scan）+ 暗色半反半透玻璃（`Oven2` 类）在线物理合成**：彻底修复 `t=0` 边界伪锚点问题（仅允许非图像边界且 `p_tom < 0.3` 的真实朗伯帧像素注入锚点权重，使用齐次分子/分母并行前缀扫描），力争攻克 `Bedroom` 全高穿衣镜（目标 `Cat 3 < 7.0 px`、`ToM-EPE < 2.6 px`）。
3. **张量化批量偏移 `MP-GRU`**：将 `_lookup_1d_feature_corr` 与 `_lookup_1d_cost` 的 9 步 Python 循环改写为单次广播张量 `gather`，大幅提升 Eager 推理与训练吞吐（目标 3090 静态图仍保持 `≥35~50 FPS`、部署参数量 `<6M`）。
4. **充分利用 3090 服务器已有数据与缓存（严禁通过跳板机传大文件）**：
   - 远端目录：`/mnt/sda1/liushubin/PrismaStereo`，Python：`/mnt/sda1/conda-envs/py39/bin/python`（注意 `PYTHONPATH=/mnt/sda1/liushubin/ffs_remote/pydeps_py39:/mnt/sda1/liushubin/PrismaStereo`）。
   - 已有就绪数据与缓存（无需重下/重算）：
     - `/mnt/sda1/liushubin/datasets/booster_cache`（38 场景 752×1028，30 训 / 8 验零重叠）
     - `/mnt/sda1/liushubin/datasets/fs374_teacher_cache`（已离线缓存完毕的 394 对训练集 `FoundationStereo-374.5M` 稠密视差）
     - `/mnt/sda1/liushubin/datasets/vkitti2`（21,260 对）& `/mnt/sda1/liushubin/datasets/sceneflow`（13,064 对 Driving+Monkaa）
     - `/mnt/sda1/liushubin/ffs_remote/data_public_lite/dataset_index.json`（KITTI-15 / Middlebury-Q / ETH3D 固定 85%/15% 划分）
     - 同时可先只读检查 `/mnt/sda1/zhangtianxin/data/` 下是否还有可直接复用的公开立体数据集（如 `CREStereo / TartanAir / FlyingThings3D / IRS / Middlebury`）或更强的离线 DINOv2 权重。
   - 热启动权重：`/mnt/sda1/liushubin/PrismaStereo/checkpoints/v3_1/best_tom.pth`。
   - 同步规范：代码统一本地提交推送至 `https://github.com/HashBrownsKing/PrismaStereo.git`，3090 上通过 `git pull` 拉取（若直连超时使用 `https://gh-proxy.com/https://github.com/HashBrownsKing/PrismaStereo.git`），**严禁通过 `3090-via-pi` 跳板机上传或下载任何权重/数据集**，在 `tmux` 后台启动训练并确认 GPU 满载运行。

请先阅读上述本地台账与 `V3.1` 源码并排查 3090 可用数据/显存，提出 `PrismaStereo-V3.2` 的架构与训练升级方案后，实现独立目录版本、通过 `verify_and_benchmark.py` 本地全检、推送 GitHub 并在 3090 上启动训练。
```
