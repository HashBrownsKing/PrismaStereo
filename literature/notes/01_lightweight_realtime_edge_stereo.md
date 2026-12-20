# 专题文献精读 01：轻量化与端侧实时双目深度估计

> **涵盖论文**：A01 LightStereo (`2406.19833`)、A02 Fast-FoundationStereo (`2512.11130`)、A03 Lite Any Stereo (`2511.16555`)、A04 LiteMatch (`2606.31636`)、A05 CGI-Stereo (`2301.02789`)、A06 MobileStereoNet (`2108.09770`)、A07 HITNet (`2007.12140`)、A08 LightEndoStereo (`2503.00731`)、D01 MobileOne (`2206.04040`)。

---

## 1. 端侧实时部署（$\ge 30\text{ FPS}$）的核心硬件瓶颈剖析

现代高精度双目网络（如 PSMNet、IGEV-Stereo、RAFT-Stereo、FoundationStereo）在 NVIDIA Jetson Orin Nano、地瓜派 RDK S100 (Nash-e BPU) 或 RK3588 NPU 等端侧算力平台上难以稳定达到 30 FPS，根本原因并不只是 FLOPs 过高，而是以下**四类硬件极度不友好的算子与内存访问模式**：

1. **4D 代价体 + 3D 卷积 (`Conv3d`) 的带宽爆炸**：
   - 4D 代价体维度为 $(B, C, D/4, H/4, W/4)$，3D 卷积在移动端 GPU 上访存密集（低 Arithmetic Intensity），且在众多嵌入式 NPU（如 BPU / RKNN）上缺乏原生高速 `Conv3d` 硬件算子，被迫拆分或回退至 CPU/DSP。
2. **串行循环迭代细化（`ConvGRU` $\times 8 \sim 32$ 步）**：
   - 依赖上一步隐藏状态 $h_{t-1}$ 与动态 `grid_sample` 查表，彻底破坏流水线并行，且循环状态张量在 INT8 量化下易出现误差逐帧累积漂移。
   - 例如即便经过剪枝与 NAS 优化的 `Fast-FoundationStereo`（A02），在嵌入式单核 BPU 的轻量分辨率下仍往往受限于迭代更新开销（实测约 17 FPS 左右），若要突破 $\ge 30\text{ FPS}$ 必须彻底消除长串行迭代。
3. **推理期多分支残差拓扑（高 MAC 内存读写开销）**：
   - 常规 MobileNet / Inverted Residual 的多分支并行张量在推理时需占用额外片上 SRAM 缓冲。`MobileOne`（D01）证明通过**结构重参数化（Structural Re-parameterization）**将训练期多分支线性叠加融合为部署期单路 $3\times 3$ 卷积，可显著降低端侧实际延迟。
4. **全局 2D FFT / 全局 2D Self-Attention**：
   - `LiteMatch`（A04）采用 FFT 高频编码器增强边缘细节，但在嵌入式 NPU 编译器中 `rfft2`/`irfft2` 往往不支持 INT8 加速；全局 2D Attention 的 $O((HW)^2)$ 复杂度在高分辨率下不可承受。

---

## 2. 文献中可直接迁移的核心有效机制提取

| 文献 | 核心有效机制 | 对 PrismaStereo 设计的直接启发 |
|---|---|---|
| **A01 LightStereo** (`2406.19833`) | **Channel Boost 2D 代价聚合**：抛弃 4D 代价体与 `Conv3d`，直接构建 3D 代价体 $(B, D/4, H/4, W/4)$，将视差维 $D/4$ 当作 2D 卷积的通道维，通过通道扩展与轻量 2D 倒残差/多尺度聚合实现极致加速与高精度兼得。 | **核心骨架基石**：全部 4 个版本均采用 3D 代价体 + 通道增强型纯 2D 沙漏聚合，彻底零 `Conv3d`。 |
| **A05 CGI-Stereo** (`2301.02789`) | **上下文与几何交互（Context-Geometry Interaction）**：利用左图多尺度上下文特征调制代价体通道权重（类 CoEx 激发），用极低成本把语义边界注入几何匹配体积。 | **上下文激发**：在 2D 代价聚合的每一尺度引入左图特征引导的通道门控激发（Left-Guided Channel Excitation）。 |
| **A07 HITNet** (`2007.12140`) | **倾斜平面假设（Slanted Plane Hypotheses）**：不仅估计每像素视差 $d$，还显式建模局部平面法向/斜率 $(d, d_x, d_y)$，使倾斜平面能够线性外推而非阶梯状平滑。 | **镜面/玻璃平面传播核心思想**：启发我们在 V3/V4 的 4 向扫描中直接传播仿射平面状态 $(d, \partial_x d, \partial_y d)$，实现倾斜镜面的精确重建。 |
| **A04 LiteMatch** (`2606.31636`) | **代价体稳定性损失（CVC-Loss）+ 高频边缘补偿**：对代价体直接施加体素级二元交叉熵稳定约束，使无迭代单次前向网络也能输出尖锐、置信度清晰的视差概率分布。 | **免迭代单次收敛的关键**：在损失函数中引入代价体概率分布稳定监督，替代耗时的 16 步 ConvGRU。 |
| **A02 Fast-FoundationStereo** (`2512.11130`) & **A03 Lite Any Stereo** (`2511.16555`) | **大模型蒸馏 + 三阶段 Sim-to-Real 课程训练 + 百万级伪标签**：打破"小模型无法零样本泛化"的固有认知，以不到 1% 计算量继承基础模型泛化力。 | **训练范式核心**：端侧模型推理期保持 $1\sim 3.6\text{M}$ 超轻体量，将基础大模型知识全部通过训练期特权蒸馏吸收。 |
| **A06 MobileStereoNet** (`2108.09770`) & **D01 MobileOne** (`2206.04040`) | 深度可分离卷积 + **部署期结构重参数化 (`switch_to_deploy()`)**：训练期保留 $3\times 3 + 1\times 1 + \text{Identity}$ 丰富梯度通路，推理期代数合并为单一 $3\times 3$ 卷积。 | **零精度损失提速**：特征提取与 2D 代价聚合全面采用 `RepConv2d`，部署前一键无损合并。 |
| **A08 LightEndoStereo** (`2503.00731`) | **线性复杂度状态空间（Mamba）+ 模糊边界高频细化**：说明状态空间扫描在捕捉长程上下文以修复模糊/反光组织边界方面兼具速度与精度优势。 | 启发 V3/V4 用**纯张量并行前缀扫描（Parallel Associative Scan）**替代自定义 CUDA Mamba 算子，实现 $O(HW)$ 长程镜面传播且 100% 兼容 ONNX/NPU。 |

---

## 3. 轻量化双目方法在非朗伯场景的固有短板

尽管上述方法（尤其是 LightStereo、CGI-Stereo、Lite Any Stereo）在 KITTI / SceneFlow 上可轻松突破 50–100 FPS，但它们共同存在三大致命盲区：
1. **原始 RGB 输入直接卷积**：未解耦视角相关的高光反射分量，强高光会在左右视图产生虚假匹配峰。
2. **单峰 `Softmax` + `Soft-Argmin` 读取**：假设每条射线仅命中一个不透明朗伯表面，在透明玻璃前极易被高对比度背景纹理"劫持"，或把前景玻璃与背景墙平均为半空"飞点"。
3. **局部 2D 卷积感受野有限**：在面积较大的平面镜内部，左右视图的虚像同样满足极线几何一致性，局部代价聚合无法跨越 100–300 像素将镜框物理深度传播到镜面中心。
