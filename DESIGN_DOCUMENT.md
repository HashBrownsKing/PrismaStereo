# PrismaStereo：面向端侧实时（$\ge 30\text{ FPS}$）与非朗伯高难场景（镜面、透明、反光）的双目深度估计架构与训练方法设计文档

> **项目定位**：提出 **PrismaStereo** 轻量化双目深度估计模型族（参数量覆盖 $0.9\text{M}\sim 3.8\text{M}$），在保持纯 2D 重参数化卷积与静态张量算子（零 `Conv3d`、零长串行 `ConvGRU`、零 `fft2`）以满足端侧 $\ge 30\text{ FPS}$ 实时部署的同时，系统融合**光学物理分解、单演局部相位、体渲染累积透射率、并行前缀平面传播与特权基础模型蒸馏**，从物理机理根治镜面、透明与强反光（ToM+S）场景的匹配崩溃问题。

---

## 1. 任务分析、文献核心洞察提取与端侧硬件约束

基于 [literature/README.md](file:///d:/StereoMatching/literature/README.md) 中系统整理的 20 篇核心 arXiv 文献（以及 4 篇跨领域光学/信号/渲染奠基文献），本任务需同时攻克两个在现有研究中长期对立的矛盾：**极致端侧速度（低参数量、$\ge 30\text{ FPS}$）** 与 **非朗伯高难材质鲁棒性（镜面、透明、反光）**。

### 1.1 从轻量化端侧文献提取的 4 条黄金硬件设计准则
综合 `LightStereo (2406.19833)`、`Fast-FoundationStereo (2512.11130)`、`Lite Any Stereo (2511.16555)`、`LiteMatch (2606.31636)`、`CGI-Stereo (2301.02789)` 与 `MobileOne (2206.04040)` 的核心结论：

1. **用"通道增强 3D 代价体 + 纯 2D 聚合"彻底替代"4D 代价体 + `Conv3d`"**（源自 `LightStereo`）：
   - 端侧 GPU（Jetson Orin Nano/NX）与嵌入式 NPU（地瓜派 RDK S100 BPU、RK3588 NPU）上，`Conv3d` 访存密集且常回退至 CPU/DSP。将 $1/4$ 尺度代价体压缩为 3D 张量 $(B, D/4, H/4, W/4)$，把视差维 $D/4$ 映射为 2D 通道维，配合左图上下文引导的通道激发（`CGI-Stereo` / `CoEx`），可将聚合耗时压缩一个数量级。
2. **彻底消除长串行 `ConvGRU` 循环，采用单次前向 + 代价体稳定性监督**（源自 `LiteMatch` & `Fast-FoundationStereo`）：
   - 8–32 步串行 `ConvGRU` 依赖动态查表与隐藏状态回传，不仅破坏流水线并行，更在 INT8 量化下导致误差累积。通过直接对代价体施加稳定分布监督（类 `CVC-Loss`）与单次/1 步局部细化，即可在免长迭代下获得锐利视差。
3. **训练期多分支 + 部署期无损结构重参数化（`switch_to_deploy()`）**（源自 `MobileOne`）：
   - 训练期采用 $3\times 3 + 1\times 1 + \text{Identity}$ 多分支提升梯度表达力，部署前代数融合为单一 $3\times 3$ 卷积核与偏置，实现**零精度损失的端侧 SRAM 访存缩减**。
4. **避免端侧不支持的非标算子**：
   - 放弃 `rfft2`（改用纯空间域 2D 深度可分离正交核）、放弃自定义 CUDA `mamba_ssm` 核（改用 $\lceil \log_2 L \rceil$ 步纯切片乘加并行前缀扫描），确保全图可无痛导出 ONNX / TensorRT / BPU / RKNN。

### 1.2 从非朗伯文献提取的三大物理失效机制分解
综合 `Booster (2301.08245)`、`SMD-Nets (2104.03866)`、`TranScene (2505.14008)`、`ARStereo (2612.21621)` 与 `GREATEN (2604.09142)` 的实证分析，非朗伯场景不能笼统视为同一种噪声，而是**三种截然不同的光学物理失效机制**：

| 失效类型 | 光学成像方程与物理机理 | 常规轻量化双目为何必然失效 | PrismaStereo 对应物理破解模块 |
|---|---|---|---|
| **A. 强高光 / 漆面反光（Specular）** | Shafer 双色反射模型：$I(\mathbf{x}, \mathbf{v}) = m_d \mathbf{c}_d + m_s(\mathbf{x}, \mathbf{v})\mathbf{c}_s$。高光项随左右目视角 $\mathbf{v}$ 移动，产生虚假视差 $d_{\text{spec}} \neq d_{\text{true}}$ 并导致 RGB 过饱和。 | 原始 RGB 直接卷积，把视角相关高光烤入匹配特征，导致相关峰偏移或坍塌。 | **模块 1：`DMP-Stem`**（自适应 SUV 正交无高光投影 + 2D 单演 Riesz 局部相位 + 高光门控代价体）。 |
| **B. 透明介质 / 半透玻璃（Transparent）** | 双层光学叠加：$I = \alpha I_{\text{fg}} + (1-\alpha) I_{\text{bg}}$。沿视差轴呈**双峰分布**，物理玻璃视差必大于背景视差（$d_{\text{fg}} > d_{\text{bg}}$），但背景纹理响应往往远强于玻璃。 | `Softmax + Soft-Argmin` 假定单层不透明表面，对远近视差对称加权，必然被强背景纹理劫持或平均出半空飞点。 | **模块 3：`RTD-Head`**（受 NeRF 启发的前向-后向 Beer-Lambert 累积透射率 `cumsum` + 高消光首击探针双层读出）。 |
| **C. 平面镜 / 大面积镜面（Mirror）** | 平面镜内虚像构成**严格满足双目极线几何的虚拟立体像对**，且 $Z_{\text{virt}} > Z_{\text{mirror}} \implies d_{\text{virt}} < d_{\text{mirror}}$。局部匹配在虚像深度极其锐利且高置信。 | 任何纯局部光度匹配器在物理上都无法区分"平面镜"与"开放门洞"；局部 CNN 感受野无法将镜框深度传播至镜面中心。 | **模块 4：轻量单目法向头 + 闭式 `WLS-Align` + `BGPS` 四向并行前缀平面扫描**（$O(HW)$ 线性时间沿镜框锚点线性外推倾斜平面）。 |

---

## 2. PrismaStereo 整体架构与四大跨领域核心创新

### 2.1 旗舰版（PrismaStereo-V3 / V4-Pro）端到端数据流架构

```mermaid
flowchart LR
    IL["Left RGB I_L (B,3,H,W)"] --> DMP["M1: DMP-Stem\n(Adaptive SUV + Riesz Phase)"]
    IR["Right RGB I_R (B,3,H,W)"] --> DMP

    DMP -->|"I_sf, Phase, S_spec"| ENC["RepMobile FPN Encoder\n(1/4, 1/8, 1/16, Deploy-Fusable)"]
    ENC -->|"F_L4, F_R4, S_spec"| CV["M2: Specular-Gated 3D Cost Volume\n(B, D/4, H/4, W/4)"]
    CV --> AGG["Channel-Boosted 2D RepAggregator\n+ Left Context Excitation (Zero Conv3d)"]
    AGG -->|"Cost Logits (B, D/4, H/4, W/4)"| RTD["M3: RTD-Head (Beer-Lambert cumsum)\nFront-to-Back Ray Transmittance"]

    RTD -->|"d_fg, d_bg, eta_trans, U_stereo"| WLS["M4a: Closed-Form 2x2 WLS-Align\n(Lambertian Anchor Alignment)"]
    ENC -->|"Left 1/8 & 1/16 Only"| MONO["Asymmetric Mono-Normal-ToM Head\n(n_hat, d_mono, p_ToM, b_edge)"]
    MONO -->|"d_mono, p_ToM"| WLS

    WLS -->|"d_mono_aligned, w_anchor"| BGPS["M4b: BGPS 4-Way Parallel Prefix Scan\n(log2(L) Steps in Slant Space d, dx, dy)"]
    MONO -->|"n_hat, p_ToM, b_edge"| BGPS
    RTD -->|"d_fg, U_stereo"| BGPS

    BGPS -->|"d_planar (1/8 -> 1/4)"| REF["Normal-Guided Residual Refiner\n(V4-Pro: +CEPA & 1-Step NIG Evidential Lookup)"]
    REF --> UP["Convex 3x3 Mask Upsampler (4x)\n-> Crisp Full-Res Disp (B,1,H,W)"]
```

---

### 2.2 创新模块一：`DMP-Stem`（可微双色反射正交分解与 2D 单演局部相位前端）

> **跨领域来源**：光学物理（Shafer 1985 双色反射模型 & Mallick CVPR 2005 SUV 空间）+ 经典信号处理（Felsberg & Sommer 2001 2D 单演信号 / Riesz 正交滤波）。

#### (1) 自适应双色无高光正交投影（Adaptive SUV Projection）
给定输入图像 $I \in [0, 1]^{B \times 3 \times H \times W}$，首先经轻量全局平均/最大池化 + 两层 $1\times 1$ MLP 预测场景主光源单位色度向量 $\hat{\mathbf{e}}_s \in \mathbb{R}^{B \times 3 \times 1 \times 1}$（以中性白光 $\mathbf{e}_0 = \frac{1}{\sqrt{3}}(1, 1, 1)^\top$ 为残差基准并做 $L_2$ 归一化）：
$$\hat{\mathbf{e}}_s = \frac{\mathbf{e}_0 + 0.35 \tanh(\Delta \mathbf{e}(I))}{\left\|\mathbf{e}_0 + 0.35 \tanh(\Delta \mathbf{e}(I))\right\|_2}$$
随后以 $O(1)$ 逐像素解析计算平行于高光光源的分量 $I_{\parallel}$ 与正交漫反射无高光分量 $I_{\perp}$：
$$I_{\parallel} = \langle I, \hat{\mathbf{e}}_s \rangle \in \mathbb{R}^{B \times 1 \times H \times W}, \qquad I_{\perp} = I - I_{\parallel}\hat{\mathbf{e}}_s \in \mathbb{R}^{B \times 3 \times H \times W}$$
代入双色反射方程 $I = m_d \mathbf{c}_d + m_s(\mathbf{x}, \mathbf{v})\hat{\mathbf{e}}_s$，可见 $I_{\perp}$ **在数学上精确消除了视角相关高光强度 $m_s(\mathbf{x}, \mathbf{v})$**！同时基于"高亮度且低色度饱和度即高光"的物理判据输出显式高光置信度图：
$$S_{\text{spec}}(\mathbf{x}) = \sigma\!\left(\kappa_1 \left(I_{\parallel}(\mathbf{x}) - \tau_s - \kappa_2 \|I_{\perp}(\mathbf{x})\|_2\right)\right) \in (0, 1)$$
其中 $\kappa_1, \kappa_2, \tau_s$ 为可学习标量参数（整个光源分解分支参数量 $< 1\text{K}$）。

#### (2) 纯 2D 空间域 Riesz-Gabor 局部相位滤波器组（NPU 友好，零 FFT）
为抵抗透明玻璃带来的**乘性亮度衰减（$L \mapsto c L$）**与反光眩光带来的**加性直流面纱（$L \mapsto L + b$）**，对灰度亮度 $L$ 施加多尺度（$3\times 3$ 与空洞率 $2$ 的 $3\times 3$）零均值偶对称带通核 $f_{\text{even}}$（拉普拉斯高斯型）及奇对称水平/垂直 Riesz 核 $(f_{\text{odd}, x}, f_{\text{odd}, y})$（Scharr 旋转各向同性差分核，作为可微初始化卷积核）：
$$E_s(\mathbf{x}) = \sqrt{(f_{\text{even}}^{(s)} * L)^2 + (f_{\text{odd}, x}^{(s)} * L)^2 + (f_{\text{odd}, y}^{(s)} * L)^2 + \epsilon}$$
$$\cos\phi_s = \frac{f_{\text{even}}^{(s)} * L}{E_s}, \qquad \sin\phi_{s, x} = \frac{f_{\text{odd}, x}^{(s)} * L}{E_s}, \qquad \sin\phi_{s, y} = \frac{f_{\text{odd}, y}^{(s)} * L}{E_s}$$
上述无量纲局部相位单位向量 $(\cos\phi_s, \sin\phi_{s, x}, \sin\phi_{s, y}) \in [-1, 1]^3$ 严格免疫乘性衰减与加性偏置，且无 `atan2` 角度跳变，仅需极少量 $3\times 3$ 深度卷积即可将 $[I, I_{\perp}, S_{\text{spec}}, \{\cos\phi_s, \sin\phi_{s,x}, \sin\phi_{s,y}, E_s\}_{s=1,2}]$ 融合成高光/透射不变特征。

---

### 2.3 创新模块二：高光门控 3D 代价体与重参数化通道增强 2D 聚合

- **高光错位抑制相关代价体（Specular-Gated Cost Volume）**：
  在 $1/4$ 分辨率下，将特征通道分为外观漫反射组与局部相位结构组，对每个视差候选 $d \in \{0, \dots, D_4-1\}$ 计算分组归一化点积相关性，并依据左右高光掩码差异 $\Delta S_{\text{spec}}(y, x, d) = \max(S_{\text{spec}, L}(y, x), S_{\text{spec}, R}(y, x-d))$ 动态压制外观通道中的单侧高光污染，同时保持相位相关通道的权重：
  $$V(d, y, x) = (1 - \lambda_s \Delta S_{\text{spec}}(y, x, d)) \cdot \text{Corr}_{\text{app}}(d, y, x) + \lambda_p \cdot \text{Corr}_{\text{phase}}(d, y, x)$$
- **通道增强 2D 重参数化沙漏聚合（Channel-Boosted Rep2D Aggregator）**：
  在 $(B, D_4, H/4, W/4)$ 上执行 3 级 2D U-Net（$1/4 \to 1/8 \to 1/16 \to 1/8 \to 1/4$），全程采用支持 `switch_to_deploy()` 的深度可分离 `RepConv2d`（$D_4 \to 1.5 D_4 \to 2 D_4$ 通道扩增）与左图上下文引导的 `Sigmoid` 通道门控激发，实现零 `Conv3d` 的高效全局-局部几何聚合。

---

### 2.4 创新模块三：`RTD-Head`（前向-后向 Beer-Lambert 射线累积透射率双层视差读出头）

> **跨领域来源**：神经体渲染（NeRF / 3DGS Volume Transmittance Rendering）+ 双峰混合密度建模（SMD-Nets）。

放弃传统的对称 `Softmax` 读出，沿相机射线**从近到远（即从最大视差 $d = D_4 - 1$ 降至最小视差 $d = 0$）**翻转代价体逻辑值 $\tilde{\ell}_j = \ell_{D_4 - 1 - j}$：

1. **逐平面光学不透明度与排他累积透射率**：
   $$\alpha_j = \sigma(\tilde{\ell}_j + b_\alpha) \in (0, 1), \qquad T_j = \exp\!\left(\sum_{m=0}^{j-1} \log(1 - \alpha_m + \epsilon)\right), \quad T_0 = 1$$
   工程上通过沿视差维做单次 `torch.cumsum` 并前向补零一位即可完全向量化计算，**零循环、零额外卷积参数**。
2. **Beer-Lambert 高消光首击探针双层解耦**：
   定义光学消光倍率 $\gamma > 1$（默认 $\gamma = 3.0$）的高消光透射率 $T_j^{(\gamma)} = (T_j)^\gamma$：
   - **前景首击物理表面权重**（锁定透明玻璃/半反表面）：
     $$w_j^{\text{fg}} = T_j^{(\gamma)} \alpha_j, \qquad \hat{d}_{\text{fg}} = \frac{\sum_j w_j^{\text{fg}} \tilde{d}_j}{\sum_j w_j^{\text{fg}} + \epsilon}$$
     当光线先遇到半透明玻璃（即便 $\alpha_{\text{fg}} = 0.35$）时，玻璃处 $T_{\text{fg}}^{(\gamma)} = 1$ 获得全权保留，而其后的透射背景被 $(1 - 0.35)^3 = 0.274$ 强力衰减 $3.6\times$，彻底避免背景纹理劫持！
   - **透射背景权重**（分离穿透玻璃后的背景深度）：
     $$w_j^{\text{bg}} = \left(1 - T_j^{(\gamma)}\right) T_j \alpha_j, \qquad \eta_{\text{trans}} = \frac{\sum_j w_j^{\text{bg}}}{\sum_j T_j \alpha_j + \epsilon} \in [0, 1]$$
     $$\hat{d}_{\text{bg}} = \eta_{\text{trans}} \frac{\sum_j w_j^{\text{bg}} \tilde{d}_j}{\sum_j w_j^{\text{bg}} + \epsilon} + (1 - \eta_{\text{trans}}) \hat{d}_{\text{fg}}$$
   - **物理自洽性证明**：
     - 在**透明双层射线**上，$w^{\text{fg}}$ 严格偏向近端大视差而 $w^{\text{bg}}$ 仅在首击后激活，天然满足物理序 $\hat{d}_{\text{fg}} \ge \hat{d}_{\text{bg}}$，且 $\eta_{\text{trans}}$ 自动作为像素级透明/双层混叠度指示器；
     - 在**单层不透明朗伯表面**上，首击处 $\alpha_{j^*} \to 1 \implies T_{j > j^*} \to 0 \implies \eta_{\text{trans}} \to 0$，双层头自动无偏退化为精准单层估计 $\hat{d}_{\text{fg}} = \hat{d}_{\text{bg}} = d^*$！
3. **射线不确定性（Normalized Ray Entropy）**：
   $$U_{\text{stereo}}(\mathbf{x}) = -\frac{1}{\log D_4} \sum_j \hat{w}_j \log(\hat{w}_j + \epsilon) \in [0, 1]$$

---

### 2.5 创新模块四：非对称轻量单目法向支路 + 闭式 `WLS-Align` + `BGPS`（边界锚定四向并行前缀平面扫描）

> **跨领域来源**：经典 SGM 扫描线动态规划 + Mamba 选择性状态空间（Hillis-Steele 并行结合前缀扫描）+ HITNet 倾斜平面假设 + 特权知识蒸馏（LUPI）。

专为攻克**平面/曲面镜内部虚像陷阱**与**大面积无纹理玻璃幕墙**设计（V3 / V4-Pro 引入）：

1. **推理期极轻左目单目结构-法向-材质头（~0.35M 参数）**：
   仅处理左目 $1/8$ 与 $1/16$ 特征（配合金字塔全局池化捕获房间/镜框全局透视上下文），输出：
   - 单位表面法向 $\hat{\mathbf{n}} \in \mathbb{S}^2$（$1/8$ 尺度）；
   - 非负相对单目视差先验 $\tilde{d}_{\text{mono}} = \text{Softplus}(z) \in \mathbb{R}_+^{B \times 1 \times H/8 \times W/8}$；
   - 四类材质概率分布 $\mathbf{p}_{\text{mat}} = \text{Softmax}(\mathbf{z}_{\text{mat}})$（`Lambertian, Specular, Transparent, Mirror`），定义非朗伯歧义概率 $p_{\text{ToM}} = 1 - p_{\text{Lambertian}}$；
   - 结构边框/深度不连续边界概率 $b_{\text{edge}} \in (0, 1)$（检测镜框、窗框、物体外轮廓）。
2. **闭式岭回归加权最小二乘对齐（`WLS-Align`，零参数解析解）**：
   利用高置信度朗伯锚点权重 $w_{\text{anchor}} = (1 - p_{\text{ToM}})\exp(-2 U_{\text{stereo}})(1 - S_{\text{spec}}) + 10^{-3}$，解析求解最优全局仿射对齐参数 $(s^*, t^*)$：
   $$(s^*, t^*) = \arg\min_{s, t} \sum_{\mathbf{x}} w_{\text{anchor}}(\mathbf{x})\left(s \tilde{d}_{\text{mono}}(\mathbf{x}) + t - \hat{d}_{\text{fg}}(\mathbf{x})\right)^2 + \lambda_s (s - 1)^2 + \lambda_t t^2$$
   通过 $2\times 2$ 克莱姆解析公式在单次前向内完成度量对齐 $\hat{d}_{\text{mono}}^{\text{aligned}} = \text{ReLU}(s^* \tilde{d}_{\text{mono}} + t^*)$，岭正则 $(\lambda_s, \lambda_t > 0)$ 保证即使全屏被镜面覆盖也绝不出现除零或 `NaN`。
3. **边界锚定四向并行前缀平面扫描（`BGPS`）**：
   定义像素级状态传递门控：
   $$a(\mathbf{x}) = 0.98 \cdot p_{\text{ToM}}(\mathbf{x}) \cdot \left(1 - b_{\text{edge}}(\mathbf{x})\right) \in [0, 0.98]$$
   沿四个主方向 $r \in \{\rightarrow, \leftarrow, \downarrow, \uparrow\}$，将一阶仿射倾斜平面递推拆解为两个标准一阶线性时变递推（完全满足结合律 $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$）：
   - **步 1（平面斜率传递）**：$\hat{s}_t^{(r)} = a_t \hat{s}_{t-1}^{(r)} + (1 - a_t) s_t^{\text{obs},(r)}$（$s^{\text{obs}}$ 由当前视差有限差分与预测法向 $-\hat{n}_x/\hat{n}_z$ 融合得到）；
   - **步 2（带斜率视差外推）**：$\hat{d}_t^{(r)} = a_t \hat{d}_{t-1}^{(r)} + \left(a_t \hat{s}_t^{(r)} + (1 - a_t) d_t^{\text{obs}}\right)$；
   - **步 3（方向锚点可达置信度传播）**：$\hat{c}_t^{(r)} = (0.96\, a_t) \hat{c}_{t-1}^{(r)} + (1 - a_t) w_{\text{anchor}}(t)$。
   采用 **Hillis-Steele 并行前缀扫描（Parallel Associative Scan）**，对于 $W/8 = 80$ 的扫描线仅需 **$\lceil \log_2 80 \rceil = 7$ 步纯向量切片乘加**（无串行 Python `for` 循环、无自定义 CUDA 算子、100% 精确等价串行递推），最后按四向锚点可达度 $\text{Softmax}(\hat{c}^{(r)}/\tau)$ 融合四向平面预测与 $\hat{d}_{\text{mono}}^{\text{aligned}}$，将整面倾斜镜子或落地玻璃精准填平！

---

### 2.6 创新模块五（V4-Pro 旗舰高精版）：跨视图极线相位注意力（`CEPA`）与 1 步法向引导证据 NIG 细化器

- **`CEPA`（Cross-View Epipolar Phase Attention）**：在 $1/8$ 尺度仅沿**同一水平极线行（1D Row Cross-Attention）**执行多头跨视图注意力（复杂度仅 $O(H W^2 / 8^3)$），并注入局部相位点积偏置与单侧高光抑制掩码，显著强化低纹理弯曲反光金属/玻璃边缘的长程跨视图对应。
- **`EvidentialNormalLookupRefiner`（1 步静态查表 + Normal-Inverse-Gamma 证据回归）**：
  受 `Deep Evidential Regression (1910.02600)` 启发，在 $1/4$ 尺度围绕 V3 平面校正后的视差 $\hat{d}_{\text{planar}}$ 在固定半径 $r=4$（共 $9$ 个偏移量）采样局部相关特征，结合上采样法向 $\hat{\mathbf{n}}$ 与左图上下文，单步预测 NIG 四参数 $(\Delta\gamma, \nu, \alpha, \beta)$（约束 $\nu > 0, \alpha > 1, \beta > 0$）：
  $$\hat{d}_{\text{refined}} = \text{clamp}(\hat{d}_{\text{planar}} + \Delta\gamma,\; 0,\; D_{\max}), \qquad \sigma^2_{\text{aleatoric}} = \frac{\beta}{\alpha - 1}, \qquad \sigma^2_{\text{epistemic}} = \frac{\beta}{\nu(\alpha - 1)}$$
  一次前向同时获得亚像素精细视差与物理可解释的偶然/认知不确定性图！

---

## 3. 四版本演进路线与硬件部署选型矩阵

为便于消融实验、版本隔离管理与不同算力端侧平台选型，PrismaStereo 实现为**四个完全独立、自包含的版本目录**（位于 [versions/](file:///d:/StereoMatching/versions) 下）：

| 版本目录 | 模型类名 | 核心新增创新 | 目标参数量 | 目标端侧平台与预期帧率（INT8/FP16 部署） | 适用场景定位 |
|---|---|---|---|---|---|
| [v1_rep_channel_base](file:///d:/StereoMatching/versions/v1_rep_channel_base) | `PrismaStereoV1` | `RepMobile` 重参数化骨架 + 3D 通道增强 2D 聚合 + 左上下文激发 + 凸组合上采样 | **~0.9M–1.1M** | RDK S100 BPU / RK3588 NPU (`256×320` >55 FPS) / Orin Nano (`384×640` >90 FPS) | 极速端侧基线与朗伯消融对照组 |
| [v2_optical_ray_transmittance](file:///d:/StereoMatching/versions/v2_optical_ray_transmittance) | `PrismaStereoV2` | V1 + **`DMP-Stem`**（SUV 无高光投影 + Riesz 局部相位）+ 高光门控代价体 + **`RTD-Head`**（Beer-Lambert 透射率双层解耦） | **~1.3M–1.5M** | RDK S100 BPU / RK3588 NPU (`256×320` >40 FPS) / Orin Nano (`384×640` >70 FPS) | 强反光金属、透明水瓶/玻璃避障轻量化首选 |
| [v3_planar_scan_mirror](file:///d:/StereoMatching/versions/v3_planar_scan_mirror) | `PrismaStereoV3` | V2 + **非对称轻量单目法向-ToM 头** + 闭式 **`WLS-Align`** + **`BGPS` 四向并行前缀平面扫描** | **~2.1M–2.5M** | Jetson Orin Nano (`384×640` 45–65 FPS) / RDK S100 BPU (`256×320` 30–40 FPS) | **主推旗舰均衡版**：全面攻克镜面、玻璃幕墙与强反光 |
| [v4_pro_evidential_refiner](file:///d:/StereoMatching/versions/v4_pro_evidential_refiner) | `PrismaStereoV4Pro` | V3 + **`CEPA` 极线相位注意力** + **1 步法向引导证据 NIG 亚像素细化器** | **~3.3M–3.9M** | Jetson Orin NX / AGX / Apple M 系列 (`384×640` 35–50 FPS) | 高精度端侧专业版（含校准偶然/认知不确定性输出） |

---

## 4. 完整训练方法设计（面向后续训练阶段）

> **说明**：按照任务要求，当前阶段仅完成文献梳理、方法设计与四版本模型代码实现与单元测试，**暂不启动训练**。以下为后续正式训练阶段设计的完整端到端方法体系（各损失函数已在每个版本的 `losses.py` 中完整实现并验证梯度）。

### 4.1 三阶段 Sim-to-Real 与非朗伯课程训练策略

1. **Stage 1：通用几何与代价体稳定性预热（~120k iters）**
   - **数据集**：SceneFlow (FlyingThings3D + Driving + Monkaa) + CREStereo + TartanAir + IRS（共 ~300K 合成双目对）。
   - **目标**：建立 `RepMobile` 特征提取、高光不变 `DMP-Stem`、通道增强 2D 聚合与 `RTD-Head` 在朗伯场景上的亚像素匹配精度；此阶段关闭镜面大范围 `BGPS` 强制覆写（或降低 `p_ToM` 权重），避免早期特征尚未收敛时平滑过头。
   - **增强**：非对称色彩抖动（模拟左右目白平衡/曝光差）、随机高光光斑合成（按照双色反射物理方程在左右目按不同视差注入高光斑，自监督监督 `S_spec`！）、局部遮挡擦除（Random Occlusion）。

2. **Stage 2：非朗伯物理专项强化与双层解耦训练（~80k iters）**
   - **数据集**：ARS-25K（`ARStereo` 非朗伯合成集）+ DREDS + ClearPose + TransCG + SynMirror + **在线物理透明/镜面混合数据增强（Online Optical Compositing）**（将真实/合成双目图按 $I_L = \alpha I_{L,\text{fg}} + (1-\alpha) I_{L,\text{bg}}$ 以真实已知的前景深度 $d_{\text{fg}}^*$ 与背景深度 $d_{\text{bg}}^*$ 合成双层透明样本，低成本无限扩充双层真值！）。
   - **目标**：全量激活 `RTD-Head` 前景/背景双层监督 + 物理序约束 $\mathcal{L}_{\text{order}}$ + 表面法向一致性 $\mathcal{L}_{\text{norm}}$ + 四类材质（`Lambertian / Specular / Transparent / Mirror`）分类与 `BGPS` 镜面平面传播。

3. **Stage 3：零推理开销特权大模型蒸馏与真实域跨域对齐（~60k iters）**
   - **数据集**：Booster（训练集）+ Middlebury + ETH3D + KITTI + 500K–1.4M 无标注真实室内外双目图像对（借鉴 `Fast-FoundationStereo` & `Lite Any Stereo`）。
   - **特权教师（仅训练期加载冻结，推理期完全移除）**：
     - 教师 1（单目结构与法向教师）：冻结 `Depth Anything V2-Large`（提取像素级相对深度、局部表面法向与多尺度结构亲和力）；
     - 教师 2（高精度双目教师）：冻结 `FoundationStereo` / `ARStereo`（生成真实无标注双目伪视差标签 $\hat{d}_{\text{teacher}}$）。
   - **零标注自监督 ToM 歧义掩码挖掘（Disagreement-Driven ToM Mining）**：
     在无标注真实双目数据上，自动对比单目教师对齐视差 $\hat{d}_{\text{mono\_T}}^{\text{aligned}}$ 与学生/基线原始光度相关峰视差 $\hat{d}_{\text{raw\_corr}}$：
     $$M_{\text{ToM}}^{\text{pseudo}}(\mathbf{x}) = \mathbb{I}\!\left[\hat{d}_{\text{mono\_T}}^{\text{aligned}}(\mathbf{x}) - \hat{d}_{\text{raw\_corr}}(\mathbf{x}) > \tau_{\text{ToM}}\right]$$
     凡是单目几何显著"近于"原始相关峰的区域（典型镜面虚像/透射玻璃），自动生成软伪标签监督 V3/V4 的材质门控头，从而无需昂贵人工标注即可泛化至真实家庭/商场/工业玻璃与镜面！

### 4.2 联合多任务与特权蒸馏损失函数体系

总损失由以下 6 项按版本渐进组合（具体权重配置见各版本 `losses.py`）：

1. **多尺度前景主视差损失（V1–V4）**：
   $$\mathcal{L}_{\text{disp}} = \text{SmoothL1}_\beta(\hat{d}_{\text{full}}, d_{\text{fg}}^*) + 0.5\,\text{SmoothL1}_\beta(\hat{d}_{\text{fg}}^{(1/4)}, d_{\text{fg}}^{*(1/4)}) + 0.3\,\text{SmoothL1}_\beta(\hat{d}_{\text{planar}}^{(1/8)}, d_{\text{fg}}^{*(1/8)})$$
2. **代价体分布稳定损失 $\mathcal{L}_{\text{CVC}}$（V1–V4，源自 `LiteMatch`）**：
   在 $1/4$ 视差体上构造以 $d_{\text{fg}}^*$（及透明区双峰 $d_{\text{bg}}^*$）为中心的窄拉普拉斯软目标分布 $q(d)$，计算体素级二元交叉熵 / KL 散度，迫使免迭代单次前向的代价体呈现尖锐可信峰。
3. **透明双层分解与物理序损失（V2–V4）**：
   $$\mathcal{L}_{\text{dual}} = \mathbb{I}_{\text{bg}}\,\text{SmoothL1}(\hat{d}_{\text{bg}}, d_{\text{bg}}^*) + \lambda_{\text{ord}}\,\text{ReLU}\!\left(\hat{d}_{\text{bg}} - \hat{d}_{\text{fg}}\right)$$
   其中物理序项无需真值标注即可在全部像素生效，从几何上杜绝背景视差反超前景表面。
4. **表面法向与倾斜平面切向一致性损失（V3–V4，源自 `GREATEN`）**：
   $$\mathcal{L}_{\text{norm}} = (1 - \langle \hat{\mathbf{n}}, \mathbf{n}^* \rangle) + \lambda_{\text{slant}}\left(\left\|\nabla_x \hat{d}_{\text{planar}} - s_x(\hat{\mathbf{n}})\right\|_1 + \left\|\nabla_y \hat{d}_{\text{planar}} - s_y(\hat{\mathbf{n}})\right\|_1\right)$$
   保证镜面/玻璃内部预测视差与表面法向一致，彻底消除镜面波浪畸变。
5. **特权单目尺度-平移不变蒸馏与 ToM 材质监督（V3–V4）**：
   - 对左目轻量单目分支施加 **Scale-Shift Invariant (SSI) 梯度与局部亲和力损失**，对齐冻结 `Depth Anything V2` 教师的相对深度结构；
   - 对 4 类材质头施加加权交叉熵（兼顾合成 ToM 真值与真实域不一致性挖掘伪掩码）。
6. **证据 Normal-Inverse-Gamma 负对数似然与正则损失（V4-Pro，源自 `Deep Evidential Regression`）**：
   $$\mathcal{L}_{\text{NIG}} = \frac{1}{2}\log\!\left(\frac{\pi}{\nu}\right) - \alpha\log(\Omega) + \left(\alpha + \frac{1}{2}\right)\log\!\left((d^* - \gamma)^2 \nu + \Omega\right) + \log\!\left(\frac{\Gamma(\alpha)}{\Gamma(\alpha + \frac{1}{2})}\right) + \lambda_{\text{ev}}|d^* - \gamma|(2\nu + \alpha)$$
   其中 $\Omega = 2\beta(1 + \nu)$。错误预测处强迫证据 $(2\nu + \alpha)$ 归零以抬升认知不确定性。

### 4.3 优化器、训练超参与端侧部署量化管线

- **优化器与学习率**：`AdamW`（`weight_decay=1e-4`, `betas=(0.9, 0.999)`），`OneCycleLR`（Stage 1 峰值 `lr=4e-4`，Stage 2 `lr=2e-4`，Stage 3 `lr=8e-5`），全局梯度裁剪 `max_norm=1.0`，开启 BF16/AMP 混合精度训练。
- **端侧部署导出流程（针对 Jetson TensorRT / 地瓜派 RDK S100 BPU / RKNN）**：
  1. 训练完成后调用 `model.eval()` 与 `model.switch_to_deploy()`，将全部 `RepConv2d` 三分支无损合并为单路 $3\times 3$ 卷积；
  2. 静态分辨率（如 `256×320` 或 `384×640`）导出 ONNX opset 13/17；
  3. **混合精度量化保护策略（PTQ / QAT）**：
     - 特征提取骨架 `RepMobile` 与 2D 沙漏代价聚合全部量化为 **INT8**（占总计算量 $> 85\%$，享受最大 NPU/TensorCore 加速比）；
     - 将数值敏感的 `RTD-Head`（`log`/`cumsum`/`exp`）、`WLS-Align`（$2\times 2$ 矩阵求逆）与 `BGPS` 扫描保留 **FP16**（占总计算量 $< 5\%$），确保 INT8 量化后透明双层与镜面平面精度几乎无损衰减！

### 4.4 标准分辨率训练与跨分辨率验证/部署兼容机制
为了支持直接按照主流双目模型的标准分辨率训练（如 `320×736` / `384×768` 随机裁剪、`max_disp=192`），并无缝在非 16 整除的真实基准全图（SceneFlow `540×960`、KITTI `375×1242`、Booster `571×750`）以及端侧推理分辨率（`384×640` / `256×320`）下运行，V1–V4 代码已内置以下五项工程与数值机制：
1. **零开销顶部-右侧自动复制填充与精确裁剪（Top-Right Auto-Padding）**：`forward` 自动将非 16 倍数输入按 `(0, pad_w, pad_h, 0)` 顶部-右侧复制填充（不污染左边界 $x=0$ 的极线左移搜索），输出时精确裁剪回原始 `(H, W)`；当输入已是 16 倍数（如标准训练裁剪 `320×736` 或端侧静态 ONNX 导出）时完全跳过填充分支、不增加任何算子节点。`losses.py` 同步对多尺度真值做顶部-右侧零值/`ignore_index=-100` 对齐，杜绝插值拉伸错位。
2. **高分辨率大 Batch AMP FP16 防溢出**：全部 `losses.py`、`RTD-Head`、`ClosedFormWLSAlign` 与 V4-Pro 的 NIG 参数计算均内部强制在 `float32` 下完成归约，彻底杜绝单帧像素数 $> 65,504$ 时 `float16` 掩码求和溢出为 `NaN` 的问题。
3. **分辨率视场比例不变的 `BGPS` 衰减尺度**：V3/V4 中 `BoundaryAnchoredPlanarScan` 依据当前 $1/8$ 尺度空间尺寸动态缩放每步最大保持率 $r_{\max}(L) = 0.985^{L_{\text{ref}}/\max(H_8, W_8)}$ 与可达度衰减 $0.96^{L_{\text{ref}}/\max(H_8, W_8)}$，保证镜面平面传播覆盖的物理视场比例在 `320×736` 训练、`540×960`/`1142×1500` 验证与端侧部署之间完全一致。
4. **主流训练管线输入范围兼容（`input_range`）**：`Config` 原生支持 `"0_1"`（默认）、`"0_255"` 与 `"imagenet"`，自动还原至物理 `[0, 1]` 线性 RGB 空间后再进入 `DMP-Stem` 进行双色无高光正交分解。
5. **窄图/大视差安全防护**：代价体构建循环内置 `d >= w` 零切片保护，避免极端裁剪宽度小于 `max_disp` 时的拼接越界。
