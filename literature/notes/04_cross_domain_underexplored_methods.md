# 专题文献精读 04：跨领域高价值但尚未充分应用于轻量化双目的核心方法

> **涵盖论文**：D01 MobileOne (`2206.04040`)、D02 Mamba (`2312.00752`)、D03 Deep Evidential Regression (`1910.02600`)，以及光学物理、信号处理与神经体渲染经典文献：Shafer (1985) *Dichromatic Reflection Model*、Mallick et al. (CVPR 2005) *SUV Color Space*、Felsberg & Sommer (IEEE TSP 2001) *The Monogenic Signal*、Mildenhall et al. (ECCV 2020) *NeRF Volume Transmittance*。

---

## 1. 光学物理 $\to$ 双目特征前端：可微双色反射正交投影（SUV Specular-Free Subspace）

- **理论渊源**：Shafer (1985) 提出的**双色反射模型（Dichromatic Reflection Model, DRM）**指出，非均匀介电材质（塑料、陶瓷、漆面、涂膜玻璃等）的观测颜色是漫反射体分量与视角相关镜面界面高光的线性组合：
  $$I(\mathbf{x}, \mathbf{v}) = m_d(\mathbf{x})\, \mathbf{c}_d(\mathbf{x}) + m_s(\mathbf{x}, \mathbf{v})\, \mathbf{c}_s$$
  Mallick et al. (CVPR 2005) 提出 **SUV 色彩空间**：令单位向量 $\hat{\mathbf{e}}_s = \mathbf{c}_s / \|\mathbf{c}_s\|_2$ 为光源高光方向，将 RGB 向量正交投影至垂直于 $\hat{\mathbf{e}}_s$ 的二维子空间：
  $$I_{\parallel}(\mathbf{x}) = \langle I(\mathbf{x}), \hat{\mathbf{e}}_s \rangle, \qquad I_{\perp}(\mathbf{x}) = I(\mathbf{x}) - I_{\parallel}(\mathbf{x})\, \hat{\mathbf{e}}_s$$
  直接代入 DRM 公式可得：
  $$I_{\perp}(\mathbf{x}) = m_d(\mathbf{x})\!\left(\mathbf{c}_d(\mathbf{x}) - \langle \mathbf{c}_d(\mathbf{x}), \hat{\mathbf{e}}_s \rangle \hat{\mathbf{e}}_s\right)$$
  **视角相关的镜面高光项 $m_s(\mathbf{x}, \mathbf{v}) \hat{\mathbf{e}}_s$ 在解析上被精确归零（$O(1)$ 复杂度）！**
- **为何在深度学习双目中尚未充分运用**：主流立体匹配网络直接将原始 RGB 喂给 ResNet/MobileNet，迫使网络靠大量参数去"死记硬背"抑制高光。我们在 `DMP-Stem` 中将其改造为**可微自适应光源预测 + 零延迟解析正交分解**，并同步导出显式高光置信度图 $S_{\text{spec}}(\mathbf{x})$，仅增 < 1K 参数即可从源头剔除左右视图高光错位。

---

## 2. 经典信号处理 $\to$ 双目对比度/透射衰减不变特征：2D 单演信号与 Riesz 局部相位（Monogenic Local Phase）

- **理论渊源**：Felsberg & Sommer (IEEE TSP 2001) 提出的 **2D 单演信号（Monogenic Signal）**将 1D Hilbert 变换推广到二维空间，利用 2D Riesz 变换（偶对称带通响应 $f_{\text{even}}$ 与奇对称水平/垂直响应 $f_{\text{odd}, x}, f_{\text{odd}, y}$）构造局部能量与局部结构相位：
  $$E = \sqrt{f_{\text{even}}^2 + f_{\text{odd},x}^2 + f_{\text{odd},y}^2 + \epsilon}, \qquad \left(\cos\phi, \sin\phi_x, \sin\phi_y\right) = \frac{\left(f_{\text{even}}, f_{\text{odd},x}, f_{\text{odd},y}\right)}{E}$$
- **对透明与反光场景的独特威力**：
  1. **乘性透射衰减不变性**：光线穿过有色/半透玻璃时亮度按比例衰减 $L \mapsto c \cdot L$（$c > 0$），在归一化比值 $(\cos\phi, \sin\phi_x, \sin\phi_y)$ 中常数 $c$ 完全消去！
  2. **加性眩光面纱不变性**：反光雾霭叠加局部低频偏置 $L \mapsto L + b$，零均值带通与奇对称核天然滤除直流偏置 $b$！
  3. **端侧 NPU 极致友好**：相比 `LiteMatch` 使用全局 `rfft2`（众多嵌入式 NPU 不支持 INT8 FFT），我们采用多尺度固定/可微调的 $3\times 3$ 与空洞 $3\times 3$ 深度可分离卷积核实现空间域 Riesz-Gabor 正交滤波器组，**100% 纯 2D 卷积算子**，且以平滑有界单位向量 $(\cos\phi, \sin\phi_x, \sin\phi_y) \in [-1, 1]^3$ 规避 `atan2` 周期跳变。

---

## 3. 神经体渲染物理 $\to$ 透明双层视差读出：前向-后向 Beer-Lambert 射线累积透射率（Ray Transmittance Disparity Head）

- **理论渊源**：Mildenhall et al. (ECCV 2020, NeRF) 的**体渲染透射方程（Volume Rendering Transmittance）**沿光线从近到远积分介质不透明度 $\alpha_j$ 与累积透射率 $T_j = \prod_{m < j} (1 - \alpha_m)$。
- **为何颠覆传统双目 `Softmax`**：
  - 传统双目从 GC-Net 到 LightStereo 几乎清一色使用 `Softmax` + `Soft-Argmin`，其隐含假设是"单层绝对不透明朗伯表面"，对近景与远景视差完全对称看待，导致透明玻璃前的强背景纹理轻松吞噬微弱玻璃峰。
  - 若沿视差轴**从大视差（最近）向小视差（最远）**行进，用单次 `torch.cumsum` 计算排他累积透射率 $T_j = \exp\!\left(\sum_{m<j}\log(1-\alpha_m+\epsilon)\right)$，并构造高消光系数首击探针 $T_j^{(\gamma)} = T_j^\gamma$（$\gamma = 3.0$）：
    - **前景首击表面权重** $w_j^{\text{fg}} = T_j^{(\gamma)} \alpha_j$：在第一层半透玻璃处即获得完整权重，并将透射背景信号衰减 $\gamma$ 次幂，精准锁定玻璃物理表面 $\hat{d}_{\text{fg}}$；
    - **透射背景权重** $w_j^{\text{bg}} = (1 - T_j^{(\gamma)}) T_j \alpha_j$：在首击表面之前为零，仅提取穿透前景玻璃后的背景深度 $\hat{d}_{\text{bg}}$；
    - 在普通不透明朗伯物体上，首击处 $\alpha_{j^*} \to 1 \implies T_{j > j^*} \to 0$，自然无偏退化为单层精确视差！
  - **计算开销**：仅 1 次沿 $D$ 维的 `cumsum` + 逐元素乘加，**零新增卷积参数、零迭代循环**，原生兼容 ONNX opset 11+。

---

## 4. 经典 SGM 动态规划 + 选择性状态空间（Mamba）+ 证据不确定性 $\to$ 镜面平面传播与置信度融合

- **理论渊源**：
  - **D02 Mamba (`2312.00752`)** 与 **Hillis-Steele 并行前缀扫描（Parallel Associative Scan）**：一阶线性时变递推 $y_t = a_t y_{t-1} + b_t$ 的复合算子 $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$ 严格满足结合律，长度为 $L$ 的扫描线仅需 $\lceil \log_2 L \rceil$ 步并行向量倍增即可精确求解（$L=80$ 仅需 **7 步纯切片乘加**，彻底摆脱自定义 CUDA 核与 Python 串行循环！）。
  - 将其引入双目**仿射切平面空间 $(d, \partial_x d, \partial_y d)$**，并由 ToM 材质门控 $a_t = 0.98 \cdot p_{\text{ToM}}(t)(1 - b_{\text{edge}}(t))$ 驱动：
    - 在非镜面/玻璃区 $a_t \approx 0$，100% 保持原双目亚像素锐度；
    - 在镜框边界 $b_{\text{edge}} \to 1 \implies a_t \to 0$，严格阻断跨边界渗漏；
    - 在镜面/玻璃内部 $p_{\text{ToM}} \to 1, b_{\text{edge}} \to 0 \implies a_t \to 0.98$，四方向（$\rightarrow,\leftarrow,\downarrow,\uparrow$）同步传播镜框锚定的平面深度、斜率及**方向锚点可达置信度 $c_t$**，以 $O(HW)$ 线性复杂度、$<0.7\text{ ms}$ 延迟将整面平面镜从虚像深坑恢复为平滑倾斜物理平面！
  - **D03 Deep Evidential Regression (`1910.02600`)**：在 V4-Pro 中将最终亚像素细化建模为 **Normal-Inverse-Gamma (NIG)** 证据分布 $(\gamma, \nu, \alpha, \beta)$，单次前向即可解耦输出**偶然不确定性（Aleatoric，源于传感器噪声与透明混叠）**与**认知不确定性（Epistemic，源于未见域或强镜面歧义）**，直接赋能下游机器人避障与 SLAM 建图置信度加权。
