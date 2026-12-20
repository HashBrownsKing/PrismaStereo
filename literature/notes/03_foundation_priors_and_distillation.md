# 专题文献精读 03：基础模型先验、单双目协同与特权知识蒸馏

> **涵盖论文**：C01 FoundationStereo (`2501.09898`)、C02 MonSter++ (`2501.08643`)、C03 DEFOM-Stereo (`2501.09466`)、C04 Depth Anything V2 (`2406.09414`)、A02 Fast-FoundationStereo (`2512.11130`)、A03 Lite Any Stereo (`2511.16555`)。

---

## 1. 为什么单目深度基础模型能显著改善镜面与透明场景？

**C04 Depth Anything V2 (`2406.09414`)** 通过纯合成高精度标签教师 + 62M 大规模真实无标注图像伪标签蒸馏，学习到了极强的**全局透视结构、语义先验与物体级平面连续性**。因此：
- 当人类或 `Depth Anything V2` 看到一面挂在墙上的镜子或一块落地窗玻璃时，即便镜面反射出远处的房间、玻璃透出街景，单目语义先验仍能凭借**边框轮廓、反射畸变、反光纹理、墙面透视连续性**判断其是一个**连续的平坦前景表面**。
- **C01 FoundationStereo (`2501.09898`)** 通过 Side-Tuning Adapter 融合 `Depth Anything V2` 特征与 CNN 局部纹理特征，并结合 Axis-Aligned Cost Filtering（APC）与百万级合成数据（FSD），在 Booster 透明/反光场景实现里程碑级零样本泛化。
- **C02 MonSter++ (`2501.08643`)** 与 **C03 DEFOM-Stereo (`2501.09466`)** 进一步验证了**单双目迭代互促（Mutual Refinement）**：
  - 单目深度提供全局结构与无纹理/反光区先验，但存在**全局尺度-平移模糊（Scale-Shift Ambiguity）**；
  - 双目匹配在朗伯纹理区提供极其精准的**度量级绝对视差锚点（Metric Anchors）**，但会在镜面/玻璃区失效；
  - 用高置信度双目锚点对单目深度进行**最小二乘尺度-平移对齐（Scale-Shift Alignment）**，即可将无量纲单目先验转化为度量级表面约束！

---

## 2. 从"推理期挂载大模型"到"零推理开销特权蒸馏"的范式转换

尽管 FoundationStereo、MonSter++、DEFOM-Stereo 与 ARStereo 在精度上极具统治力，但它们均在**推理期**保留了 ViT-S/B/L 单目基础模型（25M–335M 参数），单帧耗时数百毫秒至数秒，完全无法满足端侧 $\ge 30\text{ FPS}$ 约束。

结合 **A02 Fast-FoundationStereo (`2512.11130`)** 与 **A03 Lite Any Stereo (`2511.16555`)** 的核心突破，我们可以将大模型红利完全转移至**训练期**：

1. **分治式压缩与非对称蒸馏（Asymmetric Privileged Distillation）**：
   - 仅在**训练期**加载冻结的 `Depth Anything V2`（单目相对深度 + 表面法向亲和力教师）和 `FoundationStereo`/`ARStereo`（双目高精度教师），端侧推理模型保持 $1.0\text{M}\sim 3.6\text{M}$ 参数。
   - 端侧学生模型（V3 / V4）在左目分支仅附加一个 `~0.35M` 参数的**轻量级单目结构与法向头**，专门蒸馏教师的：
     - **尺度-平移不变结构亲和力（Scale-Shift Invariant Affinity）**；
     - **局部表面法向一致性**；
     - **材质语义边界（ToM 区域概率与镜框边缘）**。
2. **零标注自动挖掘 ToM 歧义掩码（Disagreement-Driven Self-Supervised ToM Mining）**：
   - 在百万级无标注真实双目图像（如 Fast-FoundationStereo 的 1.4M 真实对）上，对比**对齐后的单目教师视差 $\hat{d}_{\text{teacher\_mono}}^{\text{aligned}}$** 与 **原始双目相关峰值视差 $\hat{d}_{\text{raw\_corr}}$**：
     $$M_{\text{ToM}}^{\text{pseudo}}(\mathbf{x}) = \mathbb{I}\!\left[\left|\hat{d}_{\text{teacher\_mono}}^{\text{aligned}}(\mathbf{x}) - \hat{d}_{\text{raw\_corr}}(\mathbf{x})\right| > \tau_{\text{ToM}}\right]$$
   - 物理直觉极其深刻：**在普通朗伯区，单目对齐深度与双目相关峰值高度一致；凡是双目相关峰远小于单目表面深度的区域，几乎必然是镜面虚像、透射玻璃或强高光反射！** 这一机制使得端侧小模型的 ToM 材质门控头无需昂贵人工像素级标注，即可在海量真实世界场景中自监督学会精准定位镜面与玻璃！
3. **三阶段 Sim-to-Real 课程学习（源自 Lite Any Stereo & ARStereo）**：
   - **Stage 1（通用几何预热）**：合成朗伯大数据建立精准亚像素匹配与通道代价聚合基础；
   - **Stage 2（非朗伯物理专项强化）**：引入 ARS / DREDS / ClearPose / 物理合成高光-玻璃叠加数据，联合激活 `DMP-Stem`、`RTD-Head` 双层分解与 `BGPS` 镜面平面传播；
   - **Stage 3（真实域特权蒸馏与泛化对齐）**：混合真实困难基准与百万级伪标签真实双目对，锁定零样本跨域能力同时防止遗忘朗伯锐度。
