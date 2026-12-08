# ICC-WM 设计说明

> 本文档记录架构与超参的**取值理由**，每条都标了出处。实现见 `src/`。
> 最后更新：2026-12。

---

## 0. 一句话

**一个状态流动 + 全部历史进条件（ICC）+ 4D 分数 RoPE 表达不规则时间 + 卷积编解码把体积压成 token。**

---

## 1. 为什么要改 CRONOS

| CRONOS 的做法 | 问题 |
|---|---|
| `X₀ = [I₁..I_T]` 堆 T 个输入通道，`X₁ = [I_target]×T` 广播 | 星形拓扑：T 条冗余的 two-point 传输 |
| 推理 `traj[-1].mean(dim=1)` | 必须平均，因为 T 条路径指向同一点 |
| 补零到 16 槽 → 取 8 个 → 不足则**重复最后一帧** | 7/8 通道常是同一张图 → **教模型"复制输入"** |
| 时间 = `week / 255` 的正弦编码 | 实测 18/32 维标准差 < 1e-3，短跨度（12 周）编码差异仅 1.42% |

**实测后果**：新数据上模型 nrmse **0.0618** vs LCI **0.0582**（输）；BioFlow 论文表 2 复现的 CRONOS 在 LUMIERE 上 Δ-Pearson 仅 **0.08**（≈ 恒等预测器的 0）。

---

## 2. 架构

```
x_τ (B,1,96,96,64)              噪声态
H   (B,V,1,96,96,64)            变长历史（右侧 pad，vol_mask 标记）
t   (B,V+1)                     真实周数（小数参与 RoPE）
τ   (B,)                        流时间

① ConvStem（/16，3 层 conv）     每个体积独立过 → (B,144,d)
② ICC 拼接                      [h₁..h_V, x_τ] → (B,(V+1)·144,d)
③ DiT block × L                 adaLN-Zero(τ) + RoPE-4D 自注意力 + MLP
④ ConvHead（4 层 ConvTranspose） 只解码状态那 144 个 token → (B,1,96,96,64)
⑤ 损失                          只监督目标体素（+ 可选 hinge / dice）
```

### 2.1 为什么是"卷积 + DiT"而不是纯 DiT

| 方案 | token/卷 | 一个 token 要产出 | 判断 |
|---|---|---|---|
| 纯 DiT, p=16 | 144 | **4,096 个体素（一个线性层）** | 无空间归纳偏置，400 样本学不动 |
| 纯 DiT, p=8 | 1,152 | 512 个体素 | 序列 8,064，过拟合风险高 |
| **卷积编解码 + DiT（本方案）** | **144** | 由卷积共享权重上采样 | ✅ |

BioFlow 与 VolDiT 都是这个结构（卷积 patch 编码器 + DiT + 卷积解码器 / VQ-GAN 潜空间 + patchify + DiT）。
**中间的 Transformer 段是纯 DiT block，没有任何卷积**——这是"DiT 主干"成立的地方。

### 2.2 为什么历史进序列（ICC）而不是进记忆

| | BioFlow（记忆） | 本方案（ICC） |
|---|---|---|
| 历史 token | 只做 K/V，进序列的只有状态 | 与状态同处一条序列 |
| 每步 ODE 计算 | 144 token 过 L 层 | (V+1)·144 过 L 层（≈7×） |
| 历史之间能否互相注意 | ❌ | ✅ |

选 ICC 的理由：胶质瘤的"变化速度"是**跨多次随访的趋势**，需要历史之间互相比较。
代价是每步更贵，但在 1,008 token 的规模下注意力矩阵仅 ~4 MB，不是瓶颈。
**而且 ICC 是 BioFlow 的超集**：加 mask 就退化成记忆检索，所以"跑不赢 BioFlow"本身是可解释的负结果。

### 2.3 为什么时间用 4D 分数 RoPE

- **RoPE 的点积只依赖位置差** → 时间差直接进入注意力，而不是被压成一个全局向量；
- **位置可以是小数** → 13 周 / `dt0`=4 → 位置 3.25，不规则采样不需要插值到网格；
- `diffusers` 的 `get_1d_rotary_pos_embed` 的 `pos` 参数本身接受浮点数组，所以"分数位置"不需要特殊实现；
- VideoCanvas 的 Temporal RoPE Interpolation 正是 `pos = tᵢ/N`，我们推广到 4 轴 `(t, D, H, W)`。

⚠️ **BioFlow 论文全文没有位置编码**（`position`/`RoPE`/`rotary` 零命中），这是它的缺口，我们补上了。

---

## 3. 超参取值与出处

### 3.1 固定值（照抄前沿，不参与搜索）

| 参数 | 取值 | 出处 / 理由 |
|---|---|---|
| `head_dim` | **64** | DiT 全部配置（384/6、768/12、1024/16、1152/16）头维都是 64；k-diffusion 的 `image_transformer_v2` 同样固定 64 |
| `mlp_ratio` | **4** | DiT 标准 |
| `adaLN` | **adaLN-Zero** | DiT 消融：adaLN-Zero 优于 adaLN、cross-attn、in-context 之外的其它条件注入 |
| `norm` | LayerNorm（elementwise_affine=False）+ adaLN 调制 | DiT |
| `act` | SiLU（adaLN 分支）/ GELU（MLP） | DiT |
| `rope_theta` | 10000 | 标准；数据量不足时搜它只会得到噪声 |
| `output init` | 速度头**零初始化** | 保证初始 `v≡0`，即起点严格等于恒等预测器，不"偷跑" |

### 3.2 层数 `depth = 6`（搜索区间 4–8）

三条独立证据：

1. **DiT 官方**：DiT-S 12 层 / 384 / 6 头（33M），DiT-B 12 层 / 768 / 12 头（130M），DiT-L 24 层（458M）。
   层数与宽度同步增长，且**都是在 ImageNet 上训到收敛**的规模。
2. **VolDiT（3D 医学 DiT，arXiv:2603.25181）**：其 XS 配置正是 **depth 6 / hidden 384 / 6 heads / 17.2M**，
   并在 LUNA16 上取得 FID 0.009；其 Table 2 显示**放大到 131M 反而变差（0.014）**，作者归因于"医学数据集小 + 迭代数固定"。
3. **The Depth Delusion（arXiv:2601.20994）**：架构条件化 scaling law 给出临界深度
   **`D_crit ≈ W^0.44`**，超过它再加层**损失反而上升**。
   代入：`W=256 → D_crit ≈ 11.5`；`W=384 → D_crit ≈ 13.7`。
   **我们候选的 4/6/8 全部远低于临界值，因此不需要担心"过深"。**
   该文还给出"宽度应比深度快 2.8× 增长"——小数据下我们更应偏向加宽而非加深。

**结论：`depth = 6`，搜索 4/6/8。**

### 3.3 宽度 `width = 384`（搜索区间 256–384）

- DiT-S = 384，VolDiT-XS = 384，二者都是"小数据集可用"的规模；
- 384 / 64 = 6 个头，整除；
- 256 作为参数匹配档（≈ 9–12M，接近 CRONOS 的 7.8M），用于公平对比。

### 3.4 `patch = 16`（搜索区间 8–16）

- **BioFlow 在 LUMIERE 上的实际配置就是 `64×96×96` + `16×16×16` → 144 token/卷**；
- 我们的体积是 `96×96×64`（同一张体积换个轴序），所以同样的 patch 也得到 **6×6×4 = 144**；
- token 数对比（7 卷合计）：

| patch | token/卷 | 序列长度 | 注意力矩阵 |
|---|---|---|---|
| 4 | 9,216 | 64,512 | 16.6 GB ❌ |
| 8 | 1,152 | 8,064 | 260 MB ✅ |
| **16** | **144** | **1,008** | **4 MB ✅** |

- 代价：单 token 覆盖 4,096 体素，**小病灶可能被糊掉**——这也是 `patch=8` 必须进搜索的原因。

### 3.5 `dt0 = 4 周`

RoPE 时间位置 = `week / dt0`。
- LUMIERE 术后随访实测：中位间隔 **12 周**（audit），跨度 1–255 周；
- `dt0 = 4` 时，一次典型随访的间隔对应位置差 3，短跨度（4 周）也能分辨；
- 搜索 2 与 4 两个点。

### 3.6 `drop_path = 0.1`

小数据 + 弱归纳偏置是 Transformer 的主要风险。stochastic depth 是 ViT/DiT 系列在小数据上最有效的正则项。
搜索 0 / 0.1 / 0.2。

---

## 4. 流与损失

### 4.1 源：BioFlow 的间隔加权平均

```
d_tar = max(ε, min_i |Δt_i|)
σ_tar = sqrt(σ_b · d_tar)
a_i   = softmax(−|Δt_i| / σ_tar)
S_tar = Σ_i a_i X_i
```

BioFlow Table 3 的消融（ACDC）显示：

| 源 | NRMSE |
|---|---|
| 加权平均 | **0.0320** |
| 最新扫描 | 0.0332（+3.8%）|
| 纯噪声 | 0.0357（+11.6%）|

⚠️ **但该消融的判据是 NRMSE，那正是奖励"复制"的指标。** 所以"源怎么选"在
"是否学到变化"这个维度上尚未被回答。本实现的 `source_mode` 因此暴露为开关
（`weighted | last | mean | noise`），并要求用 **change-correlation** 重新评判。

### 4.2 随机插值 `σ²(τ) = σ²_max · τ(1−τ)`

I2SB longitudinal（MICCAI 2026 DGM4MICCAI）Eq.(3)，`σ_max = 1`，两端为零、中点最大。
它让最优预测器变成"位移的条件期望"，而不是 0。

⚠️ **但该文自己的 Table 2 显示：只有桥（σ_max=1）时，海马 ROI 仍输给恒等基线
（MAE 358 vs 340，win rate 0.38）。** 所以 σ 不是解药。默认 `sigma_max = 0`，
作为搜索开关（0 / 0.1 / 0.3）；体素空间下 σ_max=1 未经验证，不直接抄。

### 4.3 三个反恒等损失

| 损失 | 状态 | 说明 |
|---|---|---|
| Biomarker consistency（Dice）| ✅ 已实现 `seg_aux_w` | **LUMIERE 每个时点都有坏死/强化/水肿标签**，这条监督 CRONOS 完全没用 |
| Identity hinge | ✅ 已实现 `identity_hinge_w` | `max(0, e(dt) − ‖pred−x₀‖)²`；`e(dt)` 由训练集按 Δt 分桶的中位位移幅度估计（`build_e_table`）|
| Δ-map head | ❌ 未实现 | 体素空间下与主输出意义重叠，优先级最低 |

### 4.4 损失类型

默认 **MSE**。**不用 L1**：在"编辑起点 + 逐体素"的设定下，`v≡0` 是 L1 的精确最优解
（梯度等权、符号抵消），会把模型推向退化。这一点在 WM_CRONOS 的另一个项目里已被实测证实过。

---

## 5. 评估

**不用 NRMSE 选点。** I2SB 原文：

> "Model selection is based on **change-correlation** rather than validation reconstruction error,
> since **low MSE correlates with identity collapse**."

本实现记录：

| 指标 | 恒等预测器的值 | 说明 |
|---|---|---|
| `change_corr`（ROI / 全卷）| **0** | 预测变化 vs 真实变化的 Pearson |
| `win_rate` | **0**（严格 beats-floor，平局算输）| 赢过 LCI 的样本比例 |
| `nrmse` vs `nrmse_anchor` | 相等 | 仅作对照，不作选择依据 |
| `Δτ-response` | 完全平坦 | 固定历史只改 query 时间，位移应单调增 |

---

## 6. 与现有方法的定位差异

| | CRONOS | BioFlow | IMMFM | VideoCanvas | **ICC-WM** |
|---|---|---|---|---|---|
| 历史进入 | 源（广播）| 记忆（cross-attn）| 多边缘监督 | 条件 token | **序列（ICC）** |
| 时间 | week/255 正弦 | Δ → 每头 bias | 段内二次路径 | **分数 RoPE** | **4D 分数 RoPE** |
| 位置编码 | 无 | **无** | — | RoPE | **RoPE（补上空间轴）** |
| 3D 医学 | ✅ | ✅ | ✅ | ❌（视频）| ✅ |
| 反恒等监督 | ❌ | ❌ | ❌ | ❌ | **✅（seg + hinge）** |

---

## 7. 参考

- CRONOS, ICLR 2026 — arXiv:2512.16577
- BioFlow, NeurIPS 2026 WS — 本地 `papers/BioFlow_neurips2026ws.txt`
- IMMFM, AISTATS 2026 — 本地 `papers/IMMFM_aistats2026.txt`
- DiT — arXiv:2212.09748
- VolDiT — arXiv:2603.25181（code: Cardio-AI/voldit）
- The Depth Delusion — arXiv:2601.20994
- PRDiT, ICLR 2026 — arXiv:2606.20112
- VideoCanvas, CVPR 2026 Findings — arXiv:2510.08555
- I2SB identity shortcut, MICCAI 2026 DGM4MICCAI
- OminiControl, ICCV 2025 — arXiv:2411.15098（code: Yuanshi9815/OminiControl）
- Diffusion Forcing — arXiv:2502.06764
