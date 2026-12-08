# 实验计划与两个「暂不实现」的设计

> 本文档有两部分：
> **§1–3** 是**现在就要跑**的实验（当前架构，不含任何 B/C 改动）；
> **§4–5** 是**完整保留、暂时不实现**的两个设计（B 因式分解注意力、C 同位置 bias），
> 连同动机、公式、代价、触发条件一起记下来，等基线结果出来再决定要不要上。

---

## 1. 当前实现状态

| 模块 | 状态 |
|---|---|
| 4D 分数 RoPE（时间/空间四轴，小数位置） | ✅ 有测试 |
| ConvStem(/16) + DiT(adaLN-Zero) + ConvHead | ✅ 有测试 |
| attention 走 `F.scaled_dot_product_attention` | ✅ 与手写版数值一致 |
| ICC 序列（历史 + 状态拼一条） | ✅ |
| 源：间隔加权 / last / mean / noise 四模式 | ✅ 修正 `last` 取最后一帧 |
| 随机插值 σ（i2sb / parabola） | ✅ parabola 补 `σ'(τ)ε` 目标项 |
| identity hinge（相对最后观测） | ✅ 已实现，默认关 |
| 分割辅助（dice） | ✅ 已实现，默认关 |
| 变长历史 + `vol_mask` + `−inf` mask | ✅ 修正 collate 合约 |
| 指标：change_corr / win_rate / Δτ-response | ✅ 恒等预测器分别为 0 / 0 / 0 |
| 训练循环：NaN 守卫、nan-aware 验证、原子 checkpoint | ✅ |
| 四套自测 | ✅ 全过 |

### 审计修复摘要（三轮并行审计）

| 严重性 | 数量 | 典型问题 |
|---|---|---|
| P0 | 5 | `collate` 把 pad 槽当真实、状态槽当无效 → 源塌缩成全零；`load_split` 读不了 `np.save`；`source last` 取到最老帧 |
| P1 | 8 | τ 正弦嵌入漏 ×1000（206/384 维常数）；`drop_path` 是逐元素 dropout；`θ` 从不生效；evaluate 不处理 NaN；`val_batches=8` 只覆盖 4 个病人 |
| P2 | 30+ | 死代码、override 列表解析、HPO 脚本不 fail-fast、bf16 dtype 等 |

---

## 2. 现在要跑的实验（**不含 B/C**）

### 组件链路（已接通并测试）

```
.npy ─load_split→ LongitudinalPairs ─collate→ ICCFlow.training_step
                                                 │
                                                 ├─ EMA
                                                 └─ evaluate（change_corr / win_rate）
                                                        │
checkpoints/<run>/best.pt ──────────────────────────────┘
        │
        └─ eval.py → predict → 与 lci / mean / linear 三个基线对比
                     → summary.json + per_case.csv + Δτ 扫描
```

**训练策略（`configs/lumiere.yaml` 默认值）**

| 项 | 值 | 理由 |
|---|---|---|
| `lr` | 1e-4 | 与 CRONOS 一致；22M 模型 + AdamW 的常规值 |
| `batch_size` × `grad_accum` | 2 × 2 = **4** | ConvStem 的全分辨率激活是显存大头，用累积换有效 batch |
| `amp` | **bf16** | 24 GB 卡上 1.5–2× 吞吐；bf16 不需要 GradScaler |
| `num_epochs` | 150 | 约 400 对 / 4 = 100 步每 epoch → **~15k 步** |
| `warmup_ratio` | 0.05 | 750 步 |
| `drop_path` | 0.1 | 小数据 + 弱归纳偏置的主要正则 |
| `ema_decay` | 0.999 | 约 9k 步后达到设定值，15k 步预算内合理 |
| `eval_every` | 2 | 每次全 val 验证 ≈ 1 个 epoch 的算力，每 epoch 验证会让训练时间翻倍 |
| `patience` / `min_epochs` | 30 / 20 | 按"验证次数"计 |
| 选点 | **`change_corr_roi`** | 不用 val MSE（恒等塌缩下 MSE 更低）|

### E0 链路验证（约 5 分钟）

```bash
export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
cd ~/llc/WM_ICC
python src/tests/test_pipeline.py       # 端到端：合成数据→训练→评估→基线
python src/train.py --config configs/lumiere.yaml --smoke --max-steps 20 \
  --out checkpoints/e0_smoke
```

判据：`ALL OK`；smoke 能写出 `best.pt`；`empty_roi_cases` 不是全部样本。

### E1 阶段 1：容量搜索（6 组）

```bash
bash scripts/hpo_stage1.sh 0
```

| # | depth | width | heads | 参数量 | 目的 |
|---|---|---|---|---|---|
| 1 | 4 | 256 | 4 | 9.3M | 最接近 CRONOS（7.8M）|
| 2 | 6 | 256 | 4 | 11.7M | |
| 3 | 8 | 256 | 4 | 14.0M | 验证 `D_crit≈11.5` 之前是否还在涨 |
| 4 | 4 | 384 | 6 | 17.4M | |
| 5 | 6 | 384 | 6 | 22.7M | 默认档 |
| 6 | 8 | 384 | 6 | 28.0M | |

每组 60 epoch，判据 **`change_corr_roi`**。

### E2 identity hinge 消融（3 组）

```bash
# a) 基线（无 hinge）
python src/train.py --config configs/lumiere.yaml --out checkpoints/e2_nohinge

# b) hinge=0.1
python src/train.py --config configs/lumiere.yaml \
  --override "identity_hinge_w=0.1" --out checkpoints/e2_hinge

# c) hinge=0.1 且参数与 CRONOS 对齐（公平对比）
python src/train.py --config configs/lumiere.yaml \
  --override "identity_hinge_w=0.1,depth=4,width=256,heads=4" --out checkpoints/e2_hinge_small
```

> ⚠️ hinge 的 `e(dt)` 表在 `roi_only=False`（全卷）口径下生成，与 `disp` 同口径。
> 这是本仓库默认；如果改成 ROI 口径，`e` 会放大约 `1/肿瘤占比` 倍，hinge 会永远触发。

### E3 测试集评估（E1/E2 的最优配置）

```bash
python src/eval.py --config configs/lumiere.yaml \
  --ckpt checkpoints/e1_L6_d384/best.pt --split tst --out eval/tst_L6_d384
```

输出：模型 + `lci` / `mean` / `linear` 三基线的
`nrmse(full/ROI)`、`change_corr(full/ROI)`、`win_rate`，以及 Δτ 位移曲线。

> **硬性要求**：相对 LCI 的结论必须同时报 `mean` 和 `linear`。
> 我们自己的 audit 测到 `mean` 基线的 Δ-Pearson 已有 **0.37**，
> 所以"ΔP=0.39"这种数字单独看说明不了什么。

### 判据总表

| 指标 | 恒等预测器的值 | 用作 |
|---|---|---|
| **`change_corr_roi`** | **0** | **主判据 / 选点** |
| `win_rate`（严格 beats-floor）| 0 | 辅 |
| `nrmse_roi` vs `nrmse_anchor_roi` | 相等 | 仅对照 |
| Δτ-response 单调性 | 0 | 检测是否学到变化 |

**参考线**：BioFlow 论文表 2 在 LUMIERE 上报 CRONOS 的 Δ-Pearson = **0.08**、BioFlow = **0.39**。

---

## 3. 为什么先不加 B / C

两个设计都是**为了让模型更容易发现"同位置跨时间"这条关系**。但：

1. **基线还没跑过。** 现在没有任何一次真数据训练结果，不知道 `change_corr` 落在哪。
2. **它们都改结构**，一旦加上，之后所有消融都要重跑。
3. **C 会关掉 flash**（float bias 需要物化 N×N），如果之后要上 `patch=8` 就白做。
4. **实测支持"先测基线"**：未训练网络的注意力对"同位置跨时间"是 **1.03× 均匀**
   （0.54% vs 0.52%），说明这条关系**完全不来自结构**，要么靠训练学、要么靠 B/C 给。
   先看训练能不能学会，是回答这个问题的第一步。

> ### ⚠️ 2026-12-08 修订：这个排序要改
>
> 上面第 4 条的推论被后来的分析反向利用了：
>
> - **如果这条关系不来自结构，而 400 个样本又学不出来，那基线大概率卡在 0 附近。**
>   （三个地板：① 注意力没先验 ② MSE 偏保守 ③ 22M/400 过拟合）
> - 所以 **"先跑基线"仍然要做，但它的作用变成"验证诊断"**，而不是"找最优配置"。
> - **B 的优先级下调**（ProgFormer 已做，见 §4 顶部）。
> - **C 的优先级上调**：35 行、6 个参数、状态行数学上恒为零（不可能加剧恒等塌缩），
>   是抬"注意力地板"最便宜的手段。
>
> 修订后的顺序：**降参数（L6/d256）→ 跑基线 → 立刻上 C 的 A/B → 合成预训练**。

---

## 4. 设计 B：因式分解注意力（TimeSformer 式）—— **暂不实现**

> ### ⚠️ 2026-12-08 更新：B 已不再新颖
>
> **ProgFormer**（arXiv 2607.27537，2026-07，CC BY 4.0）已经把这件事做完了：
>
> > "each Coarse block applies **spatial and causal temporal MHSA** to patch tokens"
> >
> > "applies **causal temporal MHSA across the T+1 inputs at each patch location**"
>
> 它的"同 patch 位置跨 T+1 个输入做时间注意力"**就是因式分解时空注意力**，
> 而且**同位置是结构保证的**（同一个 patch 索引 n）—— 比 B 的设计更彻底。
> 它的消融还证明这很关键：`w/o Coarse 7.23`、`w/o Fine 24.79`。
>
> **⇒ 如果我们做 B，必须引用 ProgFormer 并说明 delta。**
> **⇒ 相对的，设计 C（可学 bias）反而更好讲故事**：它是"软先验"，
> 与 ProgFormer 的"硬因式分解"形成对照，而且能回答"这个先验到底该不该硬编码"。
> 详见 `docs/PRETRAINED_WANTED.md` §11。

### 动机

现在时间与空间被压进同一个 4D 位置编码，模型要在 1008 个 key 里自己发现
"同一个 (d,h,w)、不同 t" 的 token 该多看一眼。**没有任何结构保证它这么做。**

### 结构

```
现在：  一次全局 SDPA，序列 = (V+1)×144 个 token
B：     两个轴分开做
          时间轴：对每个空间位置 p，在 (V+1) 个体积间做 attention
          空间轴：对每个体积 v，在 144 个位置间做 attention
```

### 数据布局

```python
z = cat([z_hist, z_tau], dim=1)          # (B, V+1, 144, d)  不再 flatten

# 时间轴
h = z.permute(0, 2, 1, 3).reshape(B * 144, V + 1, d)
h = attn_time(h, pos_t)                   # pos_t: (V+1,) 只需要 1 维位置
h = h.reshape(B, 144, V + 1, d).permute(0, 2, 1, 3)

# 空间轴
h = z.reshape(B * (V + 1), 144, d)
h = attn_space(h, pos_s)                  # pos_s: (144, 3) 用 (d,h,w)
h = h.reshape(B, V + 1, 144, d)
```

### 附带的好处：RoPE 分辨率

| 注意力 | 位置维度 | head_dim 分配 | 频率档数 |
|---|---|---|---|
| 现在（4D 合并）| 4 轴 | 16/16/16/16 | 每轴 8 |
| **B 的时间轴** | **1 轴** | **64** | **32** |
| B 的空间轴 | 3 轴 | 32/16/16 | 16/8/8 |

**时间的频率分辨率提高 4 倍**，直接对着"短跨度分辨力不足"的病。
需要把 `apply_rope_4d` 泛化成 `apply_rope_nd(q, k, pos, chunks)`。

### 代价（实测估算）

| 项 | 全连接 | 因式分解 |
|---|---|---|
| 注意力对数 | 1,016,064 | **152,208**（6.7× 少）|
| qkv 投影 MAC | 446 M | 892 M（两套）|
| 分数计算 MAC | 390 M | 58 M |
| **单层总 MAC** | ~1.38 G | ~1.31 G（**基本持平**）|
| 参数 | 18d²/块 | 22–25d²/块（**+20~40%**）|

**在 patch=16 下几乎不省算力**（投影主导）；但在 `patch=8` 时分数项变成 25 G，
因式分解省 **5.4×**，那时它是唯一可行的长序列方案。

### 实现要点

1. `apply_rope_nd(q, k, pos, chunks=[64])` / `chunks=[32,16,16]`
2. 时间轴的 mask 形状变成 `(B, 144, V+1)`，`RoPEAttention` 需接受这种形状
3. 空间轴不需要 mask
4. 每个 block 两套 `norm + qkv + proj`，adaLN 输出 9 个向量（或共享）
5. **必须保留 `attn_impl='manual'` 分支做数值对照**

### 触发条件（只满足其一才做）

- E1 结果显示 `depth≥8` 明显优于 `depth=4/6`（说明需要更多层来间接实现跨时间比较）；
- 或者注意力可视化显示模型**根本没有**形成"同位置跨时间"的模式；
- 或者决定要上 `patch=8`。

---

## 5. 设计 C：同位置 bias —— **暂不实现**

### 动机

同上。给"同位置跨时间"这对关系一个**可学的直接加分**，用 1 个参数替代"让模型在
1008 个 key 里自己找"。

### 公式

```
score(i,j) = qᵢᵀ·R(posⱼ−posᵢ)·kⱼ / √d_h
           + b · 1[ (dᵢ,hᵢ,wᵢ)=(dⱼ,hⱼ,wⱼ) 且 tᵢ≠tⱼ ]
```

### 掩码构造（完整代码）

```python
def build_hist_same_pos_mask(grid, n_vol, device, dtype):
    """(K,K) 0/1，K=(V+1)·N。只在「历史↔历史、同位置、不同体积」处为 1。"""
    n = int(np.prod(grid))                 # 144
    v = n_vol - 1                          # 历史数
    k = n_vol * n                          # 序列长度

    idx = torch.arange(k, device=device)
    blk = idx // n                         # 0..v-1 历史, v 状态
    pos = idx % n

    is_hist   = blk < v
    same_pos  = pos[:, None] == pos[None, :]
    diff_blk  = blk[:, None] != blk[None, :]
    both_hist = is_hist[:, None] & is_hist[None, :]
    return (both_hist & same_pos & diff_blk).to(dtype)
```

**稀疏度**：V=3 时只有 `V(V-1)N = 864` 个 1，占 `576² = 331,776` 的 **0.26%**。

### 为什么只加在「历史↔历史」（这是关键）

`both_hist` 让**状态块对应的整行都是 0**：

```
状态 token 作为 query 时 bias 恒为 0
→ 状态 token 的注意力分布完全不受影响
→ 数学上不可能加剧"状态→最近扫描"的恒等塌缩
```

它只改变"历史 token 怎么互相更新"，而这个变化要通过**第 2 层**才间接影响输出
（第 1 层里所有 token 从同一份输入并行更新）。

### 重要澄清（我在设计时想错过一次）

加上 `+b` 对**所有**同位置历史 key 是**等量**的，所以：

- ✅ 它改变"同位置跨时间" vs "其它" 的配比
- ❌ 它**不改变**同位置集合内部的排序（最近一次扫描仍因内容相似而占优）

所以它**不会**特别放大"看最近一次"的倾向。我一度以为会，实测推导后发现不会。

### 参数化选项

| 方案 | 参数 | 语义 |
|---|---|---|
| ① 全局 1 个 | 1 | 验证这条关系有没有用 |
| **② 每头 1 个** | **6** | **推荐**，让不同头分工 |
| ③ 每层×每头 | 36 | 浅层偏跨时间、深层偏空间 |
| ④ 每头 + 随 Δt 衰减 | 12 | 会和 RoPE 重复 |

### 代价

| 项 | 影响 |
|---|---|
| **flash 失效** | float bias → 物化 N×N。patch=16 时 293 MB（6 层）可接受；**patch=8 直接出局** |
| 参数 | 6 个 |
| 代码 | ~35 行 |
| 实现 | `RoPEAttention` 加可选 `extra_bias`；`ICC3DDiT` 缓存 mask（与 τ 无关，每 batch 算一次）|

### 触发条件

- E1/E2 显示 `change_corr` 卡在 0 附近但**不是** NaN/全零（说明模型在学，只是没学到跨时间）；
- 或者注意力分解显示训练后"同位置跨时间"质量仍 ≈ 均匀。

### 验证方法（如果做了）

1. **A/B/C 三档**：`b=0`（现状）/ `b` 可学 / `b` 固定 +1
2. **直接量注意力**：训练后重跑分解实验，看"跨时间·同位置"从 0.54% 变成多少
3. **看学到的 b**：正值 → 需要显式诱导；≈0 → 模型找到了别的路；负值 → 我们的假设错了

**三种结果都能写进论文。**

---

## 6. 决策树

```
E1 阶段 1（6 组容量）
├─ change_corr_roi > 0.2        → 架构方向对：进 E2（hinge），再做 patch/正则
├─ 0 < change_corr_roi < 0.2    → 在学但不够：
│                                 ① 先做 E2（hinge，最便宜）
│                                 ② 若 hinge 无效 → 上 §5 设计 C（35 行，先验证假设）
│                                 ③ 若 C 也无效 → 上 §4 设计 B 或 patch=8
└─ ≈ 0（且验证集非 NaN）       → 不是容量问题：
                                  ① 查数据/源：跑 4 个 source_mode 对照
                                  ② 查损失：σ>0 / hinge / dice
                                  ③ 都不行 → 回到"历史进条件"这个大前提本身
```

---

## 7. 服务器命令速查

```bash
cd ~/llc/WM_ICC
export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
export CUDA_VISIBLE_DEVICES=0
export PYTHONIOENCODING=utf-8

tmux new -s icc

# 测试
python src/tests/test_pairs.py

# 单组训练
python src/train.py --config configs/lumiere.yaml --out checkpoints/baseline

# 阶段 1
bash scripts/hpo_stage1.sh 0 2>&1 | tee hpo_stage1.log
```

`--override` 支持 `key=value` 逗号分隔；列表用分号：`enc_channels=[32;64;128;256]`。
