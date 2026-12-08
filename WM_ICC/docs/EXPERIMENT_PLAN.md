# 实验计划与两个设计（B 已实现，C 暂不实现）

> 本文档有三部分：
> **§1–3** 实现状态与**现在就要跑**的实验；
> **§4** 设计 B（因式分解注意力）—— **✅ 已实现并测试通过**
> （`attn_layout: factored`，A/B 脚本 `scripts/run_layout_ab.sh`，
> 单元测试 `src/tests/test_factored.py`）；
> **§5** 设计 C（同位置 bias）—— **仍然暂不实现**，动机/公式/代价先记下来。

---

## 1. 当前实现状态

| 模块 | 状态 |
|---|---|
| 4D 分数 RoPE（时间/空间四轴，小数位置） | ✅ 有测试 |
| **设计 B：因式分解时空注意力** | ✅ **已实现**（`attn_layout: factored`），30 项测试 |
| **设计 C：同位置跨时间 bias** | ✅ **已实现**（`same_pos_bias`），30 项测试 |
| **VolDiT-XS 预训练 blocks 初始化** | ✅ 已实现（`init_from`），60 张量 0 mismatch |
| ConvStem(/16) + DiT(adaLN-Zero) + ConvHead | ✅ 有测试 |
| attention 走 `F.scaled_dot_product_attention` | ✅ 与手写版数值一致 |
| ICC 序列（历史 + 状态拼一条） | ✅ |
| 源：间隔加权 / last / mean / noise 四模式 | ✅ 修正 `last` 取最后一帧 |
| 随机插值 σ（i2sb / parabola） | ✅ parabola 补 `σ'(τ)ε` 目标项 |
| identity hinge（相对最后观测） | ✅ 已实现，默认关 |
| 分割辅助（dice） | ✅ 已实现，默认关 |
| 变长历史 + `vol_mask` + `−inf` mask | ✅ 修正 collate 合约 |
| 指标：change_corr / win_rate / Δτ-response | ✅ 恒等预测器分别为 0 / 0 / 0 |
| 训练循环：NaN 守卫、nan-aware 验证、原子 checkpoint、resume、早停 | ✅ |
| 自测 | ✅ **9 套全过** |

### 审计修复摘要（三轮并行审计）

| 严重性 | 数量 | 典型问题 |
|---|---|---|
| P0 | 5 | `collate` 把 pad 槽当真实、状态槽当无效 → 源塌缩成全零；`load_split` 读不了 `np.save`；`source last` 取到最老帧 |
| P1 | 8 | τ 正弦嵌入漏 ×1000（206/384 维常数）；`drop_path` 是逐元素 dropout；`θ` 从不生效；evaluate 不处理 NaN；`val_batches=8` 只覆盖 4 个病人 |
| P2 | 30+ | 死代码、override 列表解析、HPO 脚本不 fail-fast、bf16 dtype 等 |

---

## 2. 现在要跑的实验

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

## 3. 为什么 B / C 的顺序这么排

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

## 4. 设计 B：因式分解注意力（TimeSformer 式）—— **✅ 已实现**

> ### 状态（2026-12-08）
>
> **代码已落地并测试通过**：`ICC3DDiT(attn_layout='factored')`，
> 配置 `configs/lumiere.yaml: attn_layout: full|factored`，
> 单元测试 `src/tests/test_factored.py`（30 项），
> A/B 脚本 `bash scripts/run_layout_ab.sh`。
>
> ### 关键实测数字（`probes/param_table.py`）
>
> | 项 | full | factored |
> |---|---|---|
> | 注意力对数（V=6, N=144）| 1,016,064 | **152,208**（6.7× 少）|
> | 每块参数 | 18d² | 25.1d²（**+38.9%**）|
> | L6/d256 总量 | 11.66M | 14.43M（+24%）|
> | L6/d384 总量 | 22.67M | 28.88M（+27%）|
> | **时间轴 RoPE 频率对** | **8** | **32**（4×）|
> | patch=8 时注意力对数 | 65.0M | **9.35M**（7.0× 少）|
>
> ### ⚠️ B 已不再新颖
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
> **⇒ 写 B 必须引用 ProgFormer 并说明 delta。**
> **⇒ 相对的，设计 C（可学 bias）反而更好讲故事**：它是"软先验"，
> 与 ProgFormer 的"硬因式分解"形成对照，而且能回答"这个先验到底该不该硬编码"。
> 详见 `docs/PRETRAINED_WANTED.md` §11。

### 实现要点（实际落地的版本）

```python
# src/methods/fm_utils/rope.py
apply_rope_nd(q, k, pos, chunks)   # 新增：显式按轴分块；4d 变成它的等分特例
apply_rope_4d(q, k, pos)           # 保留，等价于 chunks=[dh/n_axes]*n_axes

# src/methods/fm_utils/dit3d.py
space_chunks(dh)                   # dh=64 -> (32, 16, 16)
FactoredDiTBlock                   # 时间 MHSA + 空间 MHSA + MLP，adaLN 输出 9 向量
ICC3DDiT(attn_layout='full'|'factored')
```

**时间轴的 Mask**：padding 体积在时间注意力里作为 key 被 mask 掉，
所以它们的**内容**不可能影响真实 token。空间注意力不需要 mask
（每个体积只在自己内部做注意力，padding 体积的输出被丢弃）。

**与预训练的兼容**：VolDiT 是纯空间 DiT，加载进 factored 时它的注意力映射到
`attn_s`，**时间分支保持随机初始化、其 adaLN 门控设为 0**
⇒ 初始化时该块等价于"空间注意力 + MLP"，即 VolDiT 的行为；训练时再打开时间门控。
这一条已在 `test_factored.py` 里钉住（`time.gate` 恰好为 0，`space.gate` 非 0）。

### 动机

现在时间与空间被压进同一个 4D 位置编码，模型要在 1008 个 key 里自己发现
"同一个 (d,h,w)、不同 t" 的 token 该多看一眼。**没有任何结构保证它这么做。**
（实测：未训练时这条关系只有 **1.03×** 均匀。）

### 结构

```
现在：  一次全局 SDPA，序列 = (V+1)×144 个 token
B：     两个轴分开做
          时间轴：对每个空间位置 p，在 (V+1) 个体积间做 attention
          空间轴：对每个体积 v，在 144 个位置间做 attention
```

### 数据布局（实际实现）

```python
z4 = cat([z_hist, z_tau], dim=1)      # (B, V+1, N, d)  保留 4D 视图，不 flatten

# 时间轴：N 并进 batch，序列维是 (V+1)
h = z4.permute(0, 2, 1, 3).reshape(B * N, V + 1, d)
h = attn_t(h, pos_t, vol_mask)        # pos_t: (B,V+1,1)；mask 广播成 (B*N, V+1)
h = h.reshape(B, N, V + 1, d).permute(0, 2, 1, 3)
z4 = z4 + gate_t * h

# 空间轴：(V+1) 并进 batch，序列维是 N
h = z4.reshape(B * (V + 1), N, d)
h = attn_s(h, pos_s)                  # pos_s: (N, 3) 用 (d,h,w)；不需要 mask
z4 = z4 + gate_s * h.reshape(B, V + 1, N, d)

z4 = z4 + gate_mlp * mlp(z4)
```

### 附带的好处：RoPE 分辨率

| 注意力 | 位置维度 | head_dim 分配 | 频率档数 |
|---|---|---|---|
| 现在（4D 合并）| 4 轴 | 16/16/16/16 | 每轴 8 |
| **B 的时间轴** | **1 轴** | **64** | **32** |
| B 的空间轴 | 3 轴 | 32/16/16 | 16/8/8 |

**时间的频率分辨率提高 4 倍**，直接对着"短跨度分辨力不足"的病。
已通过 `apply_rope_nd(q, k, pos, chunks)` 实现；`apply_rope_4d` 现在是它的等分特例
（`test_factored.py` 里钉住了"等分时两者逐位相同"）。

### 代价（实测）

| 项 | 全连接 | 因式分解 | 验证 |
|---|---|---|---|
| 注意力对数 | 1,016,064 | **152,208** | ✅ 6.7× 少 |
| qkv 投影 MAC | 446 M | 892 M（两套）| ✅ |
| 分数计算 MAC | 390 M | 58 M | ✅ |
| **单层总 MAC** | ~1.38 G | ~1.31 G | ✅ 基本持平 |
| 参数 | 18d²/块 | **25.1d²/块** | ✅ **+38.9%/块** |

**在 patch=16 下几乎不省算力**（投影主导）；但在 `patch=8` 时
注意力对数从 65.0M 降到 9.35M（**7.0× 少**），那时它是唯一可行的长序列方案。

### 触发条件（**三条都已满足，因此已实现**）

- ✅ 结构上没有任何保证会让模型形成"同位置跨时间"（实测 1.03× 均匀）；
- ✅ 结合 400 样本量，靠训练学出来的可能性低（三个地板里的 ①）；
- ✅ `patch=8` 时它是唯一可行方案（65.0M → 9.35M）。

### A/B 怎么跑

```bash
export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
bash scripts/run_layout_ab.sh                    # L6/d256 两种 layout
WIDTH=384 HEADS=6 bash scripts/run_layout_ab.sh  # L6/d384
```

判据：`change_corr_roi`（**同时看 `mean` 基线**，它本来就有 ~0.37）。
另外值得单独看：**训练后重跑注意力分解**，看"跨时间·同位置"从 0.54% 变成多少——
如果 factored 组显著更高，就说明"结构确实在引导对齐"，这本身就是一个可写的结论。

---

## 5. 设计 C：同位置 bias —— **✅ 已实现（2026-12-08）**

> ### 状态
>
> **代码已落地并测试通过**：`ICC3DDiT(same_pos_bias='global'|'head'|'layer_head')`，
> 配置 `configs/lumiere.yaml: same_pos_bias: none|global|head|layer_head`，
> 单元测试 `src/tests/test_same_pos_bias.py`（30 项）。
>
> **与 `attn_layout: factored` 互斥**：factored 的时间轴已经把"同位置跨时间"
> 变成结构保证，再叠 bias 是重复的同一件事，构造时会 `raise`。
>
> ### 三个实测出来的关键事实（都写进了测试）
>
> **① `depth=1` 时 bias 对输出**可证明地**没有影响。**
> bias 只改历史行；模型只解码状态行；第 1 层里所有 token 从同一份输入并行更新。
> 所以 depth=1 + bias 的梯度**恒为 0** —— 这不是 bug，是设计意图。
> 要训练 bias 必须 `depth >= 2`。
>
> **② 不能用 `F.scaled_dot_product_attention` 传 float mask 来实现 bias。**
> PyTorch 的融合 SDPA **不会把梯度回传给 `attn_mask`**（返回的是 0），
> 于是 bias 在 forward 里看起来生效、训练时**永远学不到**。
> 实测：autograd 梯度精确为 0，而有限差分 dL/db ≈ 5e-3。
> ⇒ 走显式分数计算（`scores + add → softmax → @v`）。反正 float mask
> 本来就已经强制物化 N×N，所以这不算额外代价。
>
> **③ 三层零初始化串联会挡住到 bias 的梯度。**
> `ConvHead.out` → `adaLN_out` → 每个 block 的 `adaLN` 门控，任一层为 0 都会
> 精确截断。所以"训练第 0 步 bias 梯度为 0"是预期的；验证可训练性时
> 必须先模拟暖机状态（测试里有 `warm_up_zero_inits`）。
>
> ### 参数与代价
>
> | 模式 | 参数 | 说明 |
> |---|---|---|
> | `none` | 0 | 默认 |
> | `global` | **1** | 验证这条关系有没有用 |
> | `head` | **heads**（6）| 推荐，让不同头分工 |
> | `layer_head` | depth×heads（36）| 浅层偏跨时间、深层偏空间 |
>
> ⚠️ **关掉 flash**：float bias 需要物化 N×N。`patch=16` 可接受
> （K=1008，bf16 约 24 MB/层）；**`patch=8` 直接出局**（K=8064）。
>
> ### A/B 怎么跑
>
> ```bash
> # 基线（b=0）
> python src/train.py --config configs/lumiere.yaml \
>   --override "width=256,heads=4" --out checkpoints/c_off
> # 加软先验
> python src/train.py --config configs/lumiere.yaml \
>   --override "width=256,heads=4,same_pos_bias=head" --out checkpoints/c_on
> ```
>
> 判据：`change_corr_roi`（同时看 `mean` 基线）。
> **额外可写进论文的**：训练后打印学到的 `b` ——
> 正值 ⇒ 这条关系需要显式诱导；≈0 ⇒ 模型找到了别的路；负值 ⇒ 假设错了。

### 动机

给"同位置跨时间"这对关系一个**可学的直接加分**，用几个参数替代"让模型在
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
E0 链路验证（9 套测试 + --smoke）
└─ 任一失败 → 先修，不要跑训练

A/B-1  从零训练，两条 arm（scripts/run_scratch.sh）
       d384（22.67M） vs d256（11.66M），判据 change_corr_roi
├─ d256 明显更好            → 确认过拟合，后续全用 11M 档
└─ 两者都 ≈ 0（且非 NaN）   → 注意力地板成立，进 A/B-2

A/B-2  layout A/B（scripts/run_layout_ab.sh）
       full vs factored，判据 change_corr_roi
├─ factored 明显更好        → 结构先验有效 → 再叠 C（软先验）做对照
├─ 两者都 ≈ 0               → 结构先验不够，问题在损失/数据：
│                              ① 合成预训练（抬损失地板）
│                              ② source_mode 四模式对照
│                              ③ 检查 seg 与 target 对齐（看 empty_roi 比例）
└─ factored 更差            → 400 样本撑不住 +24~27% 参数
                                → 回到 d256 + C 的软先验

A/B-3  预训练（init_from=<voldit>）
├─ 明显更好 → 可以正当说"ICC + 预训练 3D DiT 底座"
└─ 无差别   → 17M 肺 CT DiT 提供不了 in-context 能力
              → 定位改为 token-level conditioning
```

**每一档都能单独写进论文**：A/B-2 回答"硬结构先验值不值"，
A/B-3 回答"预训练底座有没有用"——两个都是审稿人会问的问题。

---

## 7. 服务器命令速查

```bash
cd ~/llc/WM_ICC
export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
export CUDA_VISIBLE_DEVICES=0
export PYTHONIOENCODING=utf-8

tmux new -s icc

# 九套自测
for t in test_pipeline test_review_fixes test_pretrained test_factored \
         test_baselines test_pairs test_fixes test_attention test_icc_flow; do
  python "src/tests/$t.py" || { echo "FAILED: $t"; break; }
done

# A/B-1：从零训练，d384 vs d256
bash scripts/run_scratch.sh

# A/B-2：layout A/B，full vs factored
bash scripts/run_layout_ab.sh

# A/B-3：VolDiT-XS 预训练初始化
python src/train.py --config configs/lumiere.yaml \
  --override "init_from=/path/voldit_xs_luna.pth" --out checkpoints/voldit

# 单组 + 评估
python src/train.py --config configs/lumiere.yaml --out checkpoints/baseline
python src/eval.py --config configs/lumiere.yaml \
  --ckpt checkpoints/baseline/best.pt --split tst

# 阶段 1 容量搜索
bash scripts/hpo_stage1.sh 0 2>&1 | tee hpo_stage1.log

# 参数量表（含 factored 对照）
python probes/param_table.py
```

`--override` 支持 `key=value` 逗号分隔；列表用分号：`enc_channels=[32;64;128;256]`。
