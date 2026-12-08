# 超参搜索计划（架构固定）

架构（卷积编码器 / ICC 序列 / DiT 块 / 卷积解码器）已固定，本文档只安排**参数搜索**。

---

## 1. 需要搜的只有 6 个开关

| # | 开关 | 候选 | 阶段 |
|---|---|---|---|
| 1 | `depth` L | 4 / 6 / 8 | 1 |
| 2 | `width` d | 256 / 384 | 1 |
| 3 | `patch` | 16 / 8 | 2 |
| 4 | `drop_path` | 0 / 0.1 / 0.2 | 3 |
| 5 | `sigma_max` | 0 / 0.1 / 0.3 | 4 |
| 6 | `identity_hinge_w` / `seg_aux_w` | 0 / 0.1 | 4 |

**不搜**（照抄前沿，见 `docs/DESIGN.md` §3.1）：
`head_dim=64`、`mlp_ratio=4`、`adaLN-Zero`、`rope_theta=10000`、`mlp` 结构、归一化类型。

**不搜**（数据量不足，搜了只是噪声）：
`lr`（先固定 1e-4）、`batch_size`、`weight_decay`、优化器。

---

## 2. 阶段顺序与理由

```
阶段 1 容量 (L × d)            先定骨架大小
阶段 2 token 数 (patch)        与容量强耦合，必须在容量之后
阶段 3 正则 (drop_path)        在最优容量上收紧
阶段 4 流/损失 (sigma/hinge/seg)  乘性因子，最后调
阶段 5 最终训练 (500 ep × 3 seeds)
```

先容量后损失的理由：结构不对时调损失，会把随机波动当成信号。

---

## 3. 各阶段配置

### 阶段 1：容量（6 次）

固定：`patch=16`、`drop_path=0.1`、`sigma_max=0`、`source_mode=weighted`、无 aux 损失。

| # | L | d | heads | DiT 参数 | 总参数（估）|
|---|---|---|---|---|---|
| 1 | 4 | 256 | 4 | 4.7M | ~12M |
| 2 | 6 | 256 | 4 | 7.1M | ~14M |
| 3 | 8 | 256 | 4 | 9.4M | ~17M |
| 4 | 4 | 384 | 6 | 10.6M | ~18M |
| 5 | 6 | 384 | 6 | 15.9M | ~23M |
| 6 | 8 | 384 | 6 | 21.2M | ~28M |

> 实际总参数请用 `python probes/param_table.py` 打印（含编解码器）。

### 阶段 2：token 数（2 次）

在阶段 1 最优配置上：`patch ∈ {16, 8}`。

### 阶段 3：正则（3 次）

`drop_path ∈ {0, 0.1, 0.2}`。

### 阶段 4：流与损失（6 次）

| # | sigma_max | source | hinge_w | seg_w | 目的 |
|---|---|---|---|---|---|
| a | 0 | last | 0 | 0 | 恒等基线（对照）|
| b | 0 | weighted | 0 | 0 | 源的作用 |
| c | 0.3 | weighted | 0 | 0 | 随机插值 |
| **d** | 0 | weighted | **0.1** | **0** | **identity hinge（先跑这个）** |
| e | 0 | weighted | 0 | 0.1 | 分割辅助 |
| f | 0 | weighted | 0.1 | 0.1 | 合并 |

> **第一轮只开 hinge**（d）：三个反恒等损失里它最便宜（只需一张 `e(dt)` 标量表，
> 不加网络、不解码），而且直接对准"预测方向对但幅度偏保守"这个测到的症状。
> `seg_w` 保留实现但默认关闭，以后打开只需改配置。
>
> ⚠️ I2SB 论文**没有逐项消融**这三个损失（Table 2 只有"三个全加 vs 全不加"），
> 所以"hinge 是关键的那个"是**我们的假设**，需要自己验证——这正是 d/e/f 三组的意义。
>
> `e(dt)` 由 `build_e_table()` 在训练集上按 Δt 分桶取中位位移幅度得到。
> 位移必须相对**最后一次观测**（LCI anchor）计算，与 `e(dt)` 同口径；
> 相对加权平均源算会系统偏小，hinge 几乎不激活。

### 阶段 5：最终

最优配置 × 500 epoch × 3 seeds，报 `mean ± std`。

---

## 4. 判据

| 指标 | 方向 | 说明 |
|---|---|---|
| **`change_corr_roi`** | ↑ | **主判据**。恒等预测器 = 0 |
| `win_rate` | ↑ | 严格 beats-floor 口径，恒等预测器 = 0 |
| `nrmse_roi` vs `nrmse_anchor_roi` | ↓ | 只作对照，**不作选择依据** |
| `Δτ-response` 单调性 | →1 | 固定历史只改 query 时间；恒等预测器 = 0 |

**验证必须用整个 val split**（`val_batches: 0`）。
`val_batches=8` 时，因为 val loader 按病人排序且不 shuffle，2×8=16 个 pair
实际只来自约 4 个病人，主判据的有效独立样本 ≈ 病人数，再叠加"取最好 epoch"
就等于在噪声里挑尖峰。

**选点还要求 `change_corr` 有限**：全 val 都没有 ROI（或修复后全是 NaN）时
不会写 `best.pt`，进程以非零码退出并明确报错。

---

## 5. 时间预算

按 400 个训练对、每 epoch 约 45–60 s 估算：

| 阶段 | 运行数 | epoch | 小计 |
|---|---|---|---|
| 1 | 6 | 60 | ~5.5 h |
| 2 | 2 | 60 | ~2.5 h |
| 3 | 3 | 60 | ~3 h |
| 4 | 6 | 100 | ~9 h |
| 5 | 3 | 500 | ~22 h |
| **合计** | 20 | | **~42 GPU·h**（双卡 ≈ 21 h）|

---

## 6. 阶段性决策规则

| 阶段 1 结果 | 下一步 |
|---|---|
| `change_corr` 明显 > 0（>0.2）| 继续 2→5 |
| 全在 0 附近 | **跳过 2、3，直接阶段 4**（问题在损失/监督，不在容量）|
| 大模型更差 | 过拟合 → 加 `drop_path`，减 L |

| 阶段 4 结果 | 结论 |
|---|---|
| `sigma>0` 明显更好 | 随机插值有效 |
| `hinge` 明显更好 | 保守偏差是主因 |
| 都不变 | 瓶颈在数据/任务，需要重新审视 |

---

## 7. 运行方式

```bash
export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg

# 阶段 1 六组
bash scripts/hpo_stage1.sh

# 或单组
python src/train.py --config configs/lumiere.yaml \
  --out checkpoints/stage1_L6_d384 \
  --override depth=6 width=384
```

`--override` 由 `src/train.py` 支持（`key=value`，逗号分隔）。
