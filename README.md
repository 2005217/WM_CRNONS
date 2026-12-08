# ICC-WM

**In-Context Conditional Flow Matching for longitudinal 3D glioma MRI.**

在 CRONOS（ICLR 2026）之上重做"多历史 → 一张未来图"的建模方式：

```
一个状态流动 + 全部历史进条件（ICC）+ 4D 分数 RoPE + 卷积编解码把体积压成 token
```

## 与 CRONOS 的区别（三条）

| 维度 | CRONOS | ICC-WM |
|---|---|---|
| 历史进入方式 | 堆成 T 个输入通道，**目标广播到 T 份**，推理取平均（星形拓扑）| 与状态**拼成一条 token 序列**（in-context conditioning）|
| 补帧 | 补零到 16 槽 → 取 8 个 → 不足则**重复最后一帧** | **不补帧**，变长 + `−inf` mask |
| 时间 | `week / 255` 的正弦编码 | **4D RoPE，时间轴用小数位置**（`week / dt0`）|

差别不是工程细节：CRONOS 的星形结构让 7/8 通道常是同一张图，本质上在教模型"复制输入"；
我们的实现里只有**一条**传输路径，没有可平均的东西。

## 两种注意力布局（`attn_layout`）

| | `full`（默认）| `factored`（设计 B）|
|---|---|---|
| 注意力 | 一次全局，序列 `(V+1)×144` | 时间轴 `V+1` + 空间轴 `144` 分开做 |
| 对齐先验 | 无（靠学）| **同位置跨时间是结构保证** |
| 注意力对数 | 1,016,064 | **152,208**（6.7× 少）|
| 每块参数 | 18d² | 25.1d²（+38.9%）|
| 时间轴 RoPE | 8 个频率对 | **32 个**（4×）|

```bash
bash scripts/run_layout_ab.sh        # full vs factored 的 A/B
```

## 同位置 bias（`same_pos_bias`，设计 C）

给「同位置跨时间」这对关系一个可学的加分，**只作用在历史↔历史**，
因此状态行恒为 0 —— 数学上不可能加剧恒等塌缩。

| 模式 | 参数 | 说明 |
|---|---|---|
| `none` | 0 | 默认 |
| `global` | 1 | 验证这条关系有没有用 |
| `head` | heads | 推荐 |
| `layer_head` | depth×heads | 浅层偏跨时间、深层偏空间 |

⚠️ 与 `factored` 互斥（重复先验）；⚠️ 会关掉 flash；⚠️ **必须 `depth≥2`**
（`depth=1` 时 bias 对输出可证明无影响，梯度恒为 0）。

```bash
python src/train.py --config configs/lumiere.yaml \
  --override "width=256,heads=4,same_pos_bias=head" --out checkpoints/c_on
```

## 快速开始

```bash
pip install -r requirements.txt

# 1) 自测（CPU，不需要数据）—— 十一套全过
python src/tests/test_pipeline.py       # 端到端：合成数据 → 训练 → 评估 → 基线
python src/tests/test_layout_e2e.py     # 两种布局的 train→eval 接线
python src/tests/test_factored.py       # 设计 B：等价性 / 掩码 / 因式分解语义
python src/tests/test_same_pos_bias.py  # 设计 C：掩码 / 等价性 / 梯度 / 接线
python src/tests/test_pretrained.py     # VolDiT-XS blocks 加载
python src/tests/test_review_fixes.py   # 审查回归（resume / GradScaler / grad_accum）
python src/tests/test_baselines.py      # LCI / mean / linear 边界
python src/tests/test_pairs.py          # 数据契约（collate / anchor / load_split）
python src/tests/test_fixes.py          # τ 尺度 / stochastic depth / θ / mask 校验
python src/tests/test_attention.py      # SDPA vs 手写 等价
python src/tests/test_icc_flow.py       # 源 / 损失 / 采样 / σ

# 2) 参数量表（对照 CRONOS 的 7.8M，含 factored）
python probes/param_table.py

# 3) 合成数据跑通整条链路
python src/train.py --config configs/lumiere.yaml --smoke --max-steps 20

# 4) 真数据训练（bf16 + 梯度累积 + 早停 + 按 change_corr 选点）
export DATASET_LOCATION=/path/to/data/lumiere_reg   # 含 trn/val/tst_lumiere.npy
python src/train.py --config configs/lumiere.yaml --out checkpoints/run

# 5) 测试集评估：模型 vs LCI / mean / linear 三个基线
python src/eval.py --config configs/lumiere.yaml \
  --ckpt checkpoints/run/best.pt --split tst --out eval/tst

# 6) 三组 A/B
bash scripts/run_scratch.sh          # 从零：d384 vs d256
bash scripts/run_layout_ab.sh        # 注意力布局：full vs factored
python src/train.py --config configs/lumiere.yaml \
  --override "width=256,heads=4,same_pos_bias=head" --out checkpoints/c_on
python src/train.py --config configs/lumiere.yaml \
  --override "init_from=/path/voldit_xs_luna.pth" --out checkpoints/voldit

# 7) 超参搜索阶段 1（6 组容量）
bash scripts/hpo_stage1.sh 0
```

`eval.py` 输出一张对照表：

```
| method | nrmse(full) | nrmse(ROI) | change_corr(full) | change_corr(ROI) | win_rate |
| model  | ...         | ...        | ...               | ...              | ...      |
| lci    | ...         | ...        | 0.0000            | 0.0000           | 0.000    |
| mean   | ...         | ...        | ...               | ...              | ...      |
| linear | ...         | ...        | ...               | ...              | ...      |
```

外加 `Δτ-response`（固定历史只改查询时间）的位移曲线与单调性。

## 目录

```
configs/            训练配置
docs/
  DESIGN.md         架构与超参取值理由（每条带出处）
  EXPERIMENT_PLAN.md 实验阶梯 + 设计 B（已实现）/ C（未实现）
  PRETRAINED_WANTED.md 预训练权重选型规格 + VolDiT 实测结论
  HPO_PLAN.md       超参搜索计划
probes/
  param_table.py    各配置的参数量 / token 数 / 注意力对数（全/因式分解）
scripts/
  hpo_stage1.sh     阶段 1 容量搜索（fail-fast）
  run_scratch.sh    从零训练对照（d384 vs d256）
  run_layout_ab.sh  layout A/B（full vs factored）
  compare_arms.py   多个 summary.json 拼成一张对照表
src/
  data_loaders/
    lumiere_pairs.py    变长历史 + 真实周数 + all-pairs + e(dt) 表
  methods/
    icc_flow.py         源构造 + ICC + ODE + 掩码损失 + hinge/seg
    fm_utils/
      dit3d.py          卷积编解码 + DiTBlock / FactoredDiTBlock
      rope.py           4D 分数 RoPE + apply_rope_nd（按轴分块）
  utils/
    baselines.py        LCI / mean / linear 三个基线
    metrics.py          change-correlation / win-rate / Δτ-response
    pretrained.py       VolDiT-XS blocks 加载器
    ema.py
  train.py             训练（bf16 / 梯度累积 / resume / 早停 / init_from）
  eval.py              测试集评估 + 基线对照 + Δτ 扫描
  tests/
    test_pipeline.py      端到端（含 eval.py）
    test_layout_e2e.py    两种布局的 train→eval 接线
    test_factored.py      设计 B：等价性 / 掩码 / 因式分解语义
    test_same_pos_bias.py 设计 C：掩码 / 等价性 / 梯度 / 接线
    test_pretrained.py    VolDiT-XS blocks 加载
    test_review_fixes.py  独立审查回归
    test_baselines.py     LCI / mean / linear 边界
    test_pairs.py         数据契约
    test_fixes.py         审计修复回归
    test_attention.py     SDPA vs 手写
    test_icc_flow.py      流方法
```

## 关键设计（详见 `docs/DESIGN.md`）

- **patch 16³ → 144 token/卷**：BioFlow 在 LUMIERE 上就是这个配置；4³ 会炸（64k token），8³ 过拟合风险高。
- **depth 6 / width 384 / head_dim 64**：DiT-S 与 VolDiT-XS 的规模；`D_crit ≈ W^0.44 ≈ 11.5`，6–8 远低于临界。
- **源 = 间隔加权平均**（BioFlow Eq.4），而不是最后一帧：加权平均**打破"复制最后一帧"的捷径**。
- **不用 L1**：编辑起点 + 逐体素 L1 的精确最优解是 `v≡0`。
- **不用 NRMSE 选点**：恒等预测器在 NRMSE 上得分很好；用 **change-correlation** 选。
- **默认 full 布局**：factored（设计 B）参数 +24~27%，只在确认"注意力地板"是瓶颈后再开。

## 指标

| 指标 | 恒等预测器 | 用途 |
|---|---|---|
| `change_corr` | **0** | 主判据 |
| `win_rate` | 0（严格 beats-floor，平局算输）| 赢过 LCI 的比例 |
| `nrmse` | 低 | 仅对照 |
| `Δτ-response` | 平坦 | 检测是否学到变化 |

## 参考

CRONOS (arXiv:2512.16577) · BioFlow (NeurIPS 2026 WS) · IMMFM (AISTATS 2026) ·
DiT (arXiv:2212.09748) · VolDiT (arXiv:2603.25181) · The Depth Delusion (arXiv:2601.20994) ·
VideoCanvas (arXiv:2510.08555) · I2SB identity shortcut (MICCAI 2026 DGM4MICCAI)
