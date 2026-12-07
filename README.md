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

## 快速开始

```bash
pip install -r requirements.txt

# 1) 自测（CPU，不需要数据）—— 七套全过
python src/tests/test_pipeline.py       # 端到端：合成数据 → 训练 → 评估 → 基线
python src/tests/test_review_fixes.py   # 审查回归（resume / GradScaler / grad_accum）
python src/tests/test_baselines.py      # LCI / mean / linear 边界
python src/tests/test_pairs.py          # 数据契约（collate / anchor / load_split）
python src/tests/test_fixes.py          # τ 尺度 / stochastic depth / θ / mask 校验
python src/tests/test_attention.py      # SDPA vs 手写 等价
python src/tests/test_icc_flow.py       # 源 / 损失 / 采样 / σ

# 2) 参数量表（对照 CRONOS 的 7.8M）
python probes/param_table.py

# 3) 合成数据跑通整条链路
python src/train.py --config configs/lumiere.yaml --smoke --max-steps 20

# 4) 真数据训练（bf16 + 梯度累积 + 早停 + 按 change_corr 选点）
export DATASET_LOCATION=/path/to/data/lumiere_reg   # 含 trn/val/tst_lumiere.npy
python src/train.py --config configs/lumiere.yaml --out checkpoints/run

# 5) 测试集评估：模型 vs LCI / mean / linear 三个基线
python src/eval.py --config configs/lumiere.yaml \
  --ckpt checkpoints/run/best.pt --split tst --out eval/tst

# 6) 超参搜索阶段 1（6 组容量）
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
  EXPERIMENT_PLAN.md 实验阶梯 + 两个暂不实现的设计（B/C）
  HPO_PLAN.md       超参搜索计划
probes/
  param_table.py    各配置的参数量 / token 数
scripts/
  hpo_stage1.sh     阶段 1 容量搜索（fail-fast）
src/
  data_loaders/
    lumiere_pairs.py    变长历史 + 真实周数 + all-pairs + e(dt) 表
  methods/
    icc_flow.py         源构造 + ICC + ODE + 掩码损失 + hinge/seg
    fm_utils/
      dit3d.py          卷积编码器 + DiT 块 + 卷积解码器
      rope.py           4D 分数 RoPE（时间/D/H/W）
  utils/
    baselines.py        LCI / mean / linear 三个基线
    metrics.py          change-correlation / win-rate / Δτ-response
    ema.py
  train.py             训练（bf16 / 梯度累积 / resume / 早停）
  eval.py              测试集评估 + 基线对照 + Δτ 扫描
  tests/
    test_pipeline.py      端到端（含 eval.py）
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
