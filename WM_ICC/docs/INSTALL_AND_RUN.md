# 安装与运行说明

适用提交：`main` 分支，`4a2003a` 及以后。
本文件随仓库一起维护；`docs/CURRENT_STATUS.md` 记录最新的实测结果。

---

## 1. 仓库结构

```
WM_ICC/
├── README.md                  项目总览 + 与 CRONOS 的三条区别
├── requirements.txt
├── configs/lumiere.yaml       LUMIERE 的全部超参（唯一配置文件）
├── src/
│   ├── train.py               训练循环（EMA / 早停 / 进度条 / 断点续训）
│   ├── eval.py                评估（三个基线 + source 参考线 + PSNR/SSIM + PNG 导出）
│   ├── methods/
│   │   ├── icc_flow.py        起点构造 / 三项损失 / 采样积分
│   │   └── fm_utils/
│   │       ├── dit3d.py       ConvStem / DiTBlock / FactoredDiTBlock / ConvHead
│   │       └── rope.py        4D 分数 RoPE
│   ├── data_loaders/          npy 读取 / 样本对穷举 / 变长历史右补零
│   ├── utils/                 metrics / baselines / pretrained(VolDiT 加载) / ema
│   └── tests/                 12 个测试文件 + __init__.py
├── probes/                    参数量表 / 表达力上限 / 表达力 floor
├── scripts/                   批量实验脚本（A/B-1、A/B-2、HPO）
├── docs/
│   ├── DESIGN.md              设计取舍与三处退化地板
│   ├── EXPERIMENT_PLAN.md     实验阶梯与判据
│   ├── CURRENT_STATUS.md      ★ 真数据实测结果（2026-12-09）
│   ├── HPO_PLAN.md
│   ├── PRETRAINED_WANTED.md   预训练选型调研（VolDiT/BioFlow/ProgFormer/I2SB）
│   └── audit/                 5 份实现审计（backbone/data/flow/train/wiring）
└── .git/                      完整 29 个提交历史（0.7 MB）
```

`checkpoints/`、`eval/`、`logs/`、`__pycache__` 都在 `.gitignore` 里，不随仓库分发。

## 2. 包里**没有**什么

| 缺什么 | 大小 | 为什么 | 怎么补 |
|---|---|---|---|
| **LUMIERE 数据** | 2.07 GB | 不随代码分发 | 见第 4 节 |
| **预训练权重** | 380 MB | 二进制，单独传 | `weights/voldit_xs_luna.pth` + `autoencoder_epoch273.pt`，放 `<repo>/weights/` 即自动被 `utils/pretrained.py` 找到 |
| 训练产物 | — | — | 自己训 |

权重不是必需的：默认配置 `init_from: ""` 是从零训练。

## 3. 装环境

```bash
pip install -r requirements.txt
```

关键版本：**torch >= 2.6**（代码用了 `torch.amp.GradScaler` 和 `torch.load(weights_only=True)`）。
实测环境：torch 2.4.0+cu121 也能跑（测试全过），但 2.6+ 更稳。

只有重新配准数据才需要 `antspyx`、`nibabel`、`scipy`。

## 4. 数据

代码只读三个 `.npy`：

```
<DATASET_LOCATION>/
├── trn_lumiere.npy     1.36 GB
├── val_lumiere.npy      337 MB
└── tst_lumiere.npy      374 MB
```

```bash
export DATASET_LOCATION=/path/to/lumiere_reg
```

格式：`np.save(..., allow_pickle=True)` 的对象数组，每个元素是一位病人、
`{visit_key: (image(1,96,96,64) float32, seg(1,96,96,64) float32, week_float)}`。
`src/data_loaders/lumiere_pairs.py::load_split` 对 npy / 裸 pickle 都做了魔数分派。

**预处理从原始 LUMIERE 生成**（在 WM_CRONOS 仓库，不在这里）：
`tools/lumiere_register_and_convert.py`（ANTs SyN 配准到术后首访 + p1–p99 裁剪
+ min-max + 三次样条 zoom 到 96×96×64，分割用最近邻）。**不建议重跑**：ANTs 版本
差异会改变位移场，导致与已发表数字不可比。

## 5. 验证安装（必须先过）

```bash
export DATASET_LOCATION=/path/to/lumiere_reg
export PYTHONIOENCODING=utf-8

# 12 个测试文件，其中下面 4 个是纯 CPU 的
python src/tests/test_metrics_quality.py     # PSNR/SSIM/PNG，19 项
python src/tests/test_fixes.py               # 16 项
python src/tests/test_baselines.py           # 21 项
python src/tests/test_pairs.py               # 26 项

# 需要数据的（读真 npy）
python src/tests/test_pipeline.py            # 全链路：train.py -> eval.py，~5 min
python src/tests/test_layout_e2e.py          # 三种模型变体端到端，~8 min
```

## 6. 跑

```bash
# 训练（默认：patch16 / full 注意力 / 22.67M / 500 epoch）
python src/train.py --config configs/lumiere.yaml --out checkpoints/base

# 解耦注意力（28.88M，+27% 参数，注意力对数 1.02e6 -> 1.52e5）
python src/train.py --config configs/lumiere.yaml \
  --out checkpoints/factored --override "attn_layout=factored"

# patch 8（26.67M，必须同时改通道级数，否则报错）
python src/train.py --config configs/lumiere.yaml \
  --out checkpoints/p8 \
  --override "patch=8,enc_channels=[32;64;128],dec_channels=[128;64;32],attn_layout=factored"

# 评估 + 存图
python src/eval.py --config configs/lumiere.yaml \
  --ckpt checkpoints/base/best.pt --split tst \
  --out eval/base --save-images eval/base/png
```

`--override` 语法：逗号分隔；列表用分号 `[32;64;128]`。
**`eval.py` 没有 `--override`** —— 它只读 config 文件，所以训练用了 override 的模型
必须用同一份 config 评估（或另存一份 config）。

## 7. 评估输出

`eval.py` 打印一张表并写 `summary.json` + `per_case.csv`：

```
| method | nrmse(full) | nrmse(ROI) | psnr(full) | ssim(full) | change_corr(full) | change_corr(ROI) | win_rate |
```

方法行：`model` / `lci` / `mean` / `linear` / **`source`**。

**判读要点**（`docs/CURRENT_STATUS.md` 有完整数据）：

- `lci` 的 `change_corr` 恒为 **0**（定义如此），`win_rate` 也恒为 0（严格 `<`）
- **`source` 的 `change_corr_roi` = 0.2261**，这是"不训练就有"的分数 ⇒ **模型必须超过它**
- `mean` 才是真正的竞争对手（历史平均）
- `linear` 是**负对照**（排除"任务只是线性外推"）
- ROI 行为空的样本记为 `NaN` 并从均值中剔除，不会当成满分

## 8. 当前实验结果（一句话）

三轮真数据训练**全部低于 `source` 的 0.2261**（最好 0.1841），验证 `nrmse` 从 epoch 2
起完全冻结，`|pred − source|` 只完成了所需位移的 2.5%，`monotone = 0`。
**判断是 MSE 目标导致的收缩塌缩，不是结构或 token 粒度问题**（表达力 probe 显示
patch16 的上限是"比 LCI 好 21%"，而 patch8 只升到 29%）。
细节、数字来源、以及下一步依据见 `docs/CURRENT_STATUS.md`。
