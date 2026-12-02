# WM_CRONOS — 胶质瘤纵向影像的时空流匹配

本仓库基于 **CRONOS**（`MIC-DKFZ/Longitudinal4DMed`，Apache-2.0）改造，目标是
**在 LUMIERE + MU-Glioma-Post 两个胶质瘤纵向队列上，用体素空间流匹配做随访预测**。

第一笔提交是上游源码的**逐字节快照**，所以：

```bash
git diff upstream/main --stat     # 只显示我们的改动
```

归属与上游 pin 见 [NOTICE](NOTICE)、[docs/UPSTREAM.md](docs/UPSTREAM.md)。

---

## 1. 为什么是 CRONOS

四条硬理由，都可以核对：

| | CRONOS | Δ-LFM（对比方案） |
|---|---|---|
| 显存（原配置） | **7.6 GB** @ batch 2（实测，见 §4） | step1 AE 在 112³ 光激活 22.7 GB；step3 UNet **551.9 M 参数**，参数+梯度+优化器就 8.4 GB，脚本写死 batch 8 |
| 全流程 | 1 个训练脚本 + 1 个评测脚本，几小时 | 5 个脚本串行，其中 step1 是 60,000 步 batch 1 的 AE 训练，按天算 |
| 要不要 VAE | **不要**，直接体素 | 要，而且它把 MAISI AE 微调过 → latent 空间和我们不是同一个 |
| 我们有的数据 | **官方带 LUMIERE 配置**（`configs/lumiere.yaml`） | 公开基准是 ADNI/AIBL/OASIS，我们一个都没有 |

---

## 2. 仓库里有四种方法（这就是上游说的"后续方法"）

`--model_type` 选，全部在 `src/methods/` 下。**代码级对比见 [docs/METHODS.md](docs/METHODS.md)**，
这里只给结论和实测数字。

| `--model_type` | 空间 | 时间怎么进网络 | 多模态 | 参数 | B=1 显存 | 我们用它吗 |
|---|---|---|---|---|---|---|
| `cronos` | 体素 | 流时间 → 插值成**逐帧绝对周次** | ✗ 单通道（时间折进通道） | 7.80 M | 3.9 GB | **✅ 第一基线** |
| `cronos_flex` | 体素 | **逐帧时间** `t_i(τ)` + 帧间时间偏置注意力 | ✅ **C 保持独立** | 2.14 M | 13.5 GB | **✅ 四模态用这个** |
| `latent_fm` | latent | 标量流时间 | ✗ | 1.06 M | 0.31 GB | ✗ 只作对照 |
| `tfm` | 体素 | 标量 | ✗ | — | — | ✗ CRONOS 的前身 |
| `deform_flow` | 体素（形变场） | — | — | — | — | ✗ |
| LAUGEN | — | — | — | — | — | 可选（数据增强库，不是模型） |

### 一句话说清三者的区别

- **CRONOS**：T 个上下文帧沿通道维拼成 `(B, T·C, D, H, W)`，**一次**前向预测所有帧的速度。
  时间不是标量，是把流时间 τ 插值成 `(1-τ)·t_i + τ·t_target` 的逐帧绝对时间。
- **CRONOSFlex**：T 轴和 C 轴**永不折叠**。每帧单独过同一个编码器，用 FiLM 按自己的 `t_i(τ)` 调制，
  帧之间只通过**时间偏置注意力**（`-α·|t_i − t_j|`）交互。所以 `C=4` 天然支持，
  还能换预训练编码器（ResEnc）。
- **LatentFM**：先训轻量 3D conv AE（1 M），再在 latent 上做流匹配；两阶段靠"平台期"自动切换。
- **LAUGEN**：把**单张**图变成一条**合成纵向序列**的增强库
  （结构生长形变 / 偏置场漂移 / 病灶内强度渐变），用来扩数据。

### 对我们的意义

**`cronos_flex` 解决了我们最大的数据问题**：`cronos` 的 `in_channels = num_context`，
且输入是 `T·C` 通道，所以 **C 只能是 1**；而我们的 MU 是 4 序列
（`t1c, t1n, t2f, t2w`）。`cronos_flex` 的 `C` 是独立轴，四个模态不用折进通道，
自带帧间时间偏置注意力，正好对上我们"必须显式知道过了多久"的诉求。

**代价是显存**：它把 T 帧各跑一遍全分辨率 UNet，激活是 CRONOS 的 3.5 倍
（参数只有 1/4）。23 GB 卡上 **只能 batch 1**，想省就减 `num_context`。

---

## 3. 跑起来

### 环境

```bash
pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`cronos_flex` 只有用 `frame_encoder: resenc`（预训练编码器）时才额外需要
`dynamic-network-architectures`。

### 数据

CRONOS 的 LUMIERE 接口是 3 个 npy：`trn_lumiere.npy` / `val_lumiere.npy` / `tst_lumiere.npy`，
位置由 `DATASET_LOCATION` 决定。

我们**不需要**上游那份 `images_registered/` 分发——手上的 Figshare 原始包
`Imaging-v202211.zip` 就够，用 `tools/lumiere_atlas_to_npy.py` 转：

```bash
python tools/lumiere_atlas_to_npy.py --src ~/llc/wmgl/data/lumiere_atlas --list   # 体检
python tools/lumiere_atlas_to_npy.py --src ~/llc/wmgl/data/lumiere_atlas \
    --out ~/llc/wmgl/data/lumiere_cronos --modality ct1
export DATASET_LOCATION=~/llc/wmgl/data/lumiere_cronos
```

产出的 npy **上游 `LumiereDataset` 能直接读**（有自测钉住：
`python tools/_selftest_loader_contract.py`）。拷数据要哪些文件的完整说明见
[docs/LUMIERE_COPY.md](docs/LUMIERE_COPY.md)。

### 训练

```bash
# 单通道基线（CRONOS，对应上游论文设置）
python src/train.py --config configs/lumiere.yaml

# 四通道（CRONOSFlex；需要 loader 吐 C=4，见 §2）
python src/train.py --config configs/lumiere.yaml --model_type cronos_flex

# 评测
python src/eval.py --ckpts <ckpt.pt> --split test
```

安装自检（不需要数据、不需要 GPU）：

```bash
python src/train.py --dummy --device cpu --debug
```

---

## 4. 显存（实测，不是估算）

方法：`torch.autograd.graph.saved_tensors_hooks` 按 storage 去重，统计反向必须保留的激活字节，
加上 fp32 权重+梯度+AdamW 两矩（16 B/参数）。CPU 上就能跑，不占显卡。
输入统一 `(8 帧, 96×96×64)`，`feature_size/base_channels = 32`。

| 模型 | 参数量 | B=1 | B=2 | B=4 | 23 GB 卡能跑 |
|---|---|---|---|---|---|
| **`cronos`**（单通道） | 7.80 M | 3.9 GB | **7.6 GB** | 15.1 GB | ✅ 到 B=4 |
| **`cronos_flex`** C=1 | 2.13 M | 13.5 GB | 26.9 GB | — | ⚠️ 只到 B=1 |
| **`cronos_flex`** C=4 | 2.14 M | 13.5 GB | 27.0 GB | — | ⚠️ 只到 B=1 |
| **`latent_fm`**（Phase 1 AE） | 1.06 M | 0.31 GB | 0.60 GB | — | ✅ 极省 |

**结论：`cronos` 原配置在 23 GB 上只用 1/3，还有余量；`cronos_flex` 参数最小但激活最大，
只能 batch 1。** 原因是 flex 把 8 帧各跑一遍全分辨率 UNet，而 CRONOS 只跑一次。

服务器上复核：

```bash
python probes/vram_probe_cronos.py --device cuda   # cronos
python probes/vram_probe_flex.py                   # cronos_flex + latent_fm
```

注意：`src/train.py` **没有 autocast**（`ConditionedUNet` 有 `use_fp16` 参数但没人传）。
真正的时间开销在验证不在训练：`methods/cronos.py:208` 用
`torchdiffeq.odeint(atol=1e-5, rtol=1e-5)` 自适应步长积分。

---

## 5. 我们对上游做了什么

基线阶段 **`src/`、`configs/`、`laugen/`、`assets/` 逐字节未改**（已验证子树 tree hash 相同）。
新增的文件：

| 文件 | 作用 |
|---|---|
| `WMGL.md` | 项目说明：选型理由、环境、数据、跑通、显存、待办 |
| `NOTICE` | Apache-2.0 归属 + 上游 pin |
| `docs/UPSTREAM.md` | 上游 pin、remote、同步流程、本机网络实测 |
| `docs/GITHUB.md` | 推送到我们 GitHub 的步骤 |
| `docs/METHODS.md` | **四种方法的代码级对比**（本文 §2 的展开） |
| `docs/LUMIERE_COPY.md` | 拷原始数据要哪些文件、命令、期望数量 |
| `data/README.md` | 数据目录约定（数据不入库） |
| `tools/lumiere_atlas_to_npy.py` | LUMIERE 原始包 → CRONOS npy |
| `probes/vram_probe_cronos.py` | `cronos` 显存实测 |
| `probes/vram_probe_flex.py` | `cronos_flex` / `latent_fm` 显存与参数量实测 |

被改写的文件（唯一一个）：

| 文件 | 原内容 |
|---|---|
| `README.md` | 上游的项目介绍 → 换成这份。原文保留在 [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md) |

以后每改一处 `src/` 都在 `WMGL.md` §6 追加一行，保证与 `git diff upstream/main` 对得上。

---

## 6. 上游引用

```bibtex
@misc{disch2025cronoscontinuoustimereconstruction,
      title={CRONOS: Continuous Time Reconstruction for 4D Medical Longitudinal Series},
      author={Nico Albert Disch and Saikat Roy and Constantin Ulrich and Yannick Kirchhoff and
              Maximilian Rokuss and Robin Peretzke and Daniel Zimmerer and Klaus Maier-Hein},
      year={2025}, eprint={2512.16577}, archivePrefix={arXiv}, primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.16577}}

@misc{disch2025temporalflowmatchinglearning,
      title={Temporal Flow Matching for Learning Spatio-Temporal Trajectories in 4D Longitudinal Medical Imaging},
      author={Nico Albert Disch and Yannick Kirchhoff and Robin Peretzke and Maximilian Rokuss and
              Saikat Roy and Constantin Ulrich and David Zimmerer and Klaus Maier-Hein},
      year={2025}, eprint={2508.21580}, archivePrefix={arXiv}, primaryClass={cs.CV},
      url={https://arxiv.org/abs/2508.21580}}
```

许可：Apache-2.0，见 [license.txt](license.txt)。
