# WM_CRONOS — 胶质瘤纵向世界模型（CRONOS 底座）

本仓库是 `MIC-DKFZ/Longitudinal4DMed`（CRONOS）的**修改副本**：第一笔提交是上游源码的逐字节快照，
之后所有改动都是我们自己的。见 [NOTICE](NOTICE)。

---

## 0. 一句话

用 CRONOS 做体素空间时空流匹配的底座，先在我们自己的队列（MU-Glioma-Post + LUMIERE）上把它跑通，
再在它的代码上做**单一、可证伪**的模块改动，用 `a ≡ 0` 消融逐位复现 baseline 来证明增益。

---

## 1. 为什么选 CRONOS（不是 Δ-LFM）

四条，都可以用代码或实测数字核对：

1. **显存**：CRONOS 的 `configs/lumiere.yaml` 原配置（batch 2）实测训练占用 **7.6 GB**，
   23 GB 卡用掉约 1/3（§5）。Δ-LFM 的 step1 AE 在 112³ 上光激活就 22.7 GB，
   step3 的 UNet 是 **551.9 M 参数**，光参数+梯度+AdamW 两矩就 8.4 GB，它的脚本写死 batch 8，约 30 GB。
2. **全流程成本**：CRONOS 是 1 个训练脚本 + 1 个评测脚本。
   Δ-LFM 是 5 个脚本串行，其中 step1 是 **30 epoch × 2000 step = 60,000 步、batch 1 的 AE 训练**，
   还带 patch GAN 判别器和感知损失。按天算。
3. **没有 VAE**：CRONOS 直接在体素上做流匹配，不存在 latent 空间是否对齐的问题，
   也不存在"解码"这一层。
4. **官方自带 LUMIERE 配置**：`configs/lumiere.yaml` + `src/data_loaders/lumiere_prepare.py` +
   `lumiere_loader.py` 是一整套。我们能复现它自己的设定；Δ-LFM 的公开基准是 ADNI/AIBL/OASIS，我们没有那些数据。

---

## 2. 环境

- Python >= 3.9，PyTorch >= 2.0
- 依赖：`requirements.txt`
- 只有 `model_type: cronos_flex` 才需要 `dynamic-network-architectures`

```bash
pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 3. 数据布局

CRONOS 的 LUMIERE 数据接口是 **3 个 npy 文件**，位置由环境变量 `DATASET_LOCATION` 决定：

```
$DATASET_LOCATION/
├── trn_lumiere.npy
├── val_lumiere.npy
└── tst_lumiere.npy
```

每个 npy 是用 `np.save(..., allow_pickle=True)` 存的 python list：

- 外层：按病人
- 内层：`dict { acq_index: (image, segmentation, week) }`
  - `image`        float32 `(96, 96, 64)`
  - `segmentation` float32 `(96, 96, 64)`
  - `week`         int，采集时间，单位**周**

### 生成方式

**我们不用上游的 `lumiere_prepare.py`**（它读 `images_registered/`，那份分发我们没有）。
用 `tools/lumiere_atlas_to_npy.py` 从 Figshare 原始包转：

```bash
# 体检（不转换）
python tools/lumiere_atlas_to_npy.py --src ~/llc/wmgl/data/lumiere_atlas --list

# 转换（单通道 CT1，默认 70/15/15 病人级划分）
python tools/lumiere_atlas_to_npy.py --src ~/llc/wmgl/data/lumiere_atlas \
    --out ~/llc/wmgl/data/lumiere_cronos --modality ct1

export DATASET_LOCATION=~/llc/wmgl/data/lumiere_cronos
```

源数据要哪些文件、怎么从旧机器拷过来，见 [docs/LUMIERE_COPY.md](docs/LUMIERE_COPY.md)。
产出的 npy **上游 `LumiereDataset` 直接能读**（`tools/_selftest_loader_contract.py` 钉住）。

上游自己期望的原始布局（我们不用，留作对照）：

```
lumiere/Lumiere/patients.json
lumiere/Lumiere/images_registered/<Patient-Timepoint>/<Patient-Timepoint>_0000.nii.gz
lumiere/Lumiere/segmentations_registered/<Patient-Timepoint>.nii.gz
lumiere/Lumiere/ratings.csv     # 文件在，代码没用（见 lumiere_prepare.py 注释）
```

### 三个必须先知道的设定

- **全脑重采样**到 `RESIZE_SHAPE = (96, 96, 64)`，不是病灶框。
  我们的 `data_v4crop` 是病灶中心 160³，FOV 不同，**不能直接混用**。
- **上游的划分是写死的固定数量**：`cases[:50] / [50:60] / [60:]`
  （`lumiere_prepare.py:82-84`）。我们不知道他们的病人排序，所以转换脚本用病人级 70/15/15
  （`--split cronos` 可模拟上游计数）。
- **`cronos` 只吃单通道**（`in_channels = num_context`，输入是 `T·C` 通道 → C 必须为 1）。
  四个模态要一起用必须换 `cronos_flex`，见 [docs/METHODS.md](docs/METHODS.md)。

### Loader 内部还会做两件事（`lumiere_loader.py`）

1. context 先补零/截断到 `data_time_embed_resolution = 16` 帧；
2. 再经 `process_batch_non_zero(max_images = num_context = 8)` **只保留最后 8 帧**，
   不足就用最后一帧重复填满。

另外：时间归一化是 `week / 255`（`self.max_time = 255`）；预测目标 = 最后一个时点，context = 它之前的所有时点。

> 后果：LUMIERE 每个病人平均约 3 个时点，真实 context 通常只有 2 帧，
> 剩下 6 帧是**重复填的**。这是代码现状，不是 bug 报告，但看数据时要记得。

---

## 4. 跑通

```bash
export DATASET_LOCATION=~/llc/wmgl/data/lumiere_cronos

# 训练（单通道基线）
python src/train.py --config configs/lumiere.yaml

# 四模态（需要 loader 吐 C=4，见 docs/METHODS.md）
python src/train.py --config configs/lumiere.yaml --model_type cronos_flex

# 评测
python src/eval.py --ckpts <ckpt.pt> --split test
```

不带真实数据的安装自检：

```bash
python src/train.py --dummy --device cpu --debug
```

---

## 5. 显存实测

方法：用 `torch.autograd.graph.saved_tensors_hooks` 按 storage 去重，统计反向必须保留的激活字节数
（等价于 GPU 激活占用），再加上 fp32 权重 + 梯度 + AdamW 两矩（16 B/参数）。
这是**精确计数**，不是估算；在 CPU 上就能跑，不占显卡。

配置：输入统一 `(8 帧, 96×96×64)`、`feature_size/base_channels = 32`、fp32。

| 模型 | 参数量 | B=1 | B=2 | B=4 |
|---|---|---|---|---|
| **`cronos`**（单通道，`dim=(8,96,96,64)`，`channel_mult=[1,1,2,4]`） | 7.80 M | 3.9 GB | **7.6 GB** | 15.1 GB |
| **`cronos_flex`** C=1 | 2.13 M | 13.5 GB | 26.9 GB ❌ | — |
| **`cronos_flex`** C=4 | 2.14 M | 13.5 GB | 27.0 GB ❌ | — |
| **`latent_fm`** Phase 1（AE） | 1.06 M | 0.31 GB | 0.60 GB | — |

结论：

- **`cronos`** 在 23 GB 上 `batch_size: 2` 只占约 1/3，`4` 也安全；再往上才需要混合精度。
  实际峰值还要加 CUDA context 与碎片，留 1–2 GB 余量。
- **`cronos_flex`** 参数只有 1/4，但激活是 3.5 倍 —— 它把 8 帧各跑一遍**全分辨率** UNet。
  23 GB 上**只能 batch 1**；想省就减 `num_context`。
- **`latent_fm`** 最省（0.3 GB），因为它只在 96³ 上跑一个 1 M 的 conv AE。

两个补充：

- `src/train.py` **没有 autocast**（`ConditionedUNet` 有 `use_fp16` 参数，但 `train.py` 从不传）。
  想再省一半激活，加 autocast 是小改动。
- 真正的时间开销在验证不在训练：`src/methods/cronos.py:208` 用
  `torchdiffeq.odeint(atol=1e-5, rtol=1e-5)` **自适应步长**积分，`number_evals: 10`。

服务器上复核：

```bash
python probes/vram_probe_cronos.py --device cuda    # cronos
python probes/vram_probe_flex.py                    # cronos_flex / latent_fm
```

---

## 6. Our changes（相对 upstream `856a136`）

**基线阶段 `src/`、`configs/`、`laugen/`、`assets/` 逐字节未改**（子树 tree hash 与上游相同）。

新增的文件：

| 文件 | 作用 |
|---|---|
| `NOTICE` | Apache-2.0 归属与改动声明 |
| `WMGL.md` | 本文件 |
| `docs/UPSTREAM.md` | 上游 pin、同步命令、镜像、本机网络实测 |
| `docs/GITHUB.md` | 推送到我们自己 GitHub 的步骤（已完成，留作换机器参考） |
| `docs/METHODS.md` | **上游四种方法的代码级对比**（CRONOS / CRONOSFlex / LatentFM / LAUGEN）+ 实测显存/参数 |
| `docs/LUMIERE_COPY.md` | 拷 LUMIERE 原始数据要哪些文件、命令、期望数量 |
| `docs/UPLOAD.md` | **上传过滤**：`.gitignore` + `tools/check_upload.py` + pre-commit 钩子怎么用 |
| `data/README.md` | 数据目录约定（数据不入库） |
| `tools/lumiere_atlas_to_npy.py` | LUMIERE 原始包（Figshare）→ CRONOS 的 3 个 npy，`src/` 零改动 |
| `tools/_selftest_lumiere_prepare.py` | 转换脚本自测（inspect / convert / clip / limit） |
| `tools/_selftest_loader_contract.py` | 用**上游真实的** `LumiereDataset` 验证我们产的 npy 能被读 |
| `tools/check_upload.py` | 提交前检查：数据/权重/大文件不许进仓库 |
| `.githooks/pre-commit` | 自动跑上面那个检查（`git config core.hooksPath .githooks` 启用） |
| `.gitattributes` | 行尾统一为 LF，保护"逐字节快照"这个性质 |
| `probes/vram_probe_cronos.py` | `cronos` 显存实测（GPU） |
| `probes/vram_probe_flex.py` | `cronos_flex` / `latent_fm` 显存与参数量实测 |

被改写的文件（唯一一个）：

| 文件 | 原内容 |
|---|---|
| `README.md` | 上游的项目介绍 → 换成我们自己的项目说明。原文逐字保留在 `docs/UPSTREAM_README.md` |

以后每改一处 `src/`，都在这里追加一行，并保证与 `git diff upstream/main` 一致：

```bash
git fetch upstream
git diff upstream/main --stat
```

### 远端

| remote | 地址 | 说明 |
|---|---|---|
| `origin` | https://github.com/2005217/WM_CRNONS | 我们自己的仓库（名字是 `CRNONS`，历史原因，见 docs/GITHUB.md） |
| `upstream` | https://github.com/MIC-DKFZ/Longitudinal4DMed | 只读，用来 `git diff` |
| `mirror` | https://gh-proxy.com/https://github.com/MIC-DKFZ/Longitudinal4DMed | 上游的镜像加速 |

---

## 7. 待办

1. **拷数据**（`docs/LUMIERE_COPY.md`）→ 跑 `tools/lumiere_atlas_to_npy.py --list` 确认 91 病人 / 599 时点
2. 服务器跑 `probes/vram_probe_cronos.py --device cuda`，确认 23 GB 上的实际峰值
3. 冒烟：`python src/train.py --dummy --device cpu --debug`
4. 真实数据跑通 baseline，同时记录两组数字：
   - `LCI` = 直接复制最后一帧（`methods/linear_interpolation.py` 是仓库里的一等方法，
     验证时由 `utils/validation_utils.py:43 get_last_context_image_baseline()` 自动算）
   - CRONOS 模型本身
5. 四模态：改 loader 让 `context` 变成 `(T, C, D, H, W)`，跑 `--model_type cronos_flex`（C=4，B=1）
6. MU 数据源确认：有没有裁剪前的**全脑**配准原图。没有的话第一阶段只在 LUMIERE 上做
7. 再定要加的那个模块（**一次只加一个**，用 `a ≡ 0` 消融逐位复现 baseline）

---

## 8. 读代码时发现的现状（未改）

- `src/train.py` 无 AMP。
- `src/train.py:58` `_log_image_grid` 用 `except Exception: pass` 吞掉所有异常，出图失败没有任何提示。
- `src/methods/cronos.py:105-135` 的 `batch_x['conditioning']` **永远是 `None`**（`cronos.py:150`），
  但它被一路传到 backbone（`xt = [xt, batch_x['conditioning']]` →
  `ConditionedUNet.forward(t, x)` → `super().forward(t, x[0], y=x[1])`）。
  **这是一条已经铺好、但空着的条件输入通道。**
- **`cronos_flex` 的对应位置是硬拒绝**：`per_frame_unet.py:198` 里
  `if cond is not None: raise ValueError('PerFrameUNet has no conditioning input')`。
  也就是说 flex 更灵活的是**通道和编码器**，条件输入反而更封闭。
- 推理时 `cronos.py:210` 对 8 帧输出取平均 `traj[-1].mean(dim=1)`；
  `cronos_flex` 的 `aggregate='auto'` 是"ODE 用 mean、SDE 用 last"。
- 时间条件不是标量：`cronos.py:121-122` 把 flow-time `t` 映射成**逐帧的绝对采集周次插值**，
  即 CRONOS 的 "continuous time"。副作用是 Δt 是隐式的。
- backbone 是可插拔注册表（`src/methods/fm_utils/backbones.py:112`）：
  `cond_unet / dit / convlstm / mednext`；`cronos_flex` 走另一条
  `build_frame_encoder`（`conv` / `resenc`）。
- `GradientAccumulation` 在 `step1`/`step3` 的 import 里出现过但**从未被调用**——
  上游没有实现梯度累积。
