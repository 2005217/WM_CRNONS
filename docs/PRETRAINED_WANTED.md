# 预训练权重需求规格（用于外部搜索）

> 目标一句话：
> **找一个能给我们 3D DiT 主干做初始化（或提供预训练 tokenizer）的公开权重，
> 使其能支持"多个历史体积 + 1 个状态体积"拼成一条 token 序列做 ICC。**

---

## 0. 我们的模型长什么样（判断兼容性的基准）

```
输入： 96×96×64 的 3D 体积，单通道（增强 T1），强度归一化到 [0,1]
       V 个历史体积 + 1 个待生成的状态体积，V ≤ 6

编码： ConvStem（4 层 stride-2 卷积，/16）→ 每卷 144 个 token，宽度 d=384
序列： (V+1) × 144 = 最多 1008 个 token，拼成一条扁平序列
主干： 6 个标准 DiT block
       LayerNorm(no affine) → adaLN-Zero 调制(6d) → qkv(3d²) → SDPA → proj(d²) → 残差
       LayerNorm(no affine) → adaLN-Zero 调制(6d) → MLP(4d) → 残差
位置： 4D 分数 RoPE（时间, D, H, W 四轴，时间用小数）
输出： ConvHead（4 层反卷积）→ 速度场，只解码状态那 144 个 token

参数量：22.7M 总；其中 DiT blocks = 6 × 18d² = 15.9M
```

**我们要的不是"一个能用的模型"，是"能和这个结构对接的权重"。**

---

## 1. 三种用法，优先级从高到低

### 用法 A（首选）：只借 transformer block 的权重

```
从预训练 checkpoint 里加载：blocks.{i} 的 qkv / proj / mlp / adaLN
不加载：patch embed、位置编码、final layer（我们有自己的 ConvStem + RoPE + ConvHead）
```

**准入条件：宽度 d 必须匹配（或能裁剪），block 结构必须同构。**

### 用法 B（次选）：只借 3D tokenizer（VAE / VQ-AE / MAE）

```
加载：整个 tokenizer，冻结
效果：我们的 DiT 仍然从零训，但工作在"预训练的潜空间"里
先例：I2SB 用 MAISI VAE、IMMFM 自训 AE、Δ-LFM 用 MAISI
```

**准入条件：tokenizer 能接受 96×96×64（或可重采样到它期望的网格）。**

### 用法 C（最后手段）：整体替换主干

```
放弃我们现有的 ICC3DDiT，改用它的主干，把我们的条件 token 塞进去
代价：重写管线；且 token 数/卷 会直接限制历史长度
```

---

## 2. 硬性门槛（任一不满足 → 一票否决）

| # | 要求 | 为什么 | 怎么快速判断 |
|---|---|---|---|
| **H1** | **主干是 3D Transformer，注意力作用在"全局 token 序列"上** | ICC 的定义是"条件 token 进同一条序列、用全局 self-attention"。UNet 没有序列；局部窗口/slice-wise 塞不进条件 | 看代码里 attention 的输入形状：是不是 `(B, N, d)` 且 N 覆盖整个体积 |
| **H2** | **每卷 token 数 ≤ 300（最差 ≤ 600）** | 我们的序列 =(V+1)×token/卷。token 多了，多历史就做不了（见下表） | 看 tokenizer 的下采样倍数 |
| **H3** | **宽度 d ∈ {256, 320, 384, 512}** | 我们要加载线性层权重。d 不匹配就一个参数都搬不过来 | 看 `nn.Linear` 的 out_features |
| **H4** | **每个 block 是标准 DiT block** | 需要 `qkv/proj` + `mlp` + `adaLN` 的形状与我们一致 | dump state_dict 的 (name, shape) 列表 |
| **H5** | **输入是单通道灰度 3D 体积（MRI 最佳，CT 可接受）** | 域差太大（如自然视频）会负迁移 | 看第一个 conv/patch-embed 的 in_channels |
| **H6** | **权重公开可下载，许可允许学术研究** | — | MIT / Apache-2.0 / CC-BY / CC-BY-NC（研究可）都行 |

### H2 的量化依据（为什么必须 ≤300）

| token/卷 | V=6 时序列长度 | 单层注意力矩阵（bf16, 6 头） | 可行性 |
|---|---|---|---|
| **144**（我们） | 1,008 | **12 MB** | ✅ 轻松 |
| 300 | 2,100 | 53 MB | ✅ 可以 |
| 600 | 4,200 | 213 MB | ⚠️ 勉强，且 V 要减到 3–4 |
| **1200** | **8,400** | **2.26 GB** | ❌ 只能 V=1–2，多历史没了 |

---

## 3. 加分项（不是必需，但会显著提高价值）

| # | 加分 | 为什么 |
|---|---|---|
| **S1** | 训练在 **脑 MRI** 上 | 域匹配 |
| **S2** | 训练数据里**含胶质瘤 / 肿瘤** | 我们预测的是肿瘤进展 |
| **S3** | 有**纵向 / 多时间点**训练 | 直接对上我们的任务 |
| **S4** | 用 **adaLN-Zero** 做条件注入 | 和我们完全一致 |
| **S5** | 位置编码是 **3D/4D RoPE** | 可以直接沿用；若是 sincos 也可换 |
| **S6** | 无 gate 或 auto-gate | 不阻塞进度 |
| **S7** | 参数量 5–50M | 和我们的 7.8M 基线可比 |

---

## 4. 已知候选的判决（**别重复找这几个**）

| 模型 | 判决 | 原因 |
|---|---|---|
| **VolDiT-XS**（`AICM-HD/voldit`）| ⭐ **唯一可能满足 H3**：d=384、6 层、adaLN-Zero、17.2M | 但训练于**肺 CT**（H5 勉强）；**许可证待确认** |
| **BrainG3N**（`gevaertlab/braing3n`）| ❌ 结构对但尺寸不对 | d=**1152**（H3 否决）、**1200 token/卷**（H2 否决）、manual gate + CC-BY-NC。它的纵向变体也只有 1 个历史 |
| **WaveDiT**（`danesed/WaveDiT`）| ❌ H1 否决 | slice-wise + Haar 小波 + 邻域分解注意力，不是全局 token 序列 |
| **MedForj** | ❌ H1 否决 | MONAI `DiffusionModelUNet`，是 UNet |
| **Δ-LFM**（本地有代码）| ❌ H1 否决 | UNet(256,512,768)，虽然用 MAISI 潜空间 |
| **MONAI brain/brats LDM** | ❌ H1 否决 | 都是 UNet；只提供 tokenizer（用法 B） |
| **I2SB 的 3D DiT** | ❌ 无权重 | 论文写了 12 层/768 宽/3D DiT，但没放权重 |
| **DiT-3D** | ⚠️ 需确认 | 是 3D 形状生成（点云体素化），可能是 64³ 单通道，d 需查 |
| **Alcmaeon** | ⚠️ watchlist | 论文称发表时发布 `ece7048/Alcmaeon`，GitHub/HF 目前 404 |
| **brainmri-vit-vae3d** | ⚠️ 只放 tokenizer | ViT-VAE 500M/250M，8³ patch、16 通道 latent、BrainTumor-256K 训练。**DiT 权重未发布**，且 gated |

---

## 5. 搜索建议

### 关键词

```
"3D diffusion transformer" (medical | MRI | brain) checkpoint
"DiT" OR "diffusion transformer" 3D volumetric weights
"latent diffusion transformer" brain MRI pretrained
"flow matching transformer" 3D medical
"3D DiT" glioma / BraTS / LUMIERE
site:huggingface.co 3D DiT brain
```

### 平台

- **HuggingFace**：按 `pipeline_tag=unconditional-image-generation` + `3d` + `medical` 筛
- **MONAI Model Zoo**：`project-monai.github.io/model-zoo.html`（多数是 UNet，但值得扫）
- **PapersWithCode**：找 "3D medical generation" 的 code 链接
- **arXiv 最近 12 个月**：`2603.*` ~ `2612.*`，grep "Diffusion Transformer" + "3D"
- **GitHub**：搜 `DiT 3D medical`、`diffusion transformer volumetric`

### 特别值得查的方向

1. **视频 DiT 改造成 3D**：CogVideoX / Latte / Wan2.1 的 DiT 都是 `(T,H,W)` 三轴，**把 T 当成 D 就是 3D 体积 DiT**。缺点是 width 大（768–1536），但可以看有没有 **T2I 小模型版**（如 PixArt-S 的 384 宽版本）
2. **3D 形状生成的 DiT**（DiT-3D、Hunyuan3D-DiT）：体素化的 3D 形状，单通道 64³，宽度可能有小的
3. **医学 3D 的 rectified flow / flow matching transformer**（近两年很多）

---

## 6. 找到一个候选后，请回报这些字段

```
1. 名称 / 论文 / arXiv 号
2. 权重地址（HF repo 或直链）+ 文件总大小
3. gated? 自动还是人工？许可？
4. 主干类型：DiT / UNet / 其他
5. 训练域：脑 MRI / 其他 MRI / CT / 自然图像
6. tokenizer：有吗？是什么类型？下采样倍数？
7. 每卷 token 数（如果能从代码算出来）
8. 宽度 d、层数 L、头数、MLP 比例
9. 条件注入方式（adaLN / cross-attn / concat）
10. state_dict 的 (name, shape) 前 20 条  ← 最关键
```

**第 10 条最有价值**——有了它我 1 分钟就能判断兼容性。

---

## 7. 一个 30 行的自检脚本（可以交给对方跑）

```python
# python inspect_ckpt.py path/to/model.pt
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
sd = ck.get('state_dict', ck.get('model', ck))
sd = {k: v for k, v in sd.items() if hasattr(v, 'shape')}
print(f'tensors: {len(sd)}')
for k, v in list(sd.items())[:60]:
    print(f'  {k:<60} {tuple(v.shape)}')
print('\n--- 推断 ---')
for k, v in sd.items():
    if v.ndim == 2 and v.shape[0] == v.shape[1]:
        d = v.shape[0]
        print(f'  可能是宽度 d={d}  (来自 {k})')
        break
blocks = {k.split('.')[1] for k in sd if k.startswith('blocks.')}
print(f'  block 数量 ≈ {len(blocks)}')
```

**判断标准**：

- 看有没有 `blocks.{i}.attn.qkv.weight` 或 `blocks.{i}.attn.to_q.weight` 之类
- 看那个 `d` 是不是 256/320/384/512
- 看 `mlp` 的中间维是不是 `4d`

---

## 8. 如果实在找不到：Plan B

**退路是明确的，不会卡死：**

| 退路 | 内容 | 依据 |
|---|---|---|
| **B1** | 用 I2SB 的**合成数据预训练**代替权重预训练 | I2SB 的核心增益就来自这个（合成 200k 步 + 反恒等 10k 步），不是来自权重 |
| **B2** | 只借 **MAISI VAE**（我们本地已有，逐位等于 `nvidia/NV-Generate-CT/models/autoencoder_v1.pt`）换潜空间 | I2SB / Δ-LFM / MedForj 三篇都用它 |
| **B3** | 改定位为 **token-level conditioning**（不叫 ICC） | 工程优势（变长、零参数、无补帧）本身成立 |

**所以"找不到完美权重"不会导致项目做不下去，只是少了一个卖点。**

---

*本规格书基于 WM_ICC 当前实现（`ICC3DDiT`：patch=16, d=384, L=6, heads=6, adaLN-Zero, 4D RoPE）。*
