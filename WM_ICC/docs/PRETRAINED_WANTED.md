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

## 2. 硬性门槛（按用法分开判）

> **重要更正（2026-12-08）**：H2 / H5 只在用法 **B/C** 下成立。
> 用法 A 只加载 `blocks.*`，**不加载** `pos_embed` / `x_embedder` / tokenizer，
> 所以候选自己的 token 数、输入通道数、域**都不影响** A。
> 之前把"H2/H5 任一不满足即否决"套到 A 上，会把唯一可用的 VolDiT-XS 误杀。

### 用法 A 的准入（只借 transformer blocks）——只有三条

| # | 要求 | 为什么 | 怎么快速判断 |
|---|---|---|---|
| **A1** | **宽度 d 匹配**（{256, 320, 384, 512}） | 线性层形状必须一致，否则一个参数都搬不过来 | `nn.Linear` 的 out_features |
| **A2** | **block 同构**：`qkv` / `proj` / `mlp.fc1` / `mlp.fc2` / `adaLN_modulation[-1]` 的形状与我们一致，**且 qkv 的 bias 有无要一致** | 形状差一个就整块作废 | dump state_dict 的 (name, shape) |
| **A3** | **权重公开可下载，许可允许学术研究** | — | Apache-2.0 / MIT / CC-BY / CC-BY-NC（研究可）都行 |

**A 不需要满足的**：token 数、输入通道、训练域、位置编码类型、条件类型。

**A2 的补充说明（激活函数）**：形状一致但 GELU 变体不同（`GELU()` exact vs
`GELU(approximate='tanh')`）严格说不同构，但**实测影响 3.2e-5 相对量**
（我们的 `Mlp` 用 tanh 近似，VolDiT 用 exact）。比下面测到的 RoPE 扰动
（1.83e-1）小 **5709 倍** → **不值得为了它改架构**，记一笔即可。

### 用法 B/C 的额外门槛

| # | 要求 | 为什么 | 量化依据 |
|---|---|---|---|
| **B1** | **下采样因子**（tokenizer × patch）要能落到 ≤300 token/卷 | 序列 =(V+1)×token/卷 | 见下表 |
| **B2** | **tokenizer 能吃 96×96×64（或可重采样）** | 我们的输入形状 | — |
| **B3** | **单通道灰度 3D 体积（MRI 最佳）** | 域差太大（如自然视频、3 通道形状体素）会负迁移 | — |

### B1 的正确算法（**重要更正 2026-12-08 第二轮**）

> **token 数必须按我们自己的 96×96×64 算，不能按候选的原生分辨率算。**
> 下采样因子是**架构属性**，与训练分辨率无关。

```
token/卷 = (96 / f)^3 方向  =  (96/(f·p)) × (96/(f·p)) × (64/(f·p))
          其中 f = tokenizer 下采样倍数，p = DiT patch

例：f=8（VQGAN/VAE 8×），p=2  →  96/16 × 96/16 × 64/16 = 6×6×4 = 144
     f=16（MAE patch 16），p=1 →  96/16 × 96/16 × 64/16 = 6×6×4 = 144
```

**按这个算法重算后，之前被 H2 否掉的几个候选全部落到 144 token/卷：**

| 候选 | 原生 token/卷 | **96×96×64 下** | 有效下采样 |
|---|---|---|---|
| VolDiT | 16,384 | **144** | 8×(VQGAN) × 2(p) = 16× |
| CONFLUX | 2,002 | **144** | 8×(VAE) × 2(p) = 16× |
| BrainG3N | 1,200 | **144** | 16×(MAE) × 1 = 16× |
| DiT-3D-S | 512 | **144** | 16× × 1 = 16× |
| PRDiT-B/12/4 | 32,768 | **320** | 12(p) ≈ 12× |

**144 是算术值（卷积/patch 几何上成立），但这是"能装进去"，不是"能用"——见 §10。**

### ⚠️ B1 通过 ≠ C 可行：物理尺度失配（这条最关键）

同样的 16× 下采样，在**不同原生分辨率**下覆盖的**物理尺寸**完全不同：

| | 原生分辨率 / 间距 | 每个 token 覆盖的物理尺寸 |
|---|---|---|
| **VolDiT**（LUNA16）| 512×512×256 @ ~0.7mm | 16×0.7 ≈ **11 mm** |
| **BrainG3N** | 160×192×160 @ 1mm | 16×1 ≈ **16 mm** |
| **我们**（LUMIERE 96×96×64，源自 182×218×182 atlas）| 间距 ≈ 1.9×2.3×2.8mm | **30×36×45 mm** |

**我们的 token 覆盖的物理范围是它们的 3–4 倍。**

后果：
- 它们的 tokenizer/MAE 在 11–16mm 的尺度上学的特征；喂 30–45mm 的 token 是**分布外**。
- 一个 5cm 的肿瘤，在我们的网格里只跨 **1–2 个 token**；在它们的网格里跨 **4–5 个**。
- 所以「微调 tokenizer」不只是域适配（强度分布），还要**适配尺度** —— 这比"换个数据集微调"难得多。

**结论：token 数对齐是必要条件，远不是充分条件。**

### B1 的量化依据（为什么必须 ≤300）

| token/卷 | V=6 时序列长度 | 单层注意力矩阵（bf16, 6 头） | 可行性 |
|---|---|---|---|
| **144**（我们） | 1,008 | **12 MB** | ✅ 轻松 |
| 300 | 2,100 | 53 MB | ✅ 可以 |
| 600 | 4,200 | 213 MB | ⚠️ 勉强，且 V 要减到 3–4 |
| **1200**（BrainG3N 原生） | **8,400** | **2.26 GB** | ❌ 只能 V=1–2 |
| **16,384**（VolDiT 原生） | 114,688 | — | ❌ 完全不可用 |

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

### 4.1 用法 A 的候选（唯一有希望的一条）

| 模型 | 判决 | 原因 |
|---|---|---|
| **⭐ VolDiT-XS**（`AICM-HD/voldit` → `voldit_xs_luna.pth`）| ✅ **唯一通过 A1+A2+A3** | d=**384**、6 层、6 头、mlp_ratio 4、adaLN-Zero、**qkv 融合且 bias=True（与我们完全一致）**；Apache-2.0；HF 不需 gate。**已实测 60 个 block 张量 0 mismatch 加载成功** |
| **DiT-3D-S/4**（arXiv 2307.01831）| ❌ A3 不满足 | d=384、L=12、标准 DiT block 结构对得上，但**权重只在 Google Drive**（本环境 DNS 污染），且是 3 通道形状体素 |
| **CardioDiT**（arXiv 2603.25194）| ❌ A1 + A3 | 4D 心脏 MRI，d=**768**，权重 "Coming soon" |
| **CONFLUX**（arXiv 2607.02998）| ❌ A1 | 胸 CT，d=**768**，L=12 |
| **PRDiT-B/12/4**（arXiv 2606.20112）| ❌ A1 + A3 | 3D CT，d=**768**，L=12，Drive 托管 |
| **TF-PRDiT**（arXiv 2606.20763）| ❌ A1 | 用 PRDiT-B 先验，d=768 |
| **MedSyn2**（arXiv 2606.00967）| ❌ A2 + A3 | 改造 DiT（cross-attn + gated attention + depth-sep conv），未放权重 |
| **Alcmaeon**（arXiv 2608.08319）| ❌ A3 | 3D-Swin-DiT（窗口注意力，A2 也不满足），GitHub/HF 仍 404 |
| PixArt-S / DiT-S | ❌ A3 | d=384 只存在于代码缩放表，**无 S 权重** |
| Latte / CogVideoX / Wan / Hunyuan3D | ❌ A1 | 视频/3D 形状 DiT，公开权重宽度 **≥1024** |
| **BrainG3N**（`gevaertlab/braing3n`）| ❌ A1 | d=**1152**（宽度不匹配）；且 1200 token/卷、manual gate、CC-BY-NC |
| **WaveDiT**（`danesed/WaveDiT`）| ❌ A2 | slice-wise + Haar 小波 + 邻域分解注意力，不是全局 token 序列 |
| **MedForj / Δ-LFM / MONAI 全系 / MedLoRD / FieldRF / 3D MedDiffusion** | ❌ A2 | 都是 UNet / BiFlowNet，没有 DiT block |
| **I2SB 的 3D DiT** | ❌ A3 | 论文写了 12 层/768 宽，但**没放权重** |
| 视频 DiT 改 3D | ❌ A1 | **已核实**：CogVideoX/Wan/Latte/Open-Sora 的公开权重没有 384/512 宽度的；Latte 还是时空分解（A2 也不满足） |

**结论：384 宽的医学 3D 全局 DiT，公开权重里只有 VolDiT 一家。**

### 4.2 用法 B 的候选（只借 tokenizer）

| 模型 | 判决 | 原因 |
|---|---|---|
| **MAISI VAE**（`nvidia/NV-Generate-CT/models/autoencoder_v1.pt`）| ✅ **本地已有**（`_weights/autoencoder_epoch273.pt`，sha256 `1f8a7a05…` 逐位相同）| I2SB / Δ-LFM / MedForj **三篇都用它**；÷4，4 通道，96×96×64 → latent (4,24,24,16) |
| MONAI brain/brats VAE | ⚠️ 可取 | 脑 MRI/脑肿瘤域，但 brats 的 NVIDIA 直链可下、brain 那个在 Google Drive 下不到 |

### 4.3 明确排除（说明理由，避免重复调研）

- **视频 DiT**：所有公开权重大于 1024 宽；且时空分解注意力不是全局 3D token 序列。
- **3D 形状 DiT**：DiT-3D 是 d=384 但权重在 Drive；Hunyuan3D/Michelangelo 宽度 ≥768。
- **医学 3D rectified flow / DiT**：CardioDiT/CONFLUX/PRDiT 全是 768 宽；MedLoRD/FieldRF/3D MedDiffusion 是 UNet。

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

---

## 9. VolDiT-XS 的实测结论（2026-12-08）

### 9.1 加载：完全通过

```
checkpoint : _ckpt/voldit_xs_luna.pth (315,278,838 B, sha256 eacfef9c…)
ckpt 总参数: 22,843,072（含 pos_embed；去掉 pos_embed 才是 17.2M）
blocks      : 6 × 2,659,968 = 15,959,808
加载结果    : 60 个 block 张量全部对上，0 shape mismatch，0 unexpected
missing     : 40（stem / head / t_embed / adaLN_out —— 预期，A 不加载）
forward     : (1,1,96,96,64) 跑通，finite
映射        : 只需一处改名 `adaLN_modulation.1 → adaLN.1`，其余同名直搬
```

**关键正面发现**：发布版 ckpt 的 attention 是 **融合 `qkv` 且 `bias=True`**
（`attn.qkv.weight (1152, 384)`），与我们 `RoPEAttention` 的实现**完全一致** ——
不需要拆分/重打包。仓库里 `src/models/attention.py` 的 `to_q/to_k/to_v`
是另一套实现，**不是发布权重用的那套**。

### 9.2 RoPE 约定冲突：实测 18.3%

VolDiT 用**加法式 3D sincos**（加到 token 上），q/k 不旋转；我们用 **4D RoPE**（旋转 q/k）。
在 block 栈输出 `z`（不是模型输出 —— 我们的 `ConvHead` 末层零初始化，`v≡0` 量不出差异）上测：

| 变体 | rel‖Δz‖ | cos(z) | 注意力 mean\|ΔA\| | 注意力 cos |
|---|---|---|---|---|
| `none`（基准，无旋转）| — | 1.0000 | — | 1.0000 |
| `time_only`（只转时间轴，16/64 维）| **11.1%** | 0.9938 | 0.23× 均值 | 0.9421 |
| `space_only`（只转空间轴，48/64 维）| **16.5%** | 0.9864 | 0.44× 均值 | 0.8326 |
| **`full_4d`（现状）** | **18.3%** | **0.9834** | **0.51× 均值** | **0.7773** |

**判读：**

- **18.3% 的 z 相对扰动、cos 0.983** → 预训练权重仍**基本有意义**（随机初始化是 100% 不同）。
  这不是"破坏"，是"初始化有代价"。
- **其中 11.1% 来自时间轴 —— 那是 VolDiT 从未见过的轴，无论如何都要从零学**，
  不算真正的"损失"。
- **可归因于空间轴失配的只有 18.3−11.1 ≈ 7.2 个百分点** → **不值得为此改架构**。
- 但**注意力矩阵 cos 只有 0.777**（mean|ΔA| 是平均元素的 0.51 倍）→ 注意力模式确实被重整了。
  这是"可以用，但别指望它保持原样"。

**结论：直接用完整 4D RoPE，不做方案 B。**

### 9.3 两个技术细节（避免踩坑）

1. **不能用"把 theta 调大"来模拟不旋转**：RoPE 的最低频率恒为 1
   （`freq_0 = 1/theta^0 = 1`，与 theta 无关），theta 只抑制高频项。
   要测"无旋转"必须**把位置置零**。
2. **不能量模型输出**：`ConvHead` 末层零初始化让初速度 `v≡0`，
   任何位置编码变体都量出 0。必须量 `blocks[-1]` 的输出。

### 9.4 GELU 变体：实测 3.2e-5，可忽略

我们的 `Mlp` 用 `GELU(approximate='tanh')`，VolDiT 用 `GELU()`（exact）。

```
max|diff| = 4.7e-04    mean|diff| = 8.0e-05
相对量    = 3.2e-05    ← 比 RoPE 的 1.83e-01 小 5709 倍
```

**不值得为它改架构。**

### 9.5 剩余未知（下一步）

形状、加载、forward、RoPE 扰动都已实测。**唯一还没验的是"预训练到底帮不帮忙"** ——
这只能靠训练 A/B：

```
A: 随机初始化，L6/d384，1008 token，b=0
B: VolDiT-XS blocks 初始化，其余相同
判据：change_corr_roi
```

---

## 10. 用法 C（整体替换主干）的判决

### 10.1 三个 C 候选（按"能否用上"排）

| 候选 | 96³ 下 token | 主干 | 权重 / 许可 | C 判决 |
|---|---|---|---|---|
| **VolDiT** | **144** | 3D DiT d=384/L=6，VQGAN 8× 8ch | Apache-2.0，无 gate，**已下载** | ⚠️ 最省事，但 VQGAN 需在 MRI 上微调 |
| **CONFLUX** | **144** | 3D DiT d=768/L=12，VAE 8× 16ch，3D 轴向 RoPE | gated auto，CC-BY-NC-SA | ⚠️ 最强（FID 32.3 vs MAISI 74.6），但非商用 + 768 宽 12 层很重 |
| **BrainG3N** | **144** | ViT-L MAE 438M + DiT d=1152 294M + CNN decoder 44M | gated **manual**，CC-BY-NC | ⚠️ domain 最贴（含胶质瘤 + 6 条件 + 纵向），但 1152 宽最重、gate 不可控 |

**物理尺度失配（§B1 末尾）对这三个全部适用** —— 它们的 tokenizer 都在
11–16mm 的有效尺度上训练，我们的 token 覆盖 30–45mm。

### 10.2 C 相对 A 的边际收益很小

| | 用法 A（只借 blocks）| 用法 C（整体替换）|
|---|---|---|
| 拿到预训练参数 | **15.96M / 22.67M = 70%** | 70% + tokenizer + decoder + pos enc |
| 需要重训的部分 | stem / head / t_embed / adaLN_out（本来就随机）| **tokenizer + decoder 也必须在我们域上重训** |
| 保留我们的设计点 | ✅ 全部（4D RoPE、ICC 变长序列、source、损失）| ❌ 需要重写，且受它们的位置编码约定约束 |
| 工程成本 | **已完成（0 mismatch）** | 重写数据管线 + 微调 tokenizer + 改条件注入 |

**关键判断：C 多拿到的那部分（tokenizer + decoder）恰恰是必须在我们域和尺度上
重训才能用的那两个组件。** 所以 C 的净收益主要是"少训一个 tokenizer"，
代价是"丢掉我们全部的设计差异点 + 大幅增加工程量"。

### 10.3 结论

**不做 C。** 路线是：

```
A（已完成）: VolDiT-XS blocks 初始化        ← 拿到 70% 预训练参数
B（可选）  : MAISI VAE 换潜空间             ← 三篇论文共用，本地已有
主体       : 保留我们自己的 ICC3DDiT + 4D RoPE + 变长序列
```

**ProgFormer 是唯一例外见 §11 —— 如果它的权重能拿到，值得重新评估。**

---

## 11. ⭐ ProgFormer：最接近我们的工作（已核实存在，无代码/权重）

**ProgFormer: Hierarchical Voxel Diffusion Transformer for Longitudinal Brain
MRI Prediction**，Ding, Qi, Zhou, Yang, Sheng, Yang（Macquarie / Sydney / UC Merced），
[arXiv:2607.27537](https://export.arxiv.org/abs/2607.27537)，2026-07-30，**CC BY 4.0**。

**为什么它比所有候选都重要：**

| 维度 | ProgFormer | 我们 |
|---|---|---|
| 空间 | **体素空间，无自编码器** | 体素空间，无自编码器 ✅ 相同 |
| 主干 | **3D DiT**，粗路径 d_c=384/L_c=8，细路径 d_f=256/L_f=4 | 3D DiT d=384/L=6 |
| 时间建模 | **空间 MHSA（卷内）+ 因果时间 MHSA（同 patch 位置跨 T+1 输入）** | 单一 4D 全局注意力（ICC 全序列）|
| 条件 | adaLN-Zero，h = E_τ(τ)+E_a(年龄)+E_c(临床协变量) | adaLN-Zero，h = E_τ(τ) |
| 位置 | **加法式 e_pos + e_age** | **4D 分数 RoPE（时间小数）** |
| 起点 | **高斯噪声** | 加权历史（可切 noise）|
| 变长历史 | **零填充到固定长度 + padding mask** | 真变长，不补帧 |
| 数据 | **ADNI / AIBL / OASIS（AD 萎缩）** | **LUMIERE（胶质瘤）** |
| 消融 | w/o Coarse 7.23 / w/o Fine 24.79 / w/o Cross-Attn | — |

### 11.1 两个必须承认的结论

**(a) 它已经把我们的「设计 B」做出来了，而且做得很完整。**
它的"因果时间 MHSA 在同一 patch 位置上跨 T+1 个输入"**就是因式分解时空注意力**，
而且**同位置是结构保证的**（同一个 patch 索引 n）——这正是我们要靠设计 C 用
bias 去"提示"的那个先验。它的消融还证明去掉粗/细路径都显著变差。

⇒ **设计 B 不再新颖。** 如果我们做 B，必须把 delta 说清楚（见下）。

**(b) 它的 ICC 序列形式和我们几乎一致。**
`X_τ = [x^(1), ..., x^(T), y_τ]` 拼成 `(T+1)` 个输入，因果掩码让状态看到全部历史、
历史看不到状态。**这正是我们的 ICC 序列公式。**

⇒ "把历史+状态拼成一条序列"这个形式**不是我们的创新点**。

### 11.2 我们相对它的真实差异（写论文时必须落在这几条）

| 差异 | 我们 | 它 | 是不是够硬 |
|---|---|---|---|
| **域** | 胶质瘤（LUMIERE，局灶性、增长快）| AD 萎缩（弥漫、缓慢）| ✅ 硬：病灶形态不同，且 LUMIERE 有分割 |
| **时间表示** | **4D 分数 RoPE**，相对时间直接进注意力；不补帧 | 加法式绝对年龄嵌入 + **零填充到固定长度** | ✅ 较硬：不规则间隔的表达更自然 |
| **历史长度** | 真变长，不加 padding | 补零 + mask（浪费 + 受最长序列约束）| ⚠️ 中：它是 mask 掉的，不是错误，只是低效 |
| **起点** | 加权历史（接近恒等）| 高斯噪声（无恒等先验）| ⚠️ 中：各有优劣 |
| **注意力** | 全局（表达力大）| 因式分解（可学性强）| ❌ **不硬**：它证明因式分解更好 |

**诚实判断：我们相对 ProgFormer 的创新点必须落在「胶质瘤 + 不规则时间 + 变长」
上，而不是「注意力怎么组织」。**

### 11.3 行动建议

1. **发邮件问代码/权重** —— 它是唯一"体素空间 + 纵向脑 MRI + 3D DiT + CC BY 4.0"
   的组合，且粗路径 d=384/L=8 可以直接做用法 A 的 donor（8 层 ≥ 我们的 6 层，
   可以取前 6 层）。通讯作者：`yuankai.qi@mq.edu.au`。
2. **在 related work 里正面引用**，并明确写出 11.2 的差异表。
3. **重新评估设计 B 的定位**：如果做 B，必须引用 ProgFormer 并说明
   "我们在变长 / 不规则时间 / 胶质瘤上做，且用 RoPE 而不是补零 + 绝对年龄"。

---

*本规格书基于 WM_ICC 当前实现（`ICC3DDiT`：patch=16, d=384, L=6, heads=6, adaLN-Zero, 4D RoPE）。*
