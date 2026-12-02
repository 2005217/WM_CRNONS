# 上游的四种方法：代码级对比

上游 README 的 "Recently added" 指的是这三样（外加它自己的前身 TFM）：

| 名字 | 出处 | 代码 | 一句话 |
|---|---|---|---|
| **TFM** | CVPRW 2025 / arXiv 2508.21580 | `methods/temporal_flow_matching_method.py` | CRONOS 的前身 |
| **CRONOS** | ICLR 2026 / arXiv 2512.16577 | `methods/cronos.py` | 体素空间、连续时间、**单通道** |
| **CRONOSFlex** | 同期新增（无独立论文） | `methods/cronos_flex.py` + `fm_utils/per_frame_unet.py` | 时间轴与通道轴**分离**，支持**多模态**和**预训练编码器** |
| **LatentFM** | 移植自 SADM/MedVP | `methods/latent_fm.py` + `fm_utils/ae_net.py` | 先训轻量 AE 再在 latent 做流匹配 |
| **LAUGEN** | CVPRW 2025 Syndata4CV | `laugen/` | 不是预测模型，是**单图生成纵向序列**的增强库 |

`--model_type` 可选：`cronos | cronos_flex | tfm | latent_fm | deform_flow`。

## 0. 时间线：哪些是论文内容，哪些是后来的

用 `git log --diff-filter=A` 查上游真实历史（commit 日期，不是论文日期）：

| 时间 | 事件 |
|---|---|
| 2025-08-29 | 仓库初始提交 |
| 2025-12-08 → 12-11 | CRONOS 主体代码进来（对应 arXiv 2512.16577，2025-12） |
| 2026-01-20 | 重命名 + 加 Isles / Lumiere dataloader |
| 2026-08-21 | **LAUGEN** 进来（CVPRW 2025 那篇的代码，晚于论文） |
| 2026-09-02 | **LatentFM** 进来（移植自 SADM/MedVP，不是他们原创） |
| **2026-10-02** | **CRONOSFlex** 进来（`a288432 added CRONOSFlex`，8 分钟后 `856a136` 更新 README 把它列进 "Recently added"） |

**结论：CRONOSFlex 是后续工作，不是同期工作。**

- CRONOS 论文（ICLR 2026，arXiv 2512.16577）2025-12 就挂出来了；
- CRONOSFlex 是 **2026-10-02** 才加进仓库的，比论文晚约 10 个月；
- 它**没有独立论文**，也没有出现在 CRONOS 的 arXiv 版本里 —— 纯代码层面的工程扩展。
- 同理，LAUGEN 和 LatentFM 也都是"仓库后来收纳的东西"，不是 CRONOS 的一部分。

所以引用口径要分开：用 CRONOS 引 CRONOS；用 CRONOSFlex 只能引仓库本身（或 CRONOS 那篇的
code release），**不能声称它是论文方法**。

---

## 1. CRONOS（`methods/cronos.py`，230 行）

### 数据流

```
batch['context']  (B, N, 1, D, H, W)   ← N = 该病人所有历史时点
        │
        ├─ process_batch_non_zero(max_images=num_context=8)   只留最后 8 帧，不足用最后一帧填满
        ▼
   context (B, 8, 1, D, H, W)          target 复制 8 份 → (B, 8, 1, D, H, W)
        │
        ├─ torchcfm.ExactOptimalTransportConditionalFlowMatcher(sigma=0.01)
        ▼
   X0 = context,  X1 = target×8,  x_t = (1-t)·X0 + t·X1,  u_t = X1 - X0
        │
        ├─ xt.reshape(B, 8, D, H, W)        ← 时间折进通道！这就是 C 必须是 1 的原因
        ▼
   ConditionedUNet(t, [x_t, None])  →  v_t (B, 8, D, H, W)
        ▼
   loss = MSE(v_t, u_t)     (+ 可选 lambda_roi_seg × 病灶区 MSE，默认 0)
```

### 时间怎么进网络（关键）

不是标量。`cronos.py:121-122`：

```python
target_time = time_points[:, -1]
t = (1 - t) * time_points[:, :-1] + t * target_time.view(-1, 1)   # (B, T)
```

流时间 `t∈[0,1]` 被**插值成每一帧的绝对采集周次**，然后 `timestep_embedding` 逐帧嵌入。
所以"过了多久"是**隐式**的——网络要自己从两帧的时间差推 `Δt`。

### 推理

`cronos.py:208-210`：

```python
traj = odeint(u_net_wrapper, context.squeeze(2), t_span,
              t_span=linspace(0,1,number_evals), atol=1e-5, rtol=1e-5)   # 自适应步长
val_res = traj[-1].mean(dim=1)     # 8 帧输出取平均
```

### 我们的结论

- **✅ 作第一基线。** 单通道、论文设置、显存最省。
- baseline 是代码里自带的一等公民：`utils/validation_utils.py:43 get_last_context_image_baseline()`
  = **直接复制最后一帧**（LCI）。"有没有提升"不需要自己编对照。
- **限制**：`in_channels = num_context`，且 `xt` 是 `T*C` 通道。所以 **C 只能是 1**。
  想多模态必须换 `cronos_flex` 或改代码。

---

## 2. CRONOSFlex（`methods/cronos_flex.py`，121 行 + `per_frame_unet.py`，219 行）

### 和 CRONOS 的唯一区别，也是最重要的区别

```python
# cronos.py:126
xt = xt.reshape(B, T * C, D, H, W)       # 时间折进通道

# cronos_flex.py:87
tau, xt, ut = self.fm.sample_location_and_conditional_flow(context, target)
#                ↑ context 保持 (B, T, C, D, H, W)，T 和 C 都不折叠
```

### PerFrameUNet 干的事

- **每帧独立过同一个编码器**：`z.reshape(B*T, C, *spatial)` → 编码
- **逐帧 FiLM**：每帧用自己的 `t_i(τ)` 嵌入做 scale/shift（零初始化 → 开局为恒等）
- **帧间只通过时间偏置注意力**交互：
  `logits = q·kᵀ/√d − softplus(α)·|t_i − t_j|`，只在 **最深一层**（`attn_deepest`）加，
  输出投影**零初始化**；padding 帧被 mask 成 `-inf`
- **输出层零初始化** → 训练第 0 步速度场恒为 0，所以预测 = 上下文本身

代码里可切换的部件：

| 参数 | 取值 | 含义 |
|---|---|---|
| `frame_encoder` | `conv` / `resenc` | `resenc` 用预训练 ResEnc（需要 `dynamic-network-architectures` + ckpt） |
| `cross_frame` | `none` / `attn_deepest` / `attn_all` | 帧间注意力加在哪几层 |
| `aggregate` | `auto` / `mean` / `last` | 输出怎么聚合（`auto` = ODE 用 mean、SDE 用 last，和 CRONOS 对齐） |
| `freeze_frame_encoder` + `encoder_lr_scale` | — | 预训练编码器冻结或降 lr（`train.py:62 build_param_groups`） |

### 我们的结论

- **✅ 这是四通道的正确入口。** `C=4` 直接可用，帧间时间偏置注意力正好是我们
  "必须显式知道过了多久"的诉求。
- **⚠️ 显存代价大**：它把 T 帧各跑一遍**全分辨率** UNet。实测（`probes/vram_probe_flex.py`）：

| 配置 | 参数 | 反向激活 | 合计 | 23 GB |
|---|---|---|---|---|
| CRONOS, B=2 | 7.80 M | 7.52 GB | **7.6 GB** | ✅ |
| CRONOSFlex C=1, B=1 | 2.13 M | 13.44 GB | **13.5 GB** | ✅ |
| CRONOSFlex C=1, B=2 | 2.13 M | 26.87 GB | **26.9 GB** | ❌ |
| CRONOSFlex C=4, B=1 | 2.14 M | 13.49 GB | **13.5 GB** | ✅ |
| CRONOSFlex C=4, B=2 | 2.14 M | 26.98 GB | **27.0 GB** | ❌ |

**参数只有 CRONOS 的 27%（2.14 M vs 7.80 M），激活却是 3.5 倍**——因为它跑 8 次全分辨率前向。
在 23 GB 卡上 **只能 batch 1**。想省显存就减 `num_context`（T 帧数少了按比例降）。
- **限制**：`PerFrameUNet.forward` 里 `if cond is not None: raise ValueError`
  —— 它**没有条件输入**。想加治疗/临床条件，只能改这里或改 FiLM 的输入。

---

## 3. LatentFM（`methods/latent_fm.py`，423 行 + `fm_utils/ae_net.py`）

### 两阶段，靠"平台期"自动切换（`train.py:220`）

```
Phase 1（平台期之前）：训一个轻量 3D conv AE
    Encoder 0.28 M + Decoder 0.72 M，L1 (+ 可选 VGG16 感知损失) 重建
    ↑ 在所有非零帧上训
Phase 2（平台期之后）：冻结 AE，训 latent 上的 OT-CFM 头（62.6 K）
    z_source（最后一帧 latent）→ z_target（目标帧），条件 = 整段上下文 latent
    推理：Euler 积分 → 解码
```

切换条件（`latent_fm.py:230-260`）三重保护：
1. `train.py` 的 `bad_epochs >= 2`（粗触发）
2. `global_step >= min_ae_steps`（默认 3000 步硬下限）
3. `_ae_best_mse <= ae_plateau_threshold`（默认 0.05）

AE 存盘文件名由 `ae_ckpt_path(dataset, latent_ch, n_down)` 决定；
`--ae_ckpt_path` 可以**跳过 Phase 1** 直接进 Phase 2。

### 实测

| 项 | 值 |
|---|---|
| 总参数 | **1.06 M**（encoder 0.28 M / decoder 0.72 M / head 62.6 K） |
| latent 形状（96³, `latent_down=3`） | 8 ch × 12×12×8 |
| Phase 1 显存 B=1 / B=2 | **0.31 GB / 0.60 GB** |

### 我们的结论

- **✗ 不作为主线。** 1.06 M 的 conv AE 在 96³ 上重建质量远不如 20.9 M 的 MAISI VAE；
  我们之前整条 latent 流水线就是因为"latent 天花板 28 dB"才转向体素的。
- **✔ 可以当"最省资源"的对照**：它显存只有 0.3 GB，做超参扫描成本极低。
- 有意思的一点：它**不依赖任何外部 VAE**，AE 和流匹配一起训 —— 如果要做"端到端可微"
  的实验，这是唯一的入口。

---

## 4. LAUGEN（`laugen/`，不是一个 `--model_type`）

把**单张**图变成一条**合成纵向序列**，用于扩充稀疏的纵向数据。三个纯函数：

| 函数 | 干什么 | 模拟什么 |
|---|---|---|
| `deform_structure(img, seg, time_points, intensity=20, growth_max=5)` | 沿分割边界梯度位移 | 结构生长 / 萎缩 |
| `apply_bias_field(seq, seg, coeff=0.5)` | 加平滑乘性偏置场，随时间渐强 | 扫描仪间强度漂移 |
| `apply_seg_intensity(seq, seg, alpha=0.15)` | 在 mask 内加时间渐变的强度偏移 | 病灶内信号变化（增强/FLAIR 升高） |

`laugen/calibration.py::fit_params` 可以**用真实配对数据标定**参数
（`examples/calibrate_acdc.py` 就是拿真实 ACDC ED→ES 对来标定）。

### 我们的结论

- **暂时不用**，但**留着**。我们的队列是 203 + 91 个病人、人均约 3 个时点，属于"小样本纵向"，
  LAUGEN 正好是对症的数据增强。
- 有一个必须警惕的地方：我们的病灶标签是 `{0,1,2,3}`（含切除腔），
  `deform_structure` 是**单一结构**的生长模型，直接套会把多类病灶当成一个整体形变。
  真要用得先改造成按类分别形变。

---

## 5. 所以怎么选

| 阶段 | 用哪个 | 理由 |
|---|---|---|
| ① 复现基线 | **`cronos`**，单通道 CT1，B=2 | 论文设置、7.6 GB、代码自带 LCI 对照 |
| ② 上多模态 | **`cronos_flex`**，C=4，B=1 | 唯一原生支持 4 序列的；13.5 GB |
| ③ 加模块 | 仍在 `cronos` 上做，一次只加一个 | 改动面最小，`a≡0` 能逐位复现 baseline |
| ④ 数据不够时 | LAUGEN | 对症，但要先把"单结构形变"改成按类 |

**不建议**在 CRONOS 和 CRONOSFlex 之间来回切——两者的输入契约不同
（`(B, T·C, ...)` vs `(B, T, C, ...)`），学会的东西不能直接搬。

---

## 6. 复现本文所有数字

```bash
python probes/vram_probe_cronos.py     # CRONOS 的显存/参数
python probes/vram_probe_flex.py       # CRONOSFlex + LatentFM
```

两个脚本都只依赖 torch，在 CPU 上就能跑（用
`torch.autograd.graph.saved_tensors_hooks` 按 storage 去重统计反向保留的字节，
等价于 GPU 激活占用；再加 16 B/参数的优化器开销）。
