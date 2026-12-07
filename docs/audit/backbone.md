# ICC-WM 骨干网络审计报告（rope.py / dit3d.py / test_attention.py）

- 审计对象：`src/methods/fm_utils/rope.py`、`src/methods/fm_utils/dit3d.py`、`src/tests/test_attention.py`
  （为核验必查不变量 I1/I3，另读了 `src/data_loaders/lumiere_pairs.py`、`src/methods/icc_flow.py`、`src/train.py`、`src/utils/metrics.py` 的相关行，不作审计对象）
- 认定标准：P0=算错；P1=会崩或静默错；P2=效率或风格；合理=检查后不算问题
- 环境：Windows，`D:\ANACONDA\envs\ode\python.exe`（Python 3.10.20，torch 2.13.0+cpu，numpy 2.2.6，**无 CUDA**），工作目录 `D:\WM_NESDE\WM_ICC`，`sys.path.insert(0,'src')`
- 复现：所有实验脚本在 `D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\`：`_audit_backbone.py`（S1–S13）、`_audit_backbone2.py`（S4b/S4c/S8b/S7b/S10b）、`_audit_backbone3.py`（W1–W5）、`_audit_backbone4.py`（S14）。
  跑法：`cd D:\WM_NESDE\WM_ICC; $env:PYTHONIOENCODING='utf-8'; D:\ANACONDA\envs\ode\python.exe <脚本>`。
  未修改仓库任何已存在文件；本报告是唯一新增的审计产物。
- 基线：`python src/tests/test_attention.py` → `ALL OK`（exit 0）；`python src/tests/test_icc_flow.py` → `ALL OK`（exit 0）。

## 0. 结论摘要

- **P0 = 1**：`collate` 的 `vol_mask` 索引写错（数据层，验证 I1 时发现）——短历史样本的 **state 槽被标 False、首个 pad 槽被标 True**；直接导致 FM 源塌缩为 0、state token 块被整块 mask、评估锚点变零。
  **状态更新**：该 bug 存在于被审计的 HEAD（commit `404d50d`）；审计期间另一个 teammate 已在工作区修复（`git diff` 显示 `vol_mask[i, v] = True`，注释描述的正是同一根因），我用 S14 复跑独立确认修复正确（`mask equals expected: True`、短样本源/锚点恢复、模型输出与修正 mask 一致）→ 作为 HEAD 的 P0 保留在统计中，并标注"工作区已修复"。
- **P1 = 3**：`drop_path` 实现成逐元素 dropout（默认配置 `drop_path: 0.1` 正在用）；`timestep_embedding(tau)` 未做 ×1000 缩放（55% 维度近常数，正是 DESIGN.md 批评 CRONOS 的失效模式）；`theta` 构造参数被静默忽略（`RoPE4D` 是死模块）。
- **P2 = 9**：bf16 dtype 硬编码、满掩码行/float mask 的静默边界、若干输入校验缺口、pytest 不兼容 + 测试成孤儿、测试缺口（3 个变异全部漏检）、死代码/弱自检、flash+mask 的注释与实现不符、两处微小效率问题。
- **合理 = 12**（含 3 个必查不变量在骨干网络侧全部通过）：RoPE 分轴/分频/half-chunk、4D 广播、位置顺序、ConvHead 分辨率、patch 校验、SDPA mask 语义、adaLN 拆分、`num_parameters`、零初始化、以及 Task B 的六个"重复造轮子"判定全部合理。
- 三个不变量：**I3 通过、I4 通过；I1 数据层不通过（即上述 P0），模型层通过**。

---

## 发现 1

> **状态（重要）**：本条针对被审计的 HEAD（commit `404d50d`）。审计期间仓库工作区被**并发的其他 teammate** 修改：`git status` 显示 `src/data_loaders/lumiere_pairs.py`、`src/methods/icc_flow.py`、`src/utils/metrics.py` 被修改、新增 `src/tests/test_pairs.py`；其中 `lumiere_pairs.py` 的 `collate` 正好修掉了本条 bug（现在写 `vol_mask[i, v] = True`）。我用 `_audit_backbone4.py` 复跑当前工作区：`mask equals expected: True`、短样本 `|src|max` 从 0 恢复为 0.3331/0.3071、anchor 恢复为真实最后扫描、`model output buggy vs fixed mask: max|diff| = 0.000e+00` → **独立验证该修复正确**。下文记录的是 HEAD 的原始缺陷与证据（行号为 HEAD 行号；当前工作区行号已后移）。

- 严重性: **P0（算错）**
- 位置: `src/data_loaders/lumiere_pairs.py:207-208`（跨文件发现：验证 I1 时必须检查数据层；受灾代码 `src/train.py:209`、`src/methods/icc_flow.py:107,148-150`、`src/utils/metrics.py:123-125`）
- 类别: BUG
- 现象: 只要一个 batch 内各样本的历史长度不同，短样本的 **state 槽被标成 padding、第一个 padding 槽被标成真实卷**：`vol_mask[i, vi] = True` 里的 `vi` 是该样本真实历史长度，而 state 在序列里是第 **v** 个 volume（`z = cat([z_hist, z_tau])`，`z_tau` 永远最后），不是第 `vi` 个。
- 原因: `v = max(各样本历史长度)`；`history[i, :vi]` 左对齐、右侧补零；state token 块在 `ICC3DDiT.forward` 里固定是最后一块（`z[:, -n_tokens:]`）。因此正确的 mask 必须是 `vol_mask[i, :vi]=True; vol_mask[i, v]=True`（其余 False）。现在写成 `vol_mask[i, vi]=True`：当 `vi < v` 时，索引 `vi` 是第一个补零槽（真实槽只有 `0..vi-1`），而索引 `v`（真正的 state）保持 False。`vi == v` 的样本碰巧正确，所以同长度 batch 隐藏了这个 bug。
- 验证（`_audit_backbone4.py`，输出关键行）:
  - `history lengths [3, 1, 2], v(max)=3`；实际 mask = `[[1,1,1,1],[1,1,0,0],[1,1,1,0]]`，期望 = `[[1,1,1,1],[1,0,0,1],[1,1,0,1]]`；`rows where the STATE slot (3) is wrongly False: [1, 2]`、`rows where a PADDED history slot is wrongly True: [1, 2]`。
  - **FM 源塌缩**：`build_source(..., mode='weighted')` 在 bug mask 下 row1/row2 的 `|src|max = 0.0000`（正确 mask 下 0.3331 / 0.3071）。机制：pad 槽的 `times` 被写成 query 时间 → `dt=0` 且被当成 valid → `d_tar=0` → `sigma≈0.0224` → softmax 权重全压在零体积 pad 上。
  - **锚点变零**：`last_observed(bug mask)` 对 row1/row2 返回全零（`absmax=0.0000`）；`train.py:209` 的 `last_idx` = `[2,1,2]`，真实最后历史下标 = `[2,0,1]`（eval 的 LCI anchor 与 Δτ-response 参考错）。
  - **注意力错位**（token 级）：row1 的 state token 块作为 key 被整块 mask 掉（`state-token-block keys masked out per row: [False, True]`），同时补零历史块被当成真实 key 参与注意力；模型前向在 bug mask vs 修正 mask 下 `max|diff| = 5.534e-01`。
  - **工作区修复的独立复核**（同一脚本对当前工作区复跑）：`mask equals expected: True`、`wrongly False: []`、`wrongly True: []`；短样本 `|src|max` 由 `0.0000` 恢复为 `0.3331 / 0.3071`；`last_idx = [2,0,1]` 与真实一致；模型在"collate mask vs 期望 mask"下输出 `max|diff| = 0.000e+00`。
- 影响: `configs/lumiere.yaml` 是 `batch_size: 2` + `protocol: all` + `max_k: 6`，历史长度 = `min(k,6)`（1..6 都有），**大多数 batch 的长度不同** → 这些 batch 里的短样本训练目标从"编辑源"退化成"从零生成"，且 state 自注意力块整块消失；评估的 gold anchor 也变零。这是训练 correctness 级 bug。
- 建议: 改成
  ```python
  vol_mask[i, :vi] = True
  vol_mask[i, v] = True            # state slot is the LAST column
  assert bool(vol_mask[i, v])
  ```
  或直接 `vol_mask[i, -1] = True`；并在 `ICC3DDiT.forward` 加 `assert vol_mask[:, -1].all()`。补一个 `collate` 单测：batch 内历史长度 `[3,1,2]` → 期望 mask 上表；再加"改 pad 槽内容/时间，模型输出不变"的端到端测试。**这是数据层文件，不在我负责的三个文件内，但 I1 明确要求核验数据层，故必须上报。**

## 发现 2

- 严重性: **P1（静默错，且默认配置在生效）**
- 位置: `src/methods/fm_utils/dit3d.py:218`（参数）、`:228`（存属性）、`:233-234` 与 `:237-238`（`F.dropout(h, p=self.drop_path)`）
- 类别: BUG
- 现象: 名为 `drop_path`（stochastic depth，DESIGN.md §3.6 明确要求"stochastic depth"，`configs/lumiere.yaml` 设 `drop_path: 0.1`），实现却是**逐元素 dropout**：不是"整块跳过残差分支、按样本 1/(1-p) 缩放"，而是每个 token 的每个 channel 独立丢弃。
- 原因: `F.dropout` 是元素级、inverted-scaling 的 dropout；stochastic depth 应对 batch 维采样一个 mask（形状 `(B,1,1)` 或 `(B,1)`），整条残差分支按样本保留/丢弃。当前实现每个残差分支丢 10% 的元素，**任何样本都不会整块跳过**，正则强度/语义与 ViT/DiT 的 drop_path 不同；HPO_PLAN 阶段 3 搜索的 `drop_path ∈ {0,0.1,0.2}` 实际搜的是另一种正则。
- 验证（`_audit_backbone.py` S6，`DiTBlock(dim=8, heads=2, drop_path=0.3)`，两个分支换成常量 1，adaLN 置 g1=g2=1）:
  ```
  elementwise dropout p=0.3 -> zero fraction of residual = 0.089 (theory p^2=0.09)
  unique residual values per sample: [3, 3, 3, 3, 3] ...
  samples whose residual branch is entirely dropped: 0/64
  samples whose residual branch is entirely kept : 0/64
  => per-token elementwise, NOT per-sample stochastic depth
  ```
  正确 SD 会让"每样本残差值的种类 = 1"（全丢或全留），观测为 3。
- 建议: 换成按样本的 stochastic depth（3 行）：
  ```python
  def drop_path(x, p, training):
      if p == 0.0 or not training: return x
      keep = 1.0 - p
      mask = torch.rand(x.shape[0], *([1]*(x.dim()-1)), device=x.device, dtype=x.dtype) < keep
      return x * mask / keep
  ```
  或 `timm.layers.DropPath`（本机已装 timm，但 `requirements.txt` 未声明；若要引入需加依赖）。注意两个残差分支各用一次是标准做法，位置不必改。

## 发现 3

- 严重性: **P1（静默错，当前默认值下影响为 0 但旋钮是死的）**
- 位置: `src/methods/fm_utils/dit3d.py:272`（`theta: float = 10000.0` 参数）、`:306`（`self.rope = RoPE4D(width // heads, n_axes=4, theta=theta)`）、`:177`（实际调用的是模块级 `apply_rope_4d(q, k, pos)`，用默认 `theta=10000`）；`src/methods/fm_utils/rope.py:120-135`（`RoPE4D` 类）、`rope.py:134-135`
- 类别: BUG（死参数 + 死模块）
- 现象: `ICC3DDiT(theta=...)` 可以传任何值，但前向永远用 `apply_rope_4d` 的默认 `theta=10000.0`；`self.rope` 从未被调用。`roPE4D` 类完全无参数、无收益，是死代码。`ICCFlow`/`train.build_model`/`configs/lumiere.yaml` 都没有 `theta`，所以目前只能从 `ICC3DDiT` 直接构造时"假装"改它。
- 原因: `RoPEAttention.forward` 里 `q, k = apply_rope_4d(q, k, pos)` 没有传 `theta`（`RoPEAttention` 也没有 theta 字段）；模型里实例化的 `RoPE4D` 模块从未被 `forward` 使用。
- 验证（`_audit_backbone.py` S7）:
  ```
  state_dict identical for theta=1e4 vs 1: True
  RoPE4D module forward calls during one model forward: 0
  max|out(theta=1e4) - out(theta=1)| = 0.00e+00
  ```
  `_audit_backbone3.py` W1 另证 `ICCFlow.__init__ has theta: False`、config 无 `rope_theta`。
- 建议: 二选一（推荐前者）：① 把 theta 打通：`self.theta = float(theta)`，`RoPEAttention(...)` 增加 `theta` 参数并 `apply_rope_4d(..., theta=self.theta)`，同时在 `ICCFlow`/`train.build_model`/yaml 暴露 `rope_theta`；② 删掉 `theta` 参数与 `RoPE4D`/`self.rope`，并在 docstring 写死 `theta=10000`。DESIGN.md 说 rope_theta "固定值，不参与搜索"——那就更应该写死而不是留一个无效旋钮。

## 发现 4

- 严重性: **P1（静默错；默认配置在生效）**
- 位置: `src/methods/fm_utils/dit3d.py:350`（`cond = self.t_embed(timestep_embedding(tau, self.dim))`；辅助函数 `:50-60`）
- 类别: BUG
- 现象: `tau` 在训练里是 `torch.rand(b) ∈ [0,1]`（`icc_flow.py:279`），直接喂给 `timestep_embedding(max_period=10000)` 而**没有 ×1000**。结果 384 维正弦特征里有 **212/384（55.2%）维的标准差 <1e-3**，`e(0.1)` 与 `e(0.2)` 的余弦相似度高达 **0.999715**（缩放后 0.4386）——adaLN 对 τ 的条件几乎常数。这正是 `docs/DESIGN.md:21` 批评 CRONOS `week/255` 正弦编码的原话（"18/32 维标准差 < 1e-3"），同一个失效模式在 τ 条件上复现了。
- 原因: 频率 `1/(10000^{k/half})` 最大为 1；位置在 `[0,1]` 时，绝大多数频率的相位变化远小于 float32 的有效分辨率（cos 在 `f·τ ≲1e-3` 时被算成常数 1）。DiT/SiT/Flux 的惯例是先把连续时间缩放到 `[0,1000]` 再嵌入（diffusers `get_timestep_embedding` 的调用方均如此），本实现漏了缩放。
- 验证（`_audit_backbone.py` S9，8192 个 `tau~U(0,1)`，dim=384）:
  ```
  tau~U(0,1), dim=384: dims with std<1e-3: 212/384 (55.2%); std<1e-2: 284/384
  tau*1000:            dims with std<1e-3: 0/384
  unscaled tau e(0.1) vs e(0.2): cos=0.999715  relL2=0.0239
  tau*1000     e(0.1) vs e(0.2): cos=0.438629  relL2=1.0596
  ```
- 建议: `timestep_embedding(tau * 1000.0, self.dim)`（或把 `t_scale: float = 1000.0` 做成构造参数/配置）；若认为 τ 分辨率粗一点无妨，也应显式写出理由，而不是与 DESIGN.md 的判据自相矛盾。改完建议补一个"τ 条件对输出有影响"的回归测试（当前零初始化下无法测，需先随机化 adaLN）。

## 发现 5

- 严重性: **P2（效率或风格；潜在 bf16 崩溃）**
- 位置: `src/methods/fm_utils/rope.py:95,102,104-105`（pos/freqs/cos/sin 全部强制 float32，输出 q/k 被提升回 float32）；`src/methods/fm_utils/dit3d.py:53-60`（`timestep_embedding` 返回 float32）
- 类别: BUG（dtype 硬编码）
- 现象: `apply_rope_4d` 对 bf16 输入返回 **float32**；`timestep_embedding` 也是 float32。显式 bf16 权重/输入的模型前向直接崩；AMP autocast 路径虽然在本机 CPU 上能跑通，但 rope/t_embed 在 fp32 里绕了一圈（且 `train.py` 当前完全没用 autocast，所以是潜在问题而不是现网问题）。
- 原因: `pos.to(torch.float32)`、`rope_frequencies(..., dtype=torch.float32)`、`angles.cos()/sin()` 都在 fp32；没有 `cos.to(q.dtype)`。`LLM`/DiT 的标准做法是 cos/sin 用 fp32 算、再 cast 回 q.dtype。
- 验证（`_audit_backbone2.py` S8b）:
  ```
  bf16 q/k -> after apply_rope_4d dtype = torch.float32
  SDPA(fp32 rotated q/k, bf16 v) raises RuntimeError: Expected query, key, and value to
      have the same dtype, but got query.dtype: float ... value.dtype: BFloat16
  RoPEAttention under cpu autocast: OK, out dtype = torch.bfloat16
  full ICC3DDiT under cpu autocast: OK, out dtype = torch.bfloat16
  bf16-weight model raises RuntimeError: mat1 and mat2 must have the same dtype,
      but got Float and BFloat16        # 先是 t_embed 崩
  ```
  注：CPU autocast 下 SDPA 是 autocast-eligible（输出 bf16），所以 AMP 路径大概率在 CUDA 也能跑；但 `model.to(torch.bfloat16)` 必崩，且 docstring 宣称的 bf16 flash 路径与 dtype 处理不配套。
- 建议: `apply_rope_4d` 末尾 `cos = cos.to(q.dtype); sin = sin.to(k.dtype)`（或只在计算时 fp32、返回前 cast）；`cond = self.t_embed(timestep_embedding(tau, self.dim).to(dtype=next(self.parameters()).dtype))`。若确实要支持 `o`/AMP，建议补一个 `test_bf16.py` 冒烟测试（本机 CPU autocast 可测）。

## 发现 6

- 严重性: **P2（静默边界值；当前数据流不会出现整行全 False）**
- 位置: `src/methods/fm_utils/dit3d.py:179-182`（mask 注释）、`:190-196`（manual 路径，`:192` 用 `torch.finfo(attn.dtype).min`）、`:340-347`（token_mask，无任何断言）
- 类别: BUG（边界/静默行为）
- 现象: ① 全 False 行**不会 NaN**：SDPA（bool mask）返回**全 0**，而 manual 路径用 `finfo.min` 做 `masked_fill` 后 softmax 得到**均匀平均**——两者在该边界**不等价**（`max|diff|=0.877`），与"两种实现数学等价"的说法/测试不符；② `ICC3DDiT.forward` 不校验 `vol_mask[:, -1]`（state 槽）必为 True，若上游 mask 写错（见发现 1），mask 失效但**静默**，输出是有限但无意义的张量（实测 fully-masked 样本输出 `absmax=5.93`，`NaN=False`）。
- 原因: SDPA 对全 False 行有内部"返回 0"约定；manual 用有限最小值而非 `-inf`，softmax 全相等 → 均匀分布；模型侧没有 `assert vol_mask[:, -1].all()`。
- 验证（`_audit_backbone2.py` S4b/S4c）:
  ```
  SDPA all-False row: finite=True, first 4 values=[0.0, 0.0, 0.0, 0.0]
  manual all-False row: finite=True, first 4 values=[0.2318, ...] (uniform softmax over v)
  manual vs sdpa all-False row max|diff| = 0.877
  fully-masked sample 0: finite=True NaN=False ; absmax=5.930 (garbage)
  ```
- 建议: 在 `forward` 里 `assert vol_mask is not None or history 全真`（或 `assert vol_mask[:, -1].all()`）；manual 路径改用 `-inf` 让退化情况显式 NaN（便于诊断），或在 docstring 注明"manual 与 SDPA 在满掩码行不等价"；`test_attention.py` 增加满掩码行断言。

## 发现 7

- 严重性: **P2（静默错；当前 loader 返回 bool，未触发）**
- 位置: `src/methods/fm_utils/dit3d.py:346`（`token_mask = vol_mask.unsqueeze(-1).expand(...)`，无 dtype 校验/转换）
- 类别: BUG（输入契约）
- 现象: 若调用方传 **float/int** `vol_mask`（0/1），SDPA 会把它当**加性 bias** 而不是布尔 mask；模型不报错，输出静默改变。
- 原因: `F.scaled_dot_product_attention` 的 `attn_mask` 是 bool 时为"True=参与"，是浮点时为"加到 scores 上"；代码没有 `vol_mask = vol_mask.bool()` 或 `assert vol_mask.dtype == torch.bool`。
- 验证（`_audit_backbone2.py` S4b，随机化输出层后）:
  ```
  float vol_mask vs bool vol_mask: max|diff| = 2.830e-01 (silent! no exception)
  ```
  数据层 `collate` 产出 `dtype=torch.bool`，故现网未触发。
- 建议: `forward` 开头 `vol_mask = vol_mask.bool()`（或在 `if vol_mask is not None: assert vol_mask.dtype == torch.bool`）。

## 发现 8

- 严重性: **P2（校验缺口/崩法不友好）**
- 位置: `src/methods/fm_utils/dit3d.py:276-288`（`self.grid = s // patch`，未校验整除）、`:44-47`（`_n_downs` 允许 `patch=1`）、`:112`（`ConvHead` 的 `channels[0]` 在 n=0 时 IndexError）、`:58-59`（`timestep_embedding` 奇数维补齐在 dim=1 时失效）
- 类别: BUG（边界输入）
- 现象: ① `in_shape` 不能被 `patch` 整除时构造器接受，前向在 reshape 深处抛密码式错误；② `patch=1` 通过 `_n_downs` 校验后，`ConvHead` 对空 channels 取 `[0]` → `IndexError: tuple index out of range`；③ `timestep_embedding(t, 1)` 返回 `(B,0)` 而不是 `(B,1)`（`emb[:, :1]` 对空张量切片得空）。
- 原因: `grid = in_shape // patch` 只做下限校验，没做 `in_shape % patch == 0`；`_n_downs` 只要求 2 的幂（1 也是）；`ConvHead` 假设 `channels` 非空；`zeros_like(emb[:, :1])` 对 `half=0` 的偶数为空。
- 验证（`_audit_backbone.py` S10 / S9）:
  ```
  in_shape=(30,32,16), patch=16 constructs OK; grid=(1, 2, 1) N/vol=2
    forward raises RuntimeError: shape '[1, 1, 2, 16]' is invalid for input of size 64
  patch=1 raises IndexError: tuple index out of range
  timestep_embedding dim=1 -> output shape (1, 0)
  ```
- 建议: 构造器加 `if any(s % self.patch for s in self.in_shape): raise ValueError(f'in_shape {in_shape} not divisible by patch {patch}')`；`_n_downs` 加 `patch >= 2`；`ConvHead` 对空 `channels` 抛清晰 ValueError；`timestep_embedding` 用 `F.pad(emb, (0, 1, 0, 0))` 处理奇数维（与 diffusers 参考一致，dim=1 也正确）。

## 发现 9

- 严重性: **P2（测试基础设施）**
- 位置: `src/tests/test_attention.py:13`（`sys.stdout.reconfigure`）、`:117`（`sys.exit(...)`）；`README.md:28`（只列 `test_icc_flow.py`）、grep 全仓库 `test_attention` 引用 = 0
- 类别: 测试缺口
- 现象: ① 该测试是"导入即执行 + `sys.exit`"的脚本：`pytest src/tests/test_attention.py` 直接 **INTERNALERROR / exit 3**，一个测试都不会跑（`test_icc_flow.py` 同样）；② 全仓库（README/docs/scripts）**没有任何地方引用 `test_attention.py`**，它是个孤儿测试——固定 SDPA 默认实现这条回归保护实际上没人会执行；③ `python src/tests/test_attention.py` 手动跑是 `ALL OK`（exit 0）。
- 原因: pytest 在 collection 阶段导入模块，顶层 `sys.exit(0)` 抛 `SystemExit`；README 快速开始只写了 `test_icc_flow.py`。
- 验证（`_audit_backbone3.py` W3/W5）:
  ```
  src/tests/test_attention.py -> exit 3 | mainloop: caught unexpected SystemExit!
  src/tests/test_icc_flow.py  -> exit 3 | mainloop: caught unexpected SystemExit!
  files referencing test_attention: 0
  ```
- 建议: 改成 `def test_xxx(): assert ...` 的 pytest 风格（或至少在 `if __name__ == '__main__':` 里调用 `main()` 并保留 `raise SystemExit`），去掉模块级 `sys.exit`；README 的快速开始加上 `python src/tests/test_attention.py`；有 CI 就把三个测试都收进去。

## 发现 10

- 严重性: **P2（测试缺口）**
- 位置: `src/tests/test_attention.py` 全文；尤其 `:93-104`（端到端只比较"sdpa vs manual"）、`:60-71`（mask 测试只测 SDPA 自身）
- 类别: 测试缺口
- 现象: 现有测试只验证"SDPA 与 manual 数值一致"，**任何同时作用于两种实现的错误都测不出来**。做变异测试（同进程 monkeypatch 后 `runpy`）：
  - 把 `apply_rope_4d` 换成**恒等函数**（RoPE 完全失效）→ `test_attention` 仍 `ALL OK`；
  - 把 `build_positions` 的 **h/w 轴对调**（位置顺序错误）→ 仍 `ALL OK`；
  - 让 `ICC3DDiT.forward` **忽略 vol_mask**（padding 参与注意力）→ `test_icc_flow` 仍 `ALL OK`。
  另外 `test_attention` 从未把 `vol_mask` 传给 `ICC3DDiT`（`:101` 调用无 mask），也**没有**覆盖：RoPE 相对位置性质、`build_positions` 顺序/小数位置、`patch=8` 模型分辨率、`theta`、`drop_path`、τ 条件（timestep 缩放）、零初始化（此项由 `test_icc_flow.py:60` 覆盖，不算整体缺口）。
- 原因: 测试是"实现-vs-实现"的等价性测试，而不是"实现-vs-规范"的性质测试；没有覆盖模型组件的可观察语义。
- 验证（`_audit_backbone.py` S13）:
  ```
  baseline test_attention: exit=0 last="ALL OK"
  MUTATION "RoPE = identity": test_attention exit=0 last="ALL OK"  -> undetected: True
  MUTATION "h/w axes swapped in positions": test_attention exit=0 last="ALL OK" -> undetected: True
  MUTATION "model ignores vol_mask": test_icc_flow exit=0 last="ALL OK" -> undetected: True
  ```
- 建议: 补性质型测试：① `⟨R(a)q, R(b)k⟩` 只依赖 a−b（q/k 用**不同**位置，整体平移不变、只平移一侧会变）；② `build_positions` 逐项等于 `(t/dt0, d,h,w)` 且与 `ConvStem.flatten(2)`/`ConvHead` reshape 顺序一致；③ 端到端传 `vol_mask`：改 pad 槽内容/时间输出不变、去掉 mask 输出会变；④ `patch=8` 前向输出形状 == 输入；⑤ 零初始化 `v≡0`；⑥ `theta` 改变会改变输出；⑦ `drop_path` 按样本整块丢弃。

## 发现 11

- 严重性: **P2（死代码/风格；其中 rope.py 自检是弱测试）**
- 位置: `src/methods/fm_utils/rope.py:50-53`（`_rotate_half` 定义了但**从未被调用**，旋转在 `:113-116` 里内联重写了一遍）、`rope.py:120-135`（`RoPE4D` 从未被使用，同发现 3）、`dit3d.py:27`（`Iterable` 未使用）、`test_attention.py:20`（`apply_rope_4d` 导入未使用）、`rope.py:180-196`（`__main__` 自检）
- 类别: 重复造轮子/风格
- 现象: `_rotate_half` 是 HF/diffusers 的标准命名，代码却不用它、另写 `qa.chunk/slice/cat`——同一个旋转逻辑在一个文件里出现两份（一份死代码）；`__main__` 自检只测"q、k 在同一位置同时平移"的点积不变性，对**任何正交变换**都成立：把 rope 换成恒等函数它照样通过（`max|d1-d2|=0.00e+00`），并没有测"相对位置"这个真正卖点。
- 原因: 自检里 `qr2, kr2 = apply_rope_4d(q,k,pos+shift)` 后计算 `(qr2*kr2).sum(-1)`，等价于检验 RᵀR=I；没有用不同的 query/key 位置去检验 `f(a-b)`。
- 验证（`_audit_backbone.py` S1/S2b）:
  ```
  _rotate_half is unused in rope.py (source count=1)
  self-check quantity with identity rotation: max|d1-d2| = 0.00e+00 (passes its assert)
  ```
  相对位置性质本身在真实实现上是**正确**的（S2：整体平移 `max|diff|=1.7e-06`，只平移一侧 `2.48`，仅 t 轴平移 `1.43`，仅 w 轴平移 `1.37`）——所以这只是测试/死代码问题，不是 RoPE 数学错误。
- 建议: 删 `_rotate_half` 或让 `apply_rope_4d` 真的调用它（二选一，别留两份）；删 `RoPE4D` 或接上；清掉未用 import；把 `__main__` 自检改成真正的相对性质测试（q/k 用不同位置 + 整体平移 + 单轴平移）。

## 发现 12

- 严重性: **P2（注释/文档与实现不符）**
- 位置: `src/methods/fm_utils/dit3d.py:142-154`（`RoPEAttention` docstring："on CUDA with bf16 it dispatches to the flash kernel"）、`:179-182`（注释："Passing it broadcast instead of expanded is what lets flash skip the N×N mask allocation entirely"）
- 类别: BUG（文档误导）
- 现象: 训练**永远传 `vol_mask`**（`icc_flow.py:260,286`），而本机 torch 的 **CUDA flash op 输入 schema 没有 `attn_mask` 参数**（只有 `is_causal`）：`aten::_scaled_dot_product_flash_attention(query, key, value, dropout_p, is_causal, return_debug_mask, *, scale)`。带任意稠密 bool mask 的调用不可能在 CUDA 上派发到 flash kernel；"bcbroadcast 让 flash 省掉 N×N mask 分配"的说法也就不成立——实际走的是 memory-efficient/数学后端（仍然 O(N) 内存，所以"不物化 N×N"这个结论侥幸成立，但机制说错了）。
- 原因: 注释作者把"无 mask 的 flash"与"有 mask 的 efficient"混为一谈；PyTorch 的 flash 只支持 `is_causal` 或不支持 mask（CUDA 侧）。CPU 另有 `_scaled_dot_product_flash_attention_for_cpu`（输入带 `attn_mask`），但那是 CPU 专属实现。
- 验证（`_audit_backbone3.py` W4 + 精确 schema 检查）:
  ```
  aten::_scaled_dot_product_flash_attention(... dropout_p, is_causal, return_debug_mask ...)   # 无 attn_mask 输入
  输入 schema 含 attn_mask: CUDA flash=False ; CPU flash=True ; efficient=True ; cudnn=True
  ```
- 建议: 把注释改成"带 mask 时走 memory-efficient/cudnn 后端（仍 O(N) 内存），无 mask 时才会走 flash"；若真需要带 mask 的 fast path，可考虑 `torch.nn.attention.flex_attention`（本机 torch 2.13 有）或按 volume 分块的 block mask。

## 发现 13

- 严重性: **P2（效率；无正确性影响）**
- 位置: `src/methods/fm_utils/dit3d.py:177`（每个 block 都调用一次 `apply_rope_4d`，每次重算 cos/sin 并做 8 次 `cat`）、`dit3d.py:330-331`（`flat = history.reshape(b * v, ...)`：补齐的历史卷也全部过 `ConvStem`）、`rope.py:102-117`
- 类别: 效率
- 现象: ① 由于 `pos` 在整个 forward 里不变，cos/sin 本可以算一次、传进所有 block；现在 depth=6 就重算 6 次（`pos` 的 `(B,N,4,8)` cos/sin 和 4 轴 ×2 的 cat）。② pad 历史卷（全零）仍被 `ConvStem` 完整编码，padding 比例大时白算 stem FLOPs（stem 本身并不便宜）。
- 原因: `apply_rope_4d(q,k,pos)` 在 `RoPEAttention.forward` 内部每次现算；`forward` 里 `history.reshape(b*v, ...)` 不区分 `vol_mask`。
- 验证（`_audit_backbone.py` 附加计数）:
  ```
  apply_rope_4d calls per forward (depth=3): 3
  cos/sin tensors built per forward: 3 x (B,N,4,chunk/2) -- could be hoisted once
  ```
- 建议: 在 `ICC3DDiT.forward` 里 `cos, sin = rope_cos_sin(pos)` 一次，`RoPEAttention.forward` 接收 `cos/sin`（或预先在 `build_positions` 后算好）；stem 侧可选地对真实卷做 `index_select` + scatter（收益取决于 padding 比例，可先不动）。

---

## 合理项（检查后不算问题）

### R1. RoPE 分轴/分频/half-chunk 自洽 —— 合理（对应怀疑 1）
`head_dim=64`、4 轴等分 → 每轴 16 维 = 8 个频率对（`rope.py:86-92`）；用 `arange(0,chunk,2)/chunk` 的频率阶梯 + `qa1*ca - qa2*sa, qa1*sa + qa2*ca` 的 half-chunk 旋转，与标准 `rotate_half` 参考实现 **逐 bit 相等**（`max|q_ref-q| = 0.00e+00`），与 interleaved pairing 差 3.93（确认不是 interleaved），梯度正常。这是 RoFormer/HF half-chunk 约定，与 `_rotate_half` 的文档描述自洽。
验证（S1）:`max|q_rope - rotate_half_reference| = 0.00e+00`；`chunk=16, freq pairs=8, freqs[0]=1.0000 freqs[-1]=3.162e-04`；`max|q_rope - interleaved_pairing| = 3.93e+00`；`autograd grad finite: True`。

### R2. `apply_rope_4d` 的广播对齐 —— 合理（对应怀疑 2）
`pos (N,A)` 或 `(B,N,A)` 都能处理；`angles (B,N,A,chunk/2)` → `cos[:, :, a, :].unsqueeze(1) = (B,1,N,chunk/2)` 与 `qa1 (B,H,N,chunk/2)` 正确广播；pos 2D/3D 等价性实测 `True`；shape/可整除校验齐全（chunk 偶数、head_dim 可被轴数整除、pos 长度匹配）。
验证（S2）:`S(Pq+s, Pk+s) vs S(Pq,Pk): max|diff| = 1.70e-06`（相对性质成立）；`pos (N,4) == pos (1,N,4): True`。

### R3. `build_positions` 的空间顺序与小数/不归一化 —— 合理（对应怀疑 3 + 不变量 I3）
逐项验证 `pos[vi*N + ((d*gh)+h)*gw + w] == (t/dt0, d, h, w)`（w 最快、volume-major）为 True；与 `ConvStem.flatten(2)`/`ConvHead.reshape(b,d,*grid)` 的顺序一致（reshape 能精确反演 flatten）。时间保持"真实周数 / dt0"的**小数**且**不归一化**：13 周→3.25、13.5 周→3.375、1/255 周→0.25/63.75（归一化会是 0.0039/1.0）；全仓库无 `/255` 类归一化（只有 `rope.py:24` 提到 CRONOS 的做法）。
验证（S3）:`every entry == (t/4, d, h, w) with w fastest, volume-major: True`；`ConvHead reshape inverts ConvStem.flatten(2): True`；`t positions for weeks [4,13]: [1.0, 3.25]`；`weeks [1,255] -> [0.25, 63.75]`。

### R4. `ConvHead` 层数与分辨率与 `patch` 精确匹配 —— 合理（对应怀疑 4）
`ConvTranspose3d(k=2,s=2)` 个数 = `log2(patch)`：patch 16/8/4 → 4/3/2 个；输出空间尺寸精确回到输入（32³ 例 32×32×16→同尺寸；8³ 例 16×16×8→同尺寸；4³ 例 8×8×4→同尺寸）。难点在于 `channels` 语义（网格分辨率一个 + 每级上采样），实现用 `channels[1:]` 循环再补最后一级，恰好等于 n，正确。默认形状下 `96/16=6, 96/16=6, 64/16=4` → 6×6×4=144 token，与 `DESIGN.md` 一致；`patch=8` → 12×12×8=1152（序列 8064 的 7 卷，与 `_audit` 中 6×… 表格一致）。
验证（S10/S10b）:`patch=16: ConvTranspose3d count=4 (expect 4), out=32x32x16`；`patch=8: count=3 ... out=16x16x8`；`patch=4: count=2 ... out=8x8x4`；`patch=8 stem map (1,384,12,12,8) -> tokens/vol=1152`。

### R5. `patch≠16` 时 `_n_downs`/`enc_channels`/`dec_channels` 长度校验生效 —— 合理（对应怀疑 5）
`patch=8` 配 4 级 channels 会分别在 `ICC3DDiT`、`ConvStem`、`ConvHead` 三处抛 `ValueError`（信息明确）；`_n_downs(12/6/0)` 也会抛。只有 `patch=1` 的边界见发现 8。
验证（S10）:`ICC3DDiT patch=8 + 4 enc levels: ValueError OK: patch=8 needs 3 encoder and decoder levels, got 4 / 3`；`ConvStem patch=8 + 4 levels: ValueError`；`ConvHead patch=8 + 4 levels: ValueError`；`_n_downs(12) raises ValueError: patch must be a power of two`。

### R6. SDPA 的 mask 语义 + I1 骨干侧 —— 合理（对应怀疑 6 + 不变量 I1 的模型部分）
PyTorch `attn_mask` bool 的约定是 **True=参与**，代码 `key_mask[:, None, None, :]` 直接传给 SDPA、manual 用 `masked_fill(~mask, min)`，语义一致；定向实验证明"只保留一个 True 的 mask 输出恰好等于该 key 的 v"（`True=keep`）。模型层（给定**正确** mask）：把 pad 历史槽内容换成 `1e6` 随机垃圾、或把 pad 槽的 time 改成 999，输出变化 **精确 0.00e+00**；去掉 mask 后同一改动产生 `3.98e-01` 差异；全 True mask 与不传 mask 输出一致（`0.00e+00`）。
验证（S4b）:`I1: padded content garbage + vol_mask -> max|diff| = 0.00e+00`；`same garbage, vol_mask=None -> max|diff| = 3.983e-01`；`single-True mask keeps exactly that key (True=keep): True`。
⚠️ 注意：端到端数据层的 mask 本身写错了（发现 1），所以 **I1 整体只在"模型正确消费 mask"这一侧通过**。

### R7. adaLN 的 6 参数拆分顺序与 `modulate` 公式 —— 合理（对应怀疑 9）
`chunk(6)` 顺序 `shift, scale, gate, shift, scale, gate`、末层 `chunk(2)` 顺序 `shift, scale`，与官方 DiT `DiTBlock`/`FinalLayer` 完全一致；`modulate(x, shift, scale) = x*(1+scale)+shift` 与 DiT 参考公式逐元素相等（广播 `(B,C)`→`(B,1,C)` 正确）。adaLN-Zero 的 zero-init 在块与末层都做了，配合零初始化 head 实现初始恒等。
验证（S12）:`modulate == DiT x*(1+scale)+shift: True`。

### R8. `num_parameters` 正确 —— 合理（对应怀疑 10）
`m.num_parameters() = 22,670,801` 与 `sum(p.numel() for p in m.parameters())`、与 `requires_grad` 求和三者相等；无 buffer；返回 int；训练日志/`probes/param_table.py` 用的也是它（stage1 L6 d384 = 22,670,801 一致）。没有可数的标准 API 更合适（`parameters_to_vector` 会物化全部参数）。
验证（S11）:`num_parameters()=22670801, manual=22670801, requires_grad=22670801, buffers=0`；`equal: True | type: int`。

### R9. 输出头零初始化 ⇒ 初始速度恰为 0 ⇒ 初始预测 = 源（I4）—— 合理
`ConvHead.out` 的 weight/bias 都 `zeros_()`（`dit3d.py:130-131`），前向对任意输入输出精确 0（连 dropout/drop_path 的训练态也是 0）；`ICCFlow.predict` 初值 = `build_source` 的结果**逐 bit 相等**（`v=0` 时 Euler 步 `x + 0*dt` 不改变 x）。`test_icc_flow.py:60` 已有该回归。
验证（S5）:`initial velocity: max|v| = 0.0e+00, exactly zero: True`；`initial predict == source (bitwise): True`。

### R10. `timestep_embedding` 手写 —— 合理（Task B）
逐项与 diffusers `get_timestep_embedding` 参考实现数值相等（`allclose=True`）。torch 没有现成正弦时间嵌入，diffusers 不在 `requirements.txt` 里，为 10 行代码引入重依赖不划算；**函数本身合理**（调用点缺 ×1000 是另一个问题，见发现 4）。
验证（S9）:`matches diffusers get_timestep_embedding reference: True`。

### R11. `_groups` / `modulate` / `Mlp` 手写 —— 合理（Task B）
- `_groups`：torch 只有 `nn.GroupNorm(num_groups, ...)` 必须显式给组数，没有"自动选组"API；实现取 `min(8,ch)` 的最大真因子，对所有配置通道（16/32/64/128/256→8，12→6，7→7）都能构造合法 GroupNorm。标准写法，合理。
- `modulate`：一行函数，与 diffusers/DiT 的 `modulate` 同义；无可复用依赖，合理。
- `Mlp`：`fc1→GELU(tanh)→dropout→fc2` 与 DiT 一致；用 `Sequential` 也省不了几行，合理。
验证（S12）:`_groups(16/32/64/128/256)=8, _groups(12)=6, _groups(7)=7`，GroupNorm 均可构造；`Mlp: hidden=32, params=552, out shape (3, 8)`。

### R12. `ConvStem`/`ConvHead`/RoPE 旋转自写 —— 合理（Task B）
- conv 堆叠 + 通道数配置没有 stdlib 等价物（`nn.Sequential` 仍要逐个列层），合理。
- RoPE 旋转：torch 2.13 的 `nn` 命名空间**没有** rotary embedding（`hasattr(nn,'RotaryEmbedding') = False`，全 `dir(nn)` 无 rotary/stochastic 相关）；diffusers 的 `apply_rotary_emb` 只是 1D 频率且未安装；4 轴等分 + 小数时间位置本身就需要自写。合理。**不派发 flash 的注释问题另见发现 12。**
验证（S12）:`torch has any rotary-embedding nn.Module: False`。

---

## 必查不变量裁决

| 不变量 | 裁决 | 证据 |
|---|---|---|
| **I1** 数据层不补帧、缺失历史是 `vol_mask=False` 整块 | **数据层 FAIL（发现 1）/ 模型层 PASS（R6）** | 补零而非重复帧这部分成立（`padded slot absmax=0.0`、`== repeated last frame: False`）；但 `collate` 的 mask 索引写错：短样本 `state=False`、首个 pad 槽 `True`，违反"缺失历史应是 vol_mask=False 的整块空位"。模型层给定正确 mask 时 pad 内容/时间改动输出精确 0 差异。 |
| **I3** 时间 = 真实周数/dt0 小数，不归一化 | **PASS** | `build_positions` 实测 13→3.25、13.5→3.375、1/255→0.25/63.75；全仓库无归一化；数据层 `times` 是真实 float 周数。 |
| **I4** 输出头零初始化 ⇒ 初始速度 0 ⇒ 初始预测 = 源 | **PASS** | `head.out.weight/bias absmax=0`；`max|v|=0.0`（train/eval 皆是）；`predict == source` 逐 bit 相等；`test_icc_flow.py:60` 覆盖。 |

## 10 个怀疑方向逐条裁决

| # | 怀疑 | 裁决 |
|---|---|---|
| 1 | 分轴/分频、half-chunk 还是 interleaved、与 rotate_half 自洽 | **正确**：4 轴各 16 维 = 8 频对；half-chunk；与 rotate_half 参考逐 bit 相等（R1）。`_rotate_half` 函数本身是死代码（发现 11）。 |
| 2 | `apply_rope_4d` 广播 (B,N,A) vs (B,H,N,Dh) | **正确**：cos/sin `(B,1,N,chunk/2)` 与 `(B,H,N,chunk/2)` 广播对齐；2D/3D pos 等价（R2）。 |
| 3 | `build_positions` 空间顺序 vs `flatten(2)` | **正确**：逐项 (t,d,h,w)、w 最快、volume-major，且与 stem flatten/head reshape 一致（R3）。 |
| 4 | `ConvHead` 的 ConvTranspose 层数/分辨率 | **正确**：层数 = log2(patch)（4/3/2），分辨率精确回到输入（R4）。 |
| 5 | patch=8 的 `_n_downs`/enc/dec 长度校验 | **生效**（R5）；patch=1 边界崩 `IndexError`（发现 8）。 |
| 6 | SDPA bool mask True=参与还是屏蔽 | **用对了**：True=keep，单 True 定向实验 + 模型 pad 内容不变性证明（R6）。 |
| 7 | mask 全 False 行是否 NaN | **不 NaN**：SDPA 返回 0、manual 返回均匀平均，二者不等价；模型无 state 槽断言（发现 6）。 |
| 8 | `drop_path` 是否 stochastic depth | **不是**：逐元素 dropout（元素零比例 p²、每样本 3 种残差值、0/64 整块跳过）→ P1（发现 2）。 |
| 9 | `modulate`/adaLN 6 参数拆分顺序 | **正确**：与 DiT 一致（R7）。 |
| 10 | `num_parameters` | **正确**：与手工求和相等（R8）。 |

## Task B：重复造轮子裁决

| 手写的 | 已有实现 | 裁决 | 理由 |
|---|---|---|---|
| `timestep_embedding` | diffusers `get_timestep_embedding` | **合理** | 10 行；diffusers 非依赖；行为逐值一致（R10）。*但调用点缺 ×1000 → 发现 4* |
| `_groups` | `torch.nn.GroupNorm`（无自动选组） | **合理** | 无标准 API；实现选最大 ≤8 真因子，合法（R11） |
| `modulate` | DiT/diffusers `modulate` | **合理** | 一行同义函数，无可复用依赖（R11） |
| `Mlp` | `nn.Sequential(...)` | **合理** | 与 DiT 结构一致，显式类更可读（R11） |
| `ConvStem`/`ConvHead` | 无 | **合理** | conv 堆叠 + 通道配置 + 零初始化，无现成 API（R12） |
| RoPE 旋转 | torch 无 rotary；diffusers `apply_rotary_emb` 仅 1D | **合理** | 4D/小数位置必须自写；与 rotate_half 自洽（R1/R12） |
| `num_parameters` | torch 无计数助手 | **合理** | 标准惯用法，避免物化参数向量（R8） |
| `_rotate_half` | 已有（HF/diffusers 语义） | **P2 死代码** | 定义后完全未使用（发现 11） |
| `RoPE4D` | 自己的 `apply_rope_4d` | **P2 死模块** | 从未被调用（发现 3/11） |

## 未验证备注（不计入统计）

- `rope.py:32-33` docstring 称 half-chunk 对应 diffusers `apply_rotary_emb(use_real=True, use_real_unbind_dim=-1)`。按 diffusers 源码语义，`-1` 是 interleaved real/imag、`-2` 才是 half-chunk，因此该引用疑似写错。本机未安装 diffusers（`diffusers False`）且 `web_fetch` 取 GitHub 失败，**无法在本机实际验证，故不作为发现**；建议复核后把引用改成 `use_real_unbind_dim=-2` 或直接删掉这句。
- 本机无 CUDA（`torch.cuda.is_available() = False`），发现 5（bf16/flash）与发现 12（CUDA flash 派发）中涉及 CUDA 的行为只能从 op schema/等价 CPU 实验推断，已在对应条目中注明。

## 统计

`P0=1 P1=3 P2=9 合理=12`

（P0 为跨文件的数据层 `collate` 发现，存在于被审计的 HEAD；审计期间工作区已被并发修复并经我独立复跑验证正确。若严格只统计我负责的三个文件（全部以 `git diff` 检查确认未被并发修改），则 P0=0 P1=3 P2=9 合理=12。）
