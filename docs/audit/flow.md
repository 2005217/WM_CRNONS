# 流匹配方法与损失审计 · `src/methods/icc_flow.py` + `src/tests/test_icc_flow.py`

- 审计对象：ICC-WM（`D:\WM_NESDE\WM_ICC`）的流匹配源构造、训练损失、采样与自测。
- 审计人：`audit-flow`（子代理）。
- 环境：`D:\ANACONDA\envs\ode\python.exe`（torch 2.13.0+cpu，CPU-only），仓库根目录运行，脚本内 `sys.path.insert(0,'src')`。
- 审计方式：**每个结论都实际跑代码复现**；复现脚本 `D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_flow.py`
  （分 15 个 section，可单独跑：`python _audit_flow.py 1 2 3 ...`）。
- 完整运行日志：
  - 审计起始状态（git HEAD `83e1e37` 快照）：`...\_audit_head_out.txt`
  - 当前工作区快照（2026-12-07 11:02:48）：`...\_audit_current_out.txt`

> ⚠️ **快照说明（重要）**：本次审计期间，仓库被并发修复进程持续修改并提交：
> - 审计开始时 HEAD = `83e1e37`（我用 `git archive HEAD src` 拷到 `_snap_head/` 作为基线）；
> - 审计过程中修复者提交了 `876ecd6`（三轮审计的 P0/P1 修复，含数据契约/骨干/训练循环）与
>   `8fd62e9`（删死代码；**本报告 `flow.md` 也是在这个提交里被一并提交的**，随后我又更新了这一版）；
> - 修复后的当前 HEAD = **`8fd62e9`**。我审计的两个文件在 HEAD 里与我的工作区快照**逐字节相同**：
>   `icc_flow.py` sha256 = `03DA743EC276E265A2DAF2DD9D82B49B7376A993AEA78A13FFA7563B07EA001F`（374 行 / 16458 B），
>   `test_icc_flow.py` sha256 = `7A267AD52B61CBE8500F2F5DB2BA41CF3F527A62BDCCAE8672973D67A7F49ECA`（自审计开始未变）。
>   因此下文“当前快照 = HEAD”的判定对这两个文件成立；`dit3d.py/rope.py/lumiere_pairs.py/train.py/metrics.py`
>   在审计期间被并发修改，我只在“外围观察”里引用它们，不把它们作为本报告的审计对象。
>
> 报告里的“已修复”指修复者在我审计期间/之后合入（主要是 `876ecd6`），我均用 HEAD 基线 vs 修复后快照**双口径复跑复验**。
> 完整证据日志：`...\_audit_head_out.txt`（HEAD=83e1e37 基线）与 `...\_audit_current_out.txt`（= 8fd62e9 内容）。

---

## 0. 不变量结论（先给结论）

| 不变量 | 结论 | 关键证据（均实测） |
|---|---|---|
| **I2** 源 = BioFlow 间隔加权平均；历史只作条件、不污染源 | **源构造 PASS；HEAD 端到端 FAIL（数据管线 bug，已修复）** | 加权源与手算公式 `max\|diff\|=0.0`；把 padding 槽改成 `+1e6/-5e5` 后源逐位不变（`3.9998791…`）；当前快照在 collate 混长 batch 上把 padding 填 1e6，源 `max\|diff\|=0.0`；**HEAD** 同测试 `max\|diff\|=1e6`（见“外围观察 A4”） |
| **I4** 输出头零初始化 ⇒ 初始速度恰为 0 ⇒ 初始预测 = 源 | **PASS** | 任意输入 `max\|v\|=0.0`；`max\|predict−source\|=0.0`；`out.weight.max=0.0`（加权/均值/σ>0 模型均如此） |
| **I5** hinge 位移相对“最后一次观测”，不相对加权源 | **PASS** | 真实 collate 变长 batch：`logged disp = 2.41534e-3 == \|source−last_observed\|`（逐位同）；`last_observed == gather(history, sum(mask)−1)` 差 0.0。修复前亦同口径 |
| **I6** 恒等预测器 `change_correlation` 恰为 0 | **PASS** | 全卷 `[0,0,0,0]`、ROI mask 下 `[0,0,0,0]`；`nrmse==nrmse_anchor` 为 True |

> 补充：I6 的“恒等预测器”指 `pred = anchor`。**零初始化模型不是恒等预测器**（它预测加权源），
> 在单调进展的合成数据上初始 `change_corr = −1.0000`（见 发现 15 的 caveat）——文档里“初始化 = identity floor”的说法不准确。

---

## 1. 发现列表（按严重性排序）

### 发现 1
- **严重性**: P0（算错）
- **位置**: `src/methods/icc_flow.py:329`（HEAD 版 `:313`，`disp = (x1_hat - anchor).abs().mean(dim=(1,2,3,4))`）＋ `src/data_loaders/lumiere_pairs.py::build_e_table`（HEAD 版 `roi_only=True` 默认）
- **类别**: BUG（量纲/口径错配）——**已修复（commit 876ecd6，数据/指标审计轮并发修复；我用双口径复验）**
- **现象**: hinge 的 `disp` 是**全卷** mean\|Δ\|，而 `e_dt` 来自 `build_e_table` 的**ROI 内**中位 \|ΔI\|；两者相差 `1/肿瘤体积占比`。LUMIERE 肿瘤占全卷约 0.3–3%，所以 `e_dt` 比 `disp` 大 30–300×，hinge 在初始化就以 ~e² 量级远大于 CFM，并且可用“整体加常数偏移”满足（不是学到真实变化）。
- **原因**: 两侧 mask 口径不同。修复前的代码里 `e_dt` 中位位移只在 `seg>0` 的 ROI 上取平均（`build_e_table` 的 `roi_only=True`），`disp` 却对 96×96×64 全卷取平均；再配合 `hinge_w=0.1`（HPO 阶段 4 第一轮唯一开启的辅助损失），hinge 项在初始化就压过主损失。
- **验证**（HEAD 口径，`_snap_head`，`python _audit_flow.py 10`；合成“变化只发生在小 ROI”的体积，ROI 占比 0.47%/0.99%/2.06%）：
  ```
  ROI fraction 0.47%: e_dt=0.050000  true |gt-anchor| ROI=0.05000 full=0.000233  e_dt/true_full=215.0x
    init: disp=0.000000 hinge*0.1=0.00025000  loss_cfm=0.00001163  ratio=21.4951x
    hinge_w=0.1: optimal global offset c*=0.00476 vs true change 0.000233 -> overshoot 20.5x
  ROI fraction 0.99%: e_dt/true_full=101.1x ; init 0.1*hinge/cfm=10.1x ; w=0.1 过冲 10.1x
  ROI fraction 2.06%: e_dt/true_full=48.5x  ; init 0.1*hinge/cfm=4.85x ; w=0.1 过冲 5.3x
  degenerate x1_hat = anchor + e_dt -> disp=0.2, hinge=0.0   （真实变化为 0 也能把 hinge 打到 0）
  ```
  另：仓库自带的 `train.py::synthetic_patients` 烟雾数据把 drift 加在**全卷**而不是 ROI，所以烟雾测试看到 `e_dt/true_full≈1.0`，**掩盖**了该 bug（这也是它一直没被测试发现的原因）。
- **建议**: 已修复方向（`roi_only=False`，两侧都全卷）正确；但更推荐 **两边都限制在 ROI**：`disp` 用 `batch['seg']>0` 做 mask，`e_table` 保持 ROI，`hinge_w=0.1` 的量级才合理（见 发现 9）。若维持全卷口径，必须重标定 `hinge_w`。
- **修复后复验**（当前快照）：`e_dt/true_full=1.0x`，`disp` 与 `e_dt` 同口径。**已完成**。

### 发现 2
- **严重性**: P1（静默错）
- **位置**: `src/methods/icc_flow.py:115-119`（HEAD；当前版 `:128-135` 已换实现）
- **类别**: BUG（索引算错）——**已修复（commit 876ecd6 F4；我用双口径复验）**
- **现象**: `build_source(mode='last')` 对“左对齐 + 右 padding”的历史**永远返回 slot 0（最旧的那次扫描）**，而不是最后一次观测。
- **原因**: `rev = valid.flip(1).float().cumsum(1).argmax(1); last = v - 1 - rev`。`cumsum` 在 flipped 序列里**单调不减**，其最大值是 valid 总数且首次到达于最后一个槽，所以 `argmax` 恒为 `v-1`，`last` 恒为 0。正确写法是 `flip().argmax()`（布尔 argmax 取首个 True）或当前的 `sum(mask)-1`。
- **验证**（HEAD 口径，`python _audit_flow.py 1`；history 四个 visit 是常量 1/2/3/4）：
  ```
  mode='last', all 4 valid   -> got visit 1.0     （应为 4.0）
  mode='last', 2 valid slots -> got visit 1.0     （应为 2.0）
  ```
  当前快照同命令：`4.0`、`2.0`、左 padding 夹具也是 `4.0`（`last_valid_index` 已改为 padding-agnostic）。
- **影响**: HPO 阶段 4 的 **arm a（`source=last`，恒等基线对照组）实际跑成了“最旧扫描”基线**；`source_mode='last'` 消融同理。自测 `test_icc_flow.py:41-43` 只查了 shape，所以漏掉。
- **建议**: 已修复。**必须补回归测试**（对 4 个可区分 visit 断言返回值；左/右 padding 两种夹具都测），否则同类错误还会回归。

### 发现 3
- **严重性**: P1（静默错；默认关闭，一旦开启即污染训练）
- **位置**: `src/methods/icc_flow.py:283-290`（HEAD `:267-274`；关键行 `idx = torch.randint(0, v, (b,), device=dev)` 当前 `:288`）
- **类别**: BUG
- **现象**: `source_aug_prob>0` 时，以均匀概率从 **全部 v 个槽** 抽一个历史卷当源，会抽到 padding 槽（全零体积）→ `x0` 变成全零，等价于“从空白生成目标”。
- **原因**: 右 padding 的 padding 槽在 collate 里是零体积；抽到概率恰为 `(v − n_valid)/v`。BioFlow 原文（附录 B.1，Eq.18）明确是 “sampled uniformly from the **available** visits”，即只应在有效槽里抽。
- **验证**（`python _audit_flow.py 2`；B=4, v=4, 历史长度 1/2/3/4，200 次 `training_step`，`forward` 猴补为零以只看源分支）：
  ```
  per-row zero-source frequency over 200 draws: [0.730, 0.475, 0.230, 0.0]
  theory: P(pick padding) = (V-n_valid)/V:     [0.75,  0.50,  0.25,  0.0]
  forced idx=3 (padding for 3 of 4 rows) -> x0 absmax per row: [0.0, 0.0, 0.0, 0.81]
  ```
- **建议**: 只在 valid 槽抽样，例如
  ```python
  p = vol_mask[:, :v].float()
  idx = torch.multinomial(p / p.sum(1, keepdim=True).clamp_min(1), 1).squeeze(1)
  ```
  或复用 `last_valid_index` 的“有效槽均分”思路；并补测试（断言被抽中的槽全部 `vol_mask=True`、且 x0 不可能全零）。当前 config/HPO 都把 `source_aug_prob=0`，所以尚未造成实际训练污染，但这是已实现开关，开了就静默错。

### 发现 4
- **严重性**: P1（理论错误；默认 σ_max=0 时无影响，一旦按 HPO 阶段 4 开启即静默偏置）
- **位置**: `src/methods/icc_flow.py:294-303`（HEAD `:278-287`；`x_tau` 加噪 `:298-299`、`u = x1 - x0` `:300`、MSE `:303`）
- **类别**: 理论错误
- **现象**: 当 `sigma_max>0` 时，路径是随机插值 `z_τ=(1−τ)x0+τx1+σ(τ)ε`，但回归目标仍是 `u = x1−x0`，**缺了 `σ'(τ)ε` 项**；学到的场是 `E[x1−x0 | z_τ(含噪)]`，不是生成该随机插值所需的 velocity `E[ẋ_τ | z_τ]`。而 `predict()` 又是在**干净**输入上做确定性 Euler，训练/推理不一致。
- **原因**: 正确目标是路径时间导数 `ẋ_τ=(x1−x0)+σ'(τ)ε`（σ(τ)=σ_max√(τ(1−τ)) 时 `σ'(τ)=σ_max(1−2τ)/(2√(τ(1−τ)))`）。缺失的正是 score/噪声项；这会让学到的位移**系统性收缩**（identity-collapse 方向）。注：被引用的 I2SB 论文 Eq.(4) 用的也是同一近似（其原文也承认 “residual bias toward small displacements”），所以这不是本地笔误，而是**继承来的理论缺口**；但该文在 latent 空间用 σ_max=1 且配 anti-identity 损失，我们在体素空间 + 确定性 ODE 下没有等价补偿。
- **验证**（`python _audit_flow.py 3`）：
  ```
  max |true dPath/dtau - (x1-x0)|                = 0.17923
  max |true dPath/dtau - (x1-x0+sigma'(t)*eps)|  = 4.3e-11      （数值微分，float64）
  mean |x1-x0| = 0.2508 ;  mean |sigma'*eps| = 0.0627  （τ=0.37，缺项约为主项的 25%）
  实现层：x0 置零、forward 返回精确 u 时 loss_cfm = 0.0（即使 sigma_max=0.3）
         → 证实目标确实与 x_tau 的噪声无关
  Gaussian toy（精确条件期望场 + Euler 积分），噪声训练后的端点位移 / 干净训练：
   归一化尺度 (x0 std=1, Δ std=1)        sigma_max=0.1: 0.9986 ; 0.3: 0.9865
   LUMIERE 尺度 (x0 std=0.15, Δ std=0.02) sigma_max=0.1: 0.9326 ; 0.3: 0.6201  ← 收缩 38%
  ```
  交叉验证：`sigma_schedule='constant'` 时 σ(0)=σ(1)=0.3≠0，训练/推理不一致更严重（当前 config 用 `i2sb`）。
- **建议**: 三条路选一并在文档写明：(i) 保持 `sigma_max=0`（当前默认，最省事，但 HPO arm c 应删除）；(ii) 目标改为 `(x1−x0)+σ'(τ)ε`——注意 i2sb schedule 在端点 σ'→∞，必须换 schedule/用 score 参数化，否则 MSE 无界；(iii) 若要保留“加噪”作为正则，则 inference 也注入同分布噪声（那就是 SDE 采样，必须同时学 score）。当前 `sigma_max: 0.0`（`configs/lumiere.yaml:37`），所以默认训练不受影响；但 HPO_PLAN 阶段 4 的 `sigma_max=0.3` 臂会得到被混淆的结论。

### 发现 5
- **严重性**: P2（健壮性/约定）
- **位置**: `src/methods/icc_flow.py:140-150`（HEAD；当前 `:156-166` 已改）
- **类别**: BUG（隐含假设）——**已修复（commit 876ecd6 F2/F4，新增 last_valid_index；复验）**
- **现象**: `last_observed` 用 `(valid.sum(1)-1).clamp_min(0)`，**只在“左对齐、右 padding”时正确**；一旦 padding 在左侧（测试夹具就是这种写法）就会取到错误的“最后观测”。
- **原因**: 没有断言 padding 约定；`sum-1` 对任意 mask 布局不成立。正确做法是 padding-agnostic 的 `flip().argmax()` / `max(valid_index)`。
- **验证**（HEAD，`python _audit_flow.py 1`）：mask=`[F,T,T,T]`（slot1..3 有效，右边界应取 slot3=4.0）：
  ```
  last_observed with LEFT pad -> got visit: 3.0     （应为 4.0）
  ```
  当前快照：返回 `4.0`（新增 `last_valid_index()`，`build_source(mode='last')` 与 `last_observed` 都改用它）。
- **建议**: 已修复；另建议把该 helper 也用到 `src/train.py:209-210` 和 `src/utils/metrics.py::delta_t_response`（两处仍是 `(valid.sum(1)-1)` 的复制品），否则三处口径可能分叉（当前 collate 保证右 padding，所以只是隐患）。

### 发现 6
- **严重性**: P2（BUG；正常配置下不可达，属“兜底写错”）
- **位置**: `src/methods/icc_flow.py:151`（HEAD `:135`）`a = torch.nan_to_num(a, nan=1.0 / v)`
- **类别**: BUG
- **现象**: 兜底权重用 `1/v`（总槽数）而不是 `1/n_valid`，而且会给 **padding 槽**也分 1/v 的权重；触发时源被 padding 稀释。
- **原因**: NaN 只可能在“整行 logits 全 −inf/NaN”时出现；前面的 `has_any` 已把“全 padding 行”改成全 valid，所以正常路径不可达。但 `source_sigma_b=0`（或 times 含 NaN）时 `sigma=0` → `0/0` → softmax 全 NaN → 兜底生效。
- **验证**（`python _audit_flow.py 1`，`sigma_b=0.0`、slot2 标记为 padding）：
  ```
  sigma_b=0 softmax: [nan, nan, nan, nan]
  nan_to_num(nan=1/v) weights: [0.25, 0.25, 0.25, 0.25]
  -> padding slot weight (slot 2): 0.25
  正确兜底应为 1/n_valid = 0.3333（或干脆退化为 last_observed）
  ```
- **建议**: 删掉这个兜底，改成显式行为：`sigma_b<=0 → raise`；若是“无有效历史”则 `raise` 或用 `last_observed` 退化；并加两条测试。

### 发现 7
- **严重性**: P2（健壮性；生产不可达但会吞掉上游错误）
- **位置**: `src/methods/icc_flow.py:120-123`（HEAD `:107-110`）`has_any = valid.any(...); valid = torch.where(has_any, valid, ones)`
- **类别**: BUG
- **现象**: 整行全 padding 时，静默把所有槽当有效，加权源会给出一个“有值”的输出（而非报错）；`last_observed` 则返回 slot0。
- **原因**: 兜底方向反了——没有有效历史应当立即失败（数据管线 bug），而不是继续算。
- **验证**（`python _audit_flow.py 1`，全 False mask）：
  ```
  all-invalid row weighted -> source: [3.9925, 3.9925, 3.9925, 3.9925]   （4 个槽全被当 valid）
  all-invalid row last_observed -> [1.0, 1.0, 1.0, 1.0]                  （slot0）
  ```
- **建议**: `assert valid.any(dim=1).all()`（或 `raise ValueError`），并加测试。这也正是发现“外围 A4”那种上游 mask bug 会被静默吞掉的原因。

### 发现 8
- **严重性**: P2（参数标定/文档 claim）
- **位置**: `src/methods/icc_flow.py:92`（`sigma_b: float = 0.5` 默认）、`:111-114`（docstring “会变宽成 trajectory average”）、`:146`；`configs/lumiere.yaml:40`
- **类别**: 参数/理论（不是公式错：公式与 BioFlow Eq.(3)-(4) 逐位一致）
- **现象**: 以“周”为时间单位时，`sigma_tar = sqrt(0.5·d_tar)` 约为 1–5 周，而 LUMIERE 访视间隔中位 ~12 周；softmax 权重几乎 one-hot 落在最近一次观测上，**加权源 ≈ 最后一帧**，docstring 说的“平滑轨迹点/会变宽成平均”并不成立。
- **原因**: σ_b 是“时间尺度”型超参（单位同 d_tar 才有 `sqrt(σ_b·d_tar)∝周`）；`0.5`（周）远小于典型间隔，核宽 ~2.4 周 → 相邻访视权重 `exp(−12/2.4)≈0.007`。
- **验证**（`python _audit_flow.py 11`，构造 5 次访视、访视值 1..5 以便看权重）：
  ```
  gaps 12w, horizon 12w  sigma_b=0.5: weights=[0.0001,0.0006,0.0068,0.0789,0.9137] Neff=1.19
  gaps 26w, horizon 26w  sigma_b=0.5: weights=[0,0,0.0007,0.0264,0.9728]           Neff=1.06
  gaps 12w, horizon 12w  sigma_b=12 : weights=[0.058,0.0956,0.1577,0.26,0.4287]    Neff=3.46
  （Neff = 1/Σa²，等于 1 表示“源 = 单次扫描的逐字副本”）
  ```
- **建议**: 把 `sigma_b` 按数据时间单位标定（周尺度建议 10–50，使核宽≈典型间隔）；并在 docstring 注明“σ_b=0.5 在 LUMIERE 周尺度下≈one-hot”。否则 HPO 阶段 4 的 arm a（last）与 arm b（weighted）几乎是同一臂，“源的作用”结论不可解释。

### 发现 9
- **严重性**: P2（设计/参数；若 hinge 是阶段 4 主实验则可视为 P1“静默失效”）
- **位置**: `src/methods/icc_flow.py:310-333`（尤其 `:329` 全卷 `disp`）＋ `build_e_table` 现默认全卷
- **类别**: 设计/参数（修复发现 1 的副作用）
- **现象**: 发现 1 的修复（e 表改全卷）让两侧口径一致了，但全卷均值被 `1/肿瘤占比` 稀释：`e_dt ~ p·e_roi`，而 `hinge=(e_dt−disp)² ~ p²·e_roi²`。`hinge_w=0.1` 时 hinge 项在初始化只有 CFM 的 `w·p ≈ 5e-4~2e-3` 倍，**基本不产生梯度**，HPO 的“hinge 臂”很可能与纯 CFM 无差别。
- **原因**: 同一“ROI vs 全卷”问题的另一种修法（改 e 表）把信号也一起缩小了 1/p；而 hinge 的梯度强度本来就按全卷归一。
- **验证**（当前快照，`python _audit_flow.py 10`，合成局部变化体积）：
  ```
  ROI 0.47%  全卷 e 表: e_dt/true_full=1.0x ; init 0.1*hinge/cfm=0.0005x （修复前 ROI e 表是 21.5x）
  ROI 0.99%  全卷 e 表: init 0.1*hinge/cfm=0.0010x                        （修复前 10.1x）
  ROI 2.06%  全卷 e 表: init 0.1*hinge/cfm=0.0021x                        （修复前 4.85x）
  ```
- **建议**: 首选“两边都 ROI”：`disp = ((x1_hat−anchor).abs() * (seg>0)).sum()/mask.sum()` + `e_table(roi_only=True)`，保留 `hinge_w=0.1`；退而求其次把 `hinge_w` 提到 ~1/p（10–300）。并加一条初始化期的量级测试（`0.1*hinge / cfm` 不允许是 1e-3 量级）。

### 发现 10
- **严重性**: P2（死代码/接口不一致）
- **位置**: `src/methods/icc_flow.py:361-370`（`predict_at(batch, target_week)`）；`src/utils/metrics.py::delta_t_response` 的 docstring 与调用 `:107-119, :160-165`；`src/train.py:229-230`
- **类别**: DEAD/API
- **现象**: `ICCFlow.predict_at` 从未被生产代码调用（`train.py` 用 lambda 调 `predict`）；而 `metrics.delta_t_response` 的文档写 “`predict_at(batch, week)`”，实现却是 `predict_at(b2)`（单参数）——把 `ICCFlow.predict_at` 直接传进去会 **TypeError**。
- **原因**: 两处各写了一份“改 `times[:,-1]` 再积分”的逻辑，签名/职责不一致。
- **验证**（`python _audit_flow.py 6`）：
  ```
  predict_at(week) vs predict(times[-1]=week): max diff 0.0         （逻辑重复、等价）
  delta_t_response(model.predict_at, batch) -> CRASH: TypeError("ICCFlow.predict_at()
      missing 1 required positional argument: 'target_week'")
  delta_t_response(lambda predict, batch) -> OK
  predict_at mutated batch[times]?: False                           （内部 clone，无副作用，OK）
  ```
- **建议**: 删除 `ICCFlow.predict_at`，统一用 metrics 的“改 times 后调 predict”接口（`train.py` 已这么做）；若想保留便利方法，改成 `predict_at(self, batch)` 并更新 metrics 文档。加一条接口一致性测试。

### 发现 11
- **严重性**: P2（健壮性）
- **位置**: `src/methods/icc_flow.py:346-359`（`predict`）、`:116-120`（`build_source` 不校验 shape）
- **类别**: BUG/健壮性
- **现象/验证**（`python _audit_flow.py 12`）：
  - `predict(batch without vol_mask)` → `TypeError("'NoneType' object is not subscriptable")`（`batch.get('vol_mask')` 返回 None，`build_source` 直接切片）。`forward` 本身允许 `vol_mask=None`，接口不一致。
  - `n_steps=0` → `int(n_steps or self.n_infer_steps)` 中 0 是 falsy，**静默跑默认 50 步**（实测 forward 调用 50 次）；`n_steps=-1` → `dt=-1`、循环 0 次，**静默返回源**（0 次）。
  - `times` 传 float64 时 source 输出 float64 → 后续 conv 会 dtype 崩溃（当前 dataset 给 float32，属隐患）。
  - `build_source` 不校验 `vol_mask.shape`（错误 shape 会静默切错列）。
- **建议**: `n_steps = int(n_steps) if n_steps is not None else self.n_infer_steps; assert n_steps>=1`；`predict` 里 `vol_mask is None → raise`（或全 True 重建）；`build_source` 开头 `assert vol_mask.shape == (b, v+1)` 并把 times 转 float32。

### 发现 12
- **严重性**: P2（静默）
- **位置**: `src/methods/icc_flow.py:310`（`if self.hinge_w > 0 and 'e_dt' in batch`）、`:337`（`if self.seg_head is not None and 'seg' in batch`）
- **类别**: BUG（静默跳过）
- **现象**: 开了 `hinge_w>0` 但 batch 没有 `e_dt`（或 `seg_w>0` 但没 `seg`）时，损失**静默退回纯 CFM**，无任何警告；数据管线改坏（改 key 名、collate 丢字段）时训练照跑但少一项监督。
- **验证**（`python _audit_flow.py 12`）：`hinge_w=0.1` + 无 `e_dt` → `log keys ['loss','loss_cfm']`；`seg_w=0.1` + 无 `seg` → 同样。
- **建议**: `if self.hinge_w > 0: raise KeyError('e_dt') if missing`；或在 `__init__` 里记录需要哪些 batch key，`training_step` 首次检查。

### 发现 13
- **严重性**: P2（风格）
- **位置**: `src/methods/icc_flow.py:62`（HEAD `:62` 同样）
- **类别**: 风格
- **现象**: `import math` 从未使用（全文除 import 行外 0 处 `math.`）。
- **验证**: `python _audit_flow.py 12` → `unused imports: math=True`。
- **建议**: 删除。

### 发现 14
- **严重性**: P2（测试缺口——本应拦住 发现 1/2/3/4/6 中的每一项）
- **位置**: `src/tests/test_icc_flow.py`（全 110 行；17 项检查全部通过、exit 0，但）
- **类别**: 测试缺口
- **现象**: 现有 17 项测试全部通过，但**只验证 shape / 有限性 / 弱定性关系**，不 pin 任何关键语义，导致上面多个 P0/P1 漏网。
- **原因/缺口清单**（逐条实测）：
  1. `mode='last'` 只测 **shape**（`test:41-43`）→ 发现 2 的“返回最旧扫描”完全测不出（HEAD 实测返回值 1.0，断言仍通过）。**这是最严重的缺口**。
  2. 加权源只测“比其它 visit 更接近最近的 visit”（`test:45-52`）：在 σ_b=0.5（源≈one-hot）时该断言几乎恒真；没有 allclose 校验公式、σ_b、d_tar，也没有“padding 内容不污染源”的断言（I2 的核心）。
  3. `mask[1,0]=False`（`test:33`）制造的是**左 padding**夹具，而生产 collate 只产生右 padding：夹具验证的是不存在的布局（HEAD 版 `last_observed` 在该夹具下返回错误的 3.0 也没被发现）。
  4. `disp_source`（`test:103-104`）在零初始化下恒为 0（`x1_hat == x0`），这条“相对源位移”断言是**空洞的**；且 `float(tensor with requires_grad)` 触发 warning（应 `.detach()`）。
  5. 无 I6 测试（`change_correlation(anchor,gt,anchor)==0`）。
  6. 无“零初始化下 `predict()==source`”测试（只测了 `training_step` 的 `x1_hat`）。
  7. 无 `sigma_max>0` 的 training_step 测试（`x_tau` 的噪声项、目标缺项、constant schedule 端点非零都不被测）。
  8. `source_aug_prob` / `train_source_noise` 两个分支**从未被执行**：`python -m trace --count --missing src/tests/test_icc_flow.py` 显示 `icc_flow.py` 有 **12 条可执行行未覆盖**，正好是 `source_aug` 全段 6 行 + `train_source_noise` 1 行 + 3 个 `raise`/`constant schedule` 分支 + factory。
  9. 无 `dice_loss` 数值测试（只经 `hinge+seg` 的“有限”检查）；无 `seg_head.n_classes` 一致性测试；无 aux 梯度路由测试（hinge/seg 各自 backward 后 head/stem 的 grad 非零）。
  10. 无 Euler 正确性测试（如常速度场断言 `predict == source + v`；实测 my harness 该断言可做到）。
  11. 无 `predict_at` 与 `metrics.delta_t_response` 接口一致性测试（发现 10 的 TypeError 可以一条测试拦住）。
  12. 没有覆盖 `collate` 的 `vol_mask` 约定（`vol_mask[:, v]=True`、history 左填充计数 = 实际长度）——这正是“外围 A4”P0 逃逸的原因。
- **建议**: 把上面 1/2/4/5/6/7/8/9/10/11 写成断言搬进 `test_icc_flow.py`（参考 `_audit_flow.py` 各 section 的现成写法）；修 bug 与测试必须同一 PR。README 写“16 项”而实际 17 项（小笔误）。

---

## 2. 合理（查过、不算问题）

### 发现 15
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:86-152`（`build_source`）
- **类别**: 合理（I2 源构造）
- **现象/验证**: weighted 分支与手算 BioFlow Eq.(3)-(4) 完全一致：`max|weighted − manual formula| = 0.0`；`weights a=[3.17e-6, 5.52e-5, 7.40e-3, 0.99254]` 与手算一致；`d_tar` 只在 valid 上取 `min`；padding 槽 `masked_fill(-inf)` 后 softmax 权重精确为 0；把 padding 槽的值改成 `+1e6 / -5e5` 源输出逐位不变（`3.9998791…`），当前快照在真实 collate 混长 batch 上把 padding 填 1e6 → 源 `max|diff|=0.0`。**I2 的源构造正确**（HEAD 端到端失败是数据管线 mask bug，见“外围 A4”，已修）。
- **caveat**: 零初始化下 `predict()` 返回的是源而不是 anchor，所以在单调进展数据上初始 `change_corr=−1.0000`（实测），与文档“initial = identity floor（corr=0）”不一致——**这是文档 claim 的问题，不是 I4 违反**（I4 要求“初始预测=源”）。建议把该 claim 改成“initial = 加权源预测器”。

### 发现 16
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:197-247` + `fm_utils/dit3d.py::ConvHead`
- **类别**: 合理（I4）
- **验证**: 新模型任意输入 `max|v|=0.0`；`predict` 与 `build_source` 逐位相同（`max|diff|=0.0`）；`out.weight/out.bias` 全零。零初始化链路（adaLN-Zero + 输出头零初始化）实现正确。
- **注**: 首步只有最后 1×1×1 conv + adaLN 线性层有梯度（backbone blocks 的 qkv 梯度为 0，因 adaLN gate=0）——这是 adaLN-Zero 的预期行为，不是 bug。

### 发现 17
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:310-333`（hinge 的 anchor）
- **类别**: 合理（I5）
- **验证**: 真实 collate 变长 batch（history 长度 [5,1,2,3]、`source_sigma_b=50` 使源≠anchor）：`logged disp = 2.41534e-3`，手算 `|source − last_observed| = 2.41534e-3`，逐位相等；`last_observed == gather(history, sum(mask)−1)` 差 0.0。I5 成立（且与评测/`metrics.delta_t_response` 的 anchor 口径一致）。

### 发现 18
- **严重性**: 合理
- **位置**: `src/utils/metrics.py::change_correlation`（配合 icc_flow 的初始预测口径）
- **类别**: 合理（I6）
- **验证**: `pred=anchor` 时全卷与 ROI mask 都是 `[0.0,0.0,0.0,0.0]`（`num=0, den=eps` 精确为 0）；`nrmse==nrmse_anchor` 相等；`win_rate(identity)=0.0`。注：DESIGN/README 表格里“win_rate 恒等预测器 = 0.5”是错的（严格 `<` 定义下 identity=0），并发修复者已在 metrics.py docstring 里注明，但 `docs/DESIGN.md:199` 与 `README.md:84` 仍写 0.5——文档需同步（不在本文件范围）。

### 发现 19
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:137-139`
- **类别**: 合理（mean 分支）
- **验证**: 与手算“有效槽均值” `max|diff|=0.0`；广播 `(B,V,1,1,1,1) × (B,V,1,D,H,W)` 和 `(B,1,1,1,1)` 除法都正确（C>1 也成立）。

### 发现 20
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:254-262`
- **类别**: 合理（σ 调度）
- **验证**: i2sb：`σ(0)=σ(1)=0`（精确 0.0）、中点最大（0.15）；`clamp_min(0)` 在 τ∈[0,1] 冗余但无害；实测 `x_tau` 噪声项逐样本 std 与 σ(τ) 一致（`[0.1387,0.1085]` vs 调度 `[0.1378,0.1088]`，σ=0 时 `x_tau=τx1` 精确）。σ_max>0 的理论问题见 发现 4，此处只判“调度函数自身”。

### 发现 21
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:346-359`
- **类别**: 合理（Euler 积分）
- **验证**: 左端点 Euler，`n_steps=5` 时实际取 τ=`[0.0,0.2,0.4,0.6,0.8]`，最后一步 `x += v((n−1)/n)·dt` **恰好落在 τ=1**（不是少走一步）；常速度场 `max|pred−(src+2)|=2.4e-7`（浮点精度内精确）。`tau=(n−1)/n` 的疑点不成立。
- **注**: 每次 Euler 步都会重新编码 history（`ICC3DDiT.forward` 内部），这是 backbone 的效率问题（属 dit3d 审计范围），与积分器本身无关。

### 发现 22
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:308`（`x1_hat = x0 + v`）
- **类别**: 合理（一步重建近似）
- **理由**: CFM 的回归目标 `u=x1−x0` 与 τ 无关，所以任意 τ 处 `E[v]≈u`，`x0+v` 是合理的一步估计；且 `x1_hat` 只喂**训练期**辅助头（seg head 推理不用），梯度经 `v` 正常回传（实测 hinge/seg 都能把梯度送到 head/stem/adaLN）。与 50 步推理的差异属二阶近似，可接受。
- **改进（非 bug）**: 若想更贴推理口径，可用 `predict()` 的多步结果喂辅助头，但代价是每步多一次前向，不建议在首轮加。

### 发现 23
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:184-193`（`dice_loss`）、`169-181`（`SegHead`）
- **类别**: 合理（dice）+ 重复造轮子判定
- **验证**: 与显式参考实现（逐类 `1−(2PY+ε)/(P+Y+ε)`、dims=(0,2,3,4) 求均值）**逐位一致**（`max|diff|=0.0`）；与 MONAI `DiceLoss(softmax=True, include_background=True)` 差 `8.08e-5`（仅 `smooth_nr` 默认 1e-5 vs 1e-6）。one-hot/permute/通道维/eps 位置均正确。`n_seg_classes=4` 与 LUMIERE 标签 `{0,1,2,3}`（`lumiere_atlas_to_npy.py` 注释：1=增强 2=坏死 3=水肿）一致；`training_step` 用 `seg_head.net[-1].out_channels` 传 `n_classes`，n_seg_classes=5 时也一致。
- **重复造轮子判定 = 合理**: 10 行实现 vs 引入 MONAI（`requirements.txt` 只有 torch/numpy/PyYAML/scipy/tqdm，MONAI 是 ~200MB 重依赖，且还需自己转 one-hot）。若将来为其他原因引入 MONAI，可换成 `monai.losses.DiceLoss(softmax=True, include_background=False)` 并删本地实现。
- **小建议（P2 级，未单列）**: `target[:,0].round().clamp(0,n−1)` 会把越界标签（如 4、−2）**静默截断**（实测不会报错）——建议 assert `0<=min,max<n_classes`；`include_background=True` 时背景类 Dice≈1 恒被算进均值，建议试 `include_background=False`（病灶类权重更大）。

### 发现 24
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:156-166`（`last_observed`）
- **类别**: 合理（重复造轮子判定）+ 已修复健壮性
- **验证**: 当前实现（`last_valid_index`，`torch.where(valid, idx, −1).max(1)`）与 `torch.gather` 等价（`max|diff|=0.0`）；这本身就是 gather 惯用法，不存在“标准库已有实现”可换。修复后同时兼容左/右 padding，优于 HEAD 的 `sum−1`。唯一剩余问题是 `src/train.py`、`src/utils/metrics.py` 里重复了旧公式（见 发现 5 建议）。

### 发现 25
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:346-359`（Euler）
- **类别**: 合理（重复造轮子判定：torchdiffeq）
- **验证**: 手写 Euler 与 `torchdiffeq.odeint(..., method='euler')` 在状态相关速度场 `v=2−x` 上 `max|diff|=1.19e-7`（同一固定步）；`torchdiffeq` 不在 `requirements.txt` 里（虽然本机装了）；BioFlow 附录 B.3 明确用“fixed-step Euler solver”；本仓库推理不需要 adjoint/自适应步长，`odeint` 还要为 history 条件写闭包、没有收益。**判定合理，不应引入 torchdiffeq**。（WM_CRONOS 用 `odeint_adjoint` 是因为它要在训练里反传 ODE，场景不同。）

### 发现 26
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:86-152`（weighted softmax）
- **类别**: 合理（重复造轮子判定）
- **理由**: “masked logits + `torch.softmax` + 加权求和”就是 BioFlow Eq.(4) 的标准写法，`torch.softmax` 已是库函数，没有更标准的替代；`nan_to_num` 兜底的问题单列为 发现 6，与“重复造轮子”无关。

### 发现 27
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:283-292`（source_aug / source_noise 概念）、`:310-341`（aux 损失梯度）
- **类别**: 合理
- **验证**: 梯度实测：hinge 反传后 `|grad(head.out)|=0.59, |grad(adaLN)|=0.0065, |grad(stem)|=0.078`；seg 反传后 `|grad(head.out)|=4.98, |grad(adaLN)|=0.020, |grad(stem)|=0.169, |grad(seg_head.conv1)|=0.299`；二者都正确经 `x1_hat → v` 回传到骨干（blocks 的 qkv 在零初始化时为 0 是 adaLN-Zero 预期，见 发现 16）。`source_aug`/`source_noise` 的**概念**与 BioFlow Eq.(5)/Eq.(18) 一致（训练期扰动、推理用干净 `S_tar`），只是实现的 padding 抽样有 bug（发现 3）。

---

## 3. 外围观察（不在 `icc_flow.py`/`test_icc_flow.py` 的审计范围，供 lead 归并参考）

- **A4〔P0，已修复（commit 876ecd6 F1，数据/指标审计轮独立发现），我复验〕** `src/data_loaders/lumiere_pairs.py::collate` 的 `vol_mask`：
  HEAD 版写 `vol_mask[i, :vi] = True; vol_mask[i, vi] = True`，而 state 槽是索引 `v`。混长 batch 下：第一个 padding 槽被标成“真实”，state 槽被标成“padding”。
  HEAD 实测（`_audit_flow.py 14`，history 长度 [5,1,2,3]）：
  ```
  collate vol_mask pattern: ['111111', '110000', '111000', '111100']
  state slot vol_mask[:, v] all True?: False
  history real-slot count matches lengths?: False
  I2: garbage (1e6) in padded history slots -> max |source diff|: 1000000.0
  ```
  → **I2 在 83e1e37 口径端到端被破坏**：`build_source` 会把这个 zero-pad 槽当 valid（且其 times=query → dt=0 → 权重≈1），源坍缩到全零体积；同时 state 被 attention mask 掉。修复者的提交信息里还给出了更狠的下游后果：anchor 取到零体积 → 恒等预测器 `change_corr` 实测 0.9668（假阳性）、`win_rate` 变成“击败全零”=1.0。
  当前 HEAD 已修：pattern `['111111','100001','110001','111001']`、state 全 True、计数匹配、garbage 泄漏 `0.0`。**建议 add 一条 collate 单测**（见 发现 14 第 12 条）。
- **I4 文档 claim（未修，仍 open）**：`docs/DESIGN.md:88` 仍写“速度头零初始化 ⇒ 初始 `v≡0`，即起点严格等于恒等预测器”，但零初始化预测的是**加权源**；在 `V≥2` 且 source≠anchor 时初始 `change_corr` 可到 −1（我实测 −1.0000）。建议改写为“零初始化 = 源预测器（velocity=0），与恒等基线不同”。I4 本身（初始预测=源）PASS。
- **`win_rate` 文档（已修）**：`docs/DESIGN.md:199` / `README.md:87` / `HPO_PLAN.md:98` 已同步为“严格 beats-floor，恒等预测器 = 0”（commit 876ecd6）。我复验 `win_rate(identity)=0.0` 与文档一致。
- **`time_scale` 接口**：并发修改后 `ICC3DDiT.__init__` 新增 `time_scale: float = 1000.0`（τ 正弦嵌入缩放）。`ICCFlow.__init__` 尚未暴露/传入该参数（用默认值）。若 HPO 要搜它，需要在 `ICCFlow`/`train.py::build_model` 里透传——属接口跟进，不是 bug。
- **`predict()` 每步重编码 history**：常驻 `ACC3DDiT.forward` 会对 history 做完整 stem 前向（BioFlow 缓存 history token）。这是 backbone 性能问题（dit3d 审计范围），提醒不要把它算在 Euler 实现头上。

---

## 4. 复现命令

```powershell
# 自测（17 项，全过；exit 0）
cd D:\WM_NESDE\WM_ICC
D:\ANACONDA\envs\ode\python.exe src/tests/test_icc_flow.py

# 完整审计（当前工作区快照）
cd D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_snap_icc   # = 11:02:48 的 src 拷贝
D:\ANACONDA\envs\ode\python.exe ..\_audit_flow.py 1 2 3 4 5 6 7 8 8b 10 11 12 13 14 15

# HEAD 口径（git HEAD 83e1e37 的 src 拷贝）
cd D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_snap_head
D:\ANACONDA\envs\ode\python.exe ..\_audit_flow.py        # 不带参数 = 全部 section

# 单测覆盖（stdlib trace）
D:\ANACONDA\envs\ode\python.exe -m trace --count --coverdir <tmp> --missing src/tests/test_icc_flow.py
# → icc_flow.py 12 条可执行行未覆盖（见 发现 14 第 8 条）
```

---

## 5. 统计

- 按严重性（本审计发现的问题，**含审计期间已被并发修复、且复验通过的**）：
  - **P0 = 1**（发现 1：hinge ROI/全卷口径错配；已修复）
  - **P1 = 3**（发现 2：`mode='last'` 返回最旧扫描，已修复；发现 3：`source_aug` 抽到 padding，open；发现 4：σ>0 目标缺 `σ'(τ)ε`，open/理论）
  - **P2 = 10**（发现 5 已修复；发现 6/7/8/9/10/11/12/13/14 = 9 项 open）
  - **合理 = 13**（发现 15–27）
- 当前快照（11:02:48）仍 open：**P0=0，P1=2（发现 3、4），P2=9**。
- 外围（不在本文件范围，不计入）：A4 collate `vol_mask` = **P0**（已被并发修复并复验）；文档 claim 2 处；`time_scale` 接口 1 处。

`P0=1 P1=3 P2=10 合理=13`（其中 P0×1、P1×1、P2×1 已修复复验；当前 open：P0=0 P1=2 P2=9）
