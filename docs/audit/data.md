# ICC-WM 数据加载与评估指标审计报告

> 审计对象：`src/data_loaders/lumiere_pairs.py`、`src/utils/metrics.py`、`src/utils/ema.py`
> （发现 F3/F4 位于 `src/methods/icc_flow.py`，属于跨文件补充，已明确标注，需转给对应负责人）
> 环境：`D:\ANACONDA\envs\ode\python.exe`（Python 3.10.20 / torch 2.13.0+cpu / numpy 2.2.6），CPU
> 仓库：`D:\WM_NESDE\WM_ICC`（本报告只新增本文件，未修改任何既有源码）
> 方法：**全部结论均通过实际运行代码验证**（合成 patient dict / 合成 `np.save` npy / 极小 DiT / 真实 `ICCFlow` 配置 / 真实 `train.py --smoke` 端到端）。

---

## 0. 不变量判决摘要

| 不变量 | 判决 | 证据 |
|---|---|---|
| **I1** 数据层绝不补帧 | **数据层不重复帧 = 通过**（全仓库无 `repeat`/LOCF；`collate` 用 `torch.zeros` 补）；**但"缺失历史必须是 vol_mask=False 的空位" = 不通过**：短行第一个零 pad 槽被标成真实，状态列被标成假 → 与 F1 同一个 bug | F1、S5、S7 |
| **I6-a** `change_correlation` 恒等预测器恰好 0 | **通过**（mask 与无 mask 分支均精确 0.0） | M1 |
| **I6-b** `win_rate` 恒等预测器约 0.5 | **不通过**：严格 `<` 下返回 **0.0**；README/DESIGN 却写 0.5；比恒等好 1e-6 的模型直接 1.0（不连续）。规范本身自相矛盾（括注又说严格 < 应为 0） | F7、M2 |
| **I6-c** `nrmse = sqrt(mse)`，不做范围归一化 | **公式通过**（`mse().sqrt()`；正确 anchor 下恒等预测器 `nrmse == nrmse_anchor`）；**聚合口径与 WM_CRONOS 不完全一致**（mean(sqrt) vs sqrt(mean)，异构 batch 差 20%；mask 分母差 4×） | F12、M5、T4 |

**一句话结论**：数据层"不补帧"的目标达成了，但 `collate` 的 `vol_mask` 状态槽错位（F1）把整条链路污染——flow source 在短历史样本上塌缩成全零、训练 hinge 的 anchor 变成零体积、评估的 `change_corr_roi` 对恒等预测器可高达 0.97（选点指标失效）。另外 `load_split` 与上游 `.npy` 格式不匹配（F5），真实数据训练会直接崩。指标侧 I6-a 通过；I6-b 失败（定义与文档不一致）；I6-c 公式通过但聚合口径需澄清。

---

## 发现 F1

- 严重性: **P0（算错，且违反 I1 的核心要求）**
- 位置: `src/data_loaders/lumiere_pairs.py:199-208`（`collate`；核心是第 206-208 行）
- 类别: BUG
- 现象: 当 batch 内各行真实历史长度不等时（**只要打分起来几乎总是**），短行的第一个全零 pad 槽被标成 `vol_mask=True`，而真正的状态槽（第 V 列）被标成 `False`；随后该假槽的 time 被填成查询时间，`build_source` 的 softmax 给它权重 1.0 → **flow source 塌缩成近乎全零**；训练 CFM 损失变成"从零生成图像"（同 batch 实测 loss_cfm 2.0052 vs 修复后 0.5052，4×）；DiT 的 token mask 把假零体积当历史 key、把状态 token 排除出 key 集合。
- 原因: `collate` 假设"状态槽在当前行紧凑序列的第 vi 位"，但 token 序列实际是**定长**：`history` 右侧补齐到 batch 最大长度 V，`ICC3DDiT.forward` 把状态 token 固定拼在第 V 块（`dit3d.py:333`）。因此正确的契约是 `vol_mask[i, :vi]=True; vol_mask[i, vi:V]=False; vol_mask[i, V]=True`；代码写成 `vol_mask[i, :vi]=True; vol_mask[i, vi]=True`。同时 `times[i, vi:] = s['times'][-1]` 让这个假零 pad 槽的 Δt=0，`build_source`（`icc_flow.py:104-136`）对 Δt=0 的槽给最大权重（σ=sqrt(0.5·eps)=0.0224，其它历史权重 e^-250≈0），于是加权源=假零槽。
  - 只有 `vi == V` 的行（每 batch 中最长的那一行；batch size=1 或所有行等长时）碰巧是正确的（T7 验证）。
- 验证:
  ```
  python _audit_data.py
  S5: row0 vi=1 v=4 vol_mask=[1,1,0,0,0]  (intended: [1,0,0,0,1])
      per-slot |history|max=[1.0, 0.0, 0.0, 0.0]  (slot0 = 真实最后一次扫描; slot1 = 全零 pad)
  S6: train.py style last_idx: row0 -> 1 ; last_observed() per-row |anchor|max: [0.0, 34.0]
      (row0 真实最后一次扫描 |x|max=1.0 -> anchor 取到了零 pad)
  S7: mode=weighted row0 |src_buggy|mean=0.0000 |src_fixed|mean=1.0000 (last real=1.0)
      row0 source weights = [0.0, 1.0, 0.0, 0.0]   <- index 1 is the FAKE zero pad (dt=0)
  python _audit_data2.py
  T3: collate mask : loss_cfm=2.0052 x0 absmean row0=0.0   (row0 real last scan=1.0)
      fixed mask   : loss_cfm=0.5052 x0 absmean row0=1.0
  python _audit_data3.py
  T2b: DiT velocity max|diff| collate-mask vs contract-mask = 0.008696 (row0)
       collate row0 mask=[1,1,0,0,0] -> state block col4 kept? False ; fake pad col1 kept? True
  ```
- 建议: 修 `collate`：
  ```python
  vol_mask[i, :vi] = True
  vol_mask[i, vi:] = False          # 右侧补齐（vi..V-1 全部 False）
  vol_mask[i, v] = True             # 状态槽是第 V 列（序列最后一块）
  # times 的 pad 占位（当前填查询时间）本身无害：mask=False 后 RoPE/softmax 都不该看它；
  # 保持 `times[i, vi:] = s['times'][-1]` 即可，不要再额外改动序列语义。
  ```
  并在 `collate` 增加契约断言：对每行，`vol_mask[:, :V].sum() == 历史长度`、`vol_mask[:, V].all()`、pad 块 `history` 全 0。详见 F10 的回归测试建议。

## 发现 F2

- 严重性: **P0（选点指标算错）**
- 位置: `src/train.py:208-210`（`evaluate` 的 anchor 提取）；被 `src/utils/metrics.py:96-101` 消费
- 类别: BUG（根因 F1）
- 现象: 验证时短行的 `anchor = hist[last_idx]` 取到**全零 pad 体积**（`last_idx = vol_mask[:, :v].sum(1)-1 = vi`）。于是：
  - `change_corr_roi`（选点主指标）退化为 `corr(pred, gt)`：**恒等预测器（pred=anchor_true）实测 0.9668（ROI）/0.9944（全卷）**，而不是 0；
  - `win_rate` 变成"击败全零预测"：实测 **1.0**（应为 0/0.5）；
  - `nrmse_anchor` 变成 `rms(gt)`（0.7292 ROI）而不是 LCI floor（0.1771）；
  - `nrmse` 与 `nrmse_anchor` 不再相等（DESIGN.md:200 声称恒等时相等）。
- 原因: `last_idx = (vol_mask[:, :v].sum(1) - 1)` 仅在每行恰有 vi 个 True 时成立；F1 让短行有 vi+1 个 True。
- 验证:
  ```
  python _audit_metrics.py
  T4 (identity predictor, gt = anchor + tumour change):
    true anchor (intended)    change_corr=0.0000 win_rate=0.0000 nrmse=0.0313 nrmse_anchor=0.0313
    true anchor (intended)[ROI] change_corr=0.0000 win_rate=0.0000 nrmse=0.1771 nrmse_anchor=0.1771
    zero anchor (collate bug) change_corr=0.9944 win_rate=1.0000 nrmse=0.0313 nrmse_anchor=0.5781
    zero anchor (collate bug)[ROI] change_corr=0.9668 win_rate=1.0000 nrmse=0.1771 nrmse_anchor=0.7292
  M8: delta_t_response anchor per row |x|max: [0.0, 1.2]  (row0 real last scan=1.0)
  train.py --smoke 输出（合成数据，短行 anchor 也是 0）:
    [val ep 0] ... nrmse_anchor_full=0.0580 change_corr_roi=0.0021 win_rate_roi=0.7500
  ```
  注：合成数据量级小，`change_corr_roi` 看起来没爆掉；上表 T4 用与真实相近的相关结构放大出危害——对"复制最后一次扫描"的塌缩模型，该指标会给出 0.97，等于把要检测的失败模式评成最优。
- 建议: 修 F1 后此处的 `sum-1` 自然正确；同时把 anchor 提取抽成唯一实现（现存在三份拷贝：`train.py:209-210`、`icc_flow.py:140-150`、`metrics.py:121-125`），统一调用 `icc_flow.last_observed`，并加单测。

## 发现 F3

- 严重性: **P0（静默错；根因 F1，跨文件补充：`icc_flow.py` 不在本次指定文件内）**
- 位置: `src/methods/icc_flow.py:311`（训练 hinge 的 `last_observed(history, vol_mask)`）+ `:313`（`disp` 用全卷 `.abs().mean()`）
- 类别: BUG
- 现象: 短行的 LCI anchor 是**全零体积**，identity hinge 实际在比较 `‖pred‖`（预测的绝对强度）与 `e(dt)`，而不是 `‖pred − 最后一次观测‖`。训练日志的 `disp` 也因此是"预测到零的距离"。合成 batch 实测 per-row：`|anchor|max` buggy `[0.0, 34.0]`，row0 真实 anchor=1.0。
- 原因: 同 F1（`vol_mask` 契约破坏使 `sum-1` 指向零 pad）。另：hinge 的 `disp` 用全卷平均、`e(dt)` 用 ROI 平均，两者支撑不同（见 F6）。
- 验证:
  ```
  python _audit_data.py
  S6: last_observed() per-row |anchor|max: [0.0, 34.0]   (row0 真实最后一次扫描 |x|max=1.0)
  S9: collate mask : loss=0.20374 logs=loss_cfm=0.164918 loss_hinge=0.038818 disp=0.003000
      fixed mask   : loss=0.20417 logs=loss_cfm=0.165348 loss_hinge=0.038818 disp=0.003000
      per-row disp vs buggy anchor: [0.3345, 0.006]   vs true anchor: [0.0, 0.006]
  python _audit_data2.py
  T3: per-row x0 absmean collate=[0.0, 1.1981] fixed=[1.0, 1.1981]
  ```
  （S9/T3 中两种 mask 的 loss_hinge 恰好接近，是因为 buggy 下 "source=0 且 anchor=0" 两个错误互相抵消；一旦 CFM 把预测拉向真实目标，hinge 与真实位移就完全脱钩。）
- 建议: 修 F1；hinge 的 anchor 与 `e(dt)` 的口径统一（见 F6）；单测：用 `collate` 产出的 batch 调 `last_observed` 必须等于"该行最后一张真实扫描"。

## 发现 F4

- 严重性: **P0（算错；跨文件补充：`icc_flow.py`，非本次指定文件，需转给对应负责人）**
- 位置: `src/methods/icc_flow.py:115-119`（`build_source` 的 `mode == 'last'`）
- 类别: BUG
- 现象: `mode='last'` 返回的是**最老**的一次扫描，不是最后一次。右补齐/全真实历史均返回 `history[0]`；左补齐 mask 返回第一个真实扫描。HPO 阶段 4 的 arm a（`source_mode=last`，文档称"恒等基线（对照）"，HPO_PLAN.md:69）实际执行的是"最老扫描基线"。
- 原因: `rev = valid.flip(1).float().cumsum(1).argmax(1); last = v-1-rev` —— 对右补齐的 `[1,1,1,1]`，flip 的 cumsum=`[1,2,3,4]`，argmax=3 → `last=0`。该表达式并不等于"从右数第一个 True 的位置"，正确写法就是 `last = valid.sum(1) - 1`（左 pack 右 pad 约定下）。
- 验证:
  ```
  python _audit_data2.py
  T1: all real [1,1,1,1,1]  -> source value = 1.0   (4 scans are 1,2,3,4; last REAL value in brackets: [1.0,2.0,3.0,4.0])
      right pad (vi=3)[1,1,1,0,1] -> 1.0 (last real 3.0)
      right pad (vi=2)[1,1,0,0,1] -> 1.0 (last real 2.0)
      left  pad (vi=2)[0,0,1,1,1] -> 3.0 (last real 4.0)
  ```
- 建议: `last = valid.sum(1) - 1`（并加 `clamp_min(0)`）；与 `last_observed` 共用同一实现；单测覆盖 `all real / 右补齐 / 左补齐`（左补齐应拒绝，因为全仓库约定是右补齐）。

## 发现 F5

- 严重性: **P1（真实数据启动即崩）**
- 位置: `src/data_loaders/lumiere_pairs.py:40-45`（`load_split`）
- 类别: BUG
- 现象: 真数据 `trn/val/tst_lumiere.npy` 由上游 **`np.save(path, cases, allow_pickle=True)`** 写出（`.npy` 魔法头 `\x93NUMPY`），`load_split` 却用 `pickle.load` → `pickle.UnpicklingError`，训练在 `train.py:155` 之前就崩；`--smoke` 不读文件所以看不出来。
- 原因: 上游三处生成器都用 `np.save`：`WM_CRONOS/src/data_loaders/lumiere_prepare.py:82-84`、`WM_CRONOS/tools/lumiere_register_and_convert.py:334`、`WM_CRONOS/tools/lumiere_atlas_to_npy.py:431`；上游读取用 `np.load(...)[()]`（`WM_CRONOS/src/data_loaders/lumiere_loader.py:56-59`）。`.npy` 对象数组内部虽有 pickle 载荷，但带 numpy 头，不能直接 `pickle.load`。
- 验证:
  ```
  python _audit_data.py
  S0: np.save file first 6 bytes: b'\x93NUMPY'
      load_split(np.save output) -> FAIL: UnpicklingError : STACK_GLOBAL requires str
      np.load(...) -> ndim= 1 dtype= object ; list(arr) gives 1 patient dict(s)
      load_split(true pickle file) -> OK (说明函数只支持裸 pickle)
  python _audit_data3.py
  T9: current load_split -> UnpicklingError
      correct reader: np.load(..., allow_pickle=True) -> ndarray object (1,) ; list(arr) -> 1 patient dict
  ```
- 建议:
  ```python
  def load_split(path):
      arr = np.load(path, allow_pickle=True)
      if isinstance(arr, np.ndarray) and arr.dtype == object:
          if arr.ndim == 0:
              arr = arr[()]
          patients = list(arr)
      else:  # 兼容真正的裸 pickle 文件
          with open(path, 'rb') as f:
              patients = pickle.load(f)
      if not isinstance(patients, list):
          raise TypeError(...)
      return patients
  ```
  同时处理 val 文件缺失（上游 split 为空时不写文件）→ 返回 `[]` 或明确报错。

## 发现 F6

- 严重性: **P1（指标/损失口径错；hinge 目前默认关闭，但 HPO 阶段 4d 要开）**
- 位置: `src/data_loaders/lumiere_pairs.py:58-95`（`build_e_table`，`roi_only=True` 默认；89-92 行）；消费方 `src/train.py:159-160`（不传 roi_only）与 `src/methods/icc_flow.py:313`（全卷位移）
- 类别: 指标口径错（BUG）
- 现象: `e(dt)` 用 **ROI（seg>0）平均绝对位移** 的桶中位数，而 hinge 里被比较的 `disp` 是**全卷平均绝对位移**（`icc_flow.py:313` 的 `.abs().mean(dim=(1,2,3,4))`）。肿瘤区变化远大于背景 → `e(dt)` 比同口径全卷均值大约 `1/f_roi` 倍（f=4/64 时实测 16×；真实 LUMIERE 肿瘤体素占比 1–3% 量级 → 30–100×）。hinge 会被系统性地"永远触发"并把预测往"全卷都大幅变化"推。另有第二层不一致：当 source visit 的 seg 为空时回退到全卷平均（`if roi_only and segs[j].sum() > 0`），同一 Δt 桶里混入两种支撑；且支撑只在**源 visit** 上判断 → 同一个 pair 把 seg 放在不同 visit 会得到不同值（B/C 对照：0.03125 vs 0.5）。
- 原因: `build_e_table` 的 ROI 限制没有在训练/评估的位移侧镜像；seg 缺失时静默回退导致单位混合。
- 验证:
  ```
  python _audit_data2.py
  T5: ROI displacement per pair = 0.5 ; whole-volume displacement = 0.03125 (ROI 4/64 voxels)
      table from A only              : {1: 0.5}
      table from B only (seg_j empty): {1: 0.03125}
      table from C only (seg_k empty): {1: 0.5}
      table from A+B (mixed support) : {1: 0.265625}
      table A+B with roi_only=False  : {1: 0.03125}
  ```
  `train.py:159` 实际调用：`build_e_table(trn, bucket_weeks=..., max_k=...)` → `roi_only=True`。
- 建议: 两边统一。推荐 `roi_only=False`（hinge 的 disp 本来就是全卷），或把训练 hinge 的 disp 也改成 ROI（并跳过 seg 空样本、单独统计覆盖数）。无论哪种，e 表应记录支撑口径并在空 seg 时不静默换单位。

## 发现 F7

- 严重性: **P1（指标定义与文档矛盾，导致与文献 win-rate 不可比）**
- 位置: `src/utils/metrics.py:79-86`（`win_rate`）；文档 `README.md:84`、`docs/DESIGN.md:199`
- 类别: 指标口径错
- 现象: 严格 `<` 使平局算输：恒等预测器 **win_rate = 0.0**（README/DESIGN 写 0.5"按定义"）；预测比 LCI 好 1e-6 时直接 1.0（0/1 跳变，没有 0.5 中点）。I6 的括注（"严格 < 比较下应为 0"）与正文（"应约为 0.5"）自相矛盾，需要定一个约定。
- 原因: `(mse(pred) < mse(anchor)).float().mean()`；`pred == anchor` 时两边逐位相同 → 全 False。
- 验证:
  ```
  python _audit_metrics.py
  M2: identity (pred=anchor)  win_rate full = 0.0000   ROI = 0.0000
      anchor + 1e-6 noise     win_rate full = 1.0000   ROI = 1.0000
      synthetic 1 tie + 2 wins -> win_rate = 0.6667 (ties silently count as losses)
  ```
- 建议: 明确并写进 docstring 二选一：
  - 文献式（恒等=0.5）：`0.5 * (mse_p == mse_a) + (mse_p < mse_a)`（ties 记 0.5）；
  - 或保持严格 `"beats-floor rate"`（恒等=0），同时把 README/DESIGN 的 0.5 改成 0，并说明与 I2SB 的 win-rate（0.38 等）口径差异。
  （改完必须同步更新 HPO_PLAN/DESIGN 的判据表。）

## 发现 F8

- 严重性: **P1（静默给出"完美分数"）**
- 位置: `src/utils/metrics.py:41-44`（`clamp_min(1)`）与 `:52-76`（`numel()<2` → 0；常数变化 → 0）
- 类别: 指标口径错
- 现象: ROI mask 全空时：`mse = nrmse = 0.0`、`change_corr = 0.0`；与无 mask 分支不一致（无 mask 会计算背景误差）。真实数据里 target visit 的 `seg` 全零（术后完全缓解；或 `--no-seg` 转换会写全零 seg，见 `WM_CRONOS/tools/lumiere_atlas_to_npy.py:405`）时，`change_corr_roi`/`nrmse_roi` 会被这类样本污染：`nrmse_roi` 被拉向"完美"，`change_corr_roi` 被拉向 0（两者都是假信号）。1 体素 mask 的 Pearson 无定义，也被静默置 0。
- 原因: `(d*m).sum(1) / m.sum(1).clamp_min(1)` —— 空 mask 相当于把误差定义成 0。
- 验证:
  ```
  python _audit_metrics.py
  M3: no-mask mse      : [2.068184, 1.902804]
      all-True mask mse: [2.068184, 1.902804]  max|diff| = 0.0
      empty mask mse   : [0.0, 0.0]
      empty mask nrmse : [0.0, 0.0]  change_corr: [0.0, 0.0]
      1-voxel mask: mse = [0.00247, 0.16927]  change_corr = [0.0, 0.0]
  ```
- 建议: 空 mask 返回 `nan`（或返回 `(value, valid_count)` 由汇总层剔除），并在 `evaluate` 里统计/打印 empty-mask 样本数；`change_correlation` 对 `numel<2` / 常数变化返回 `nan`（若为 I6-a 必须保持恒等=0，可在恒等判断上特判：pred==anchor 时 0，其它退化情况 nan）。至少不要让空 ROI 以 0 参与平均。

## 发现 F9

- 严重性: **P1（指标定义错；当前未接线，但 HPO 判据表要用）**
- 位置: `src/utils/metrics.py:105-140`（`delta_t_response`；139 行 `b >= a`，124-125 anchor，132-137 循环）
- 类别: 指标口径错
- 现象: `monotone` 用 `>=`，**恒等预测器（copy last scan）位移恒 0 → monotone = 1.0（满分）**，与 DESIGN.md:201/HPO_PLAN §4 "Δτ-response 重复预测器应完全平坦"的意图相反：这个指标把恒等预测器评为最好。另外零初始化 `ICCFlow`（v≡0，物理上"不动"）的位移是 `[0.2502, 0.0009, 0.0121, 0.0526]`、monotone=0.667 —— 因为加权 flow source 随 query time 变化，测到的是 source 漂移而不是学到的动力学。
- 原因: (a) 非严格比较把平局当单调；(b) 位移参考点是真实 anchor 体积，但预测起点（source）本身随查询时间改变，没有消掉 source 漂移。
- 验证:
  ```
  python _audit_metrics.py
  M7: lambda wrapper: horizons [4,8,16,32] displacement [0.250175, 0.000932, 0.012103, 0.052627] monotone 0.6667
      (zero-initialised model = v==0: prediction is just the flow source, which moves with the query time)
  M8: copy-last-real predictor: displacement = [0.0, 0.0, 0.0, 0.0] monotone = 1.0
      delta_t_response anchor per row |x|max: [0.0, 1.2]  (row0 real last scan |x|max=1.0)
  ```
- 建议: (1) 用严格增 + 容差（`b > a + 1e-6`）；(2) 用"同一模型、同一历史、query=last_week 的预测"作为基线 `pred(h) − pred(0)`（或对 source_mode='last' 才用 anchor），以消掉 source 漂移；(3) 报告位移曲线本身而不是单一 monotone；(4) anchor 提取用公共 `last_observed`（F1 修复后自然正确）。

## 发现 F10

- 严重性: **P1（测试缺口——正是它让 F1/F2/F3 存活）**
- 位置: `src/tests/`（只有 `test_attention.py`、`test_icc_flow.py`；无 dataloader/metrics/EMA 测试）；`src/tests/test_icc_flow.py:32-33` 与 `:96-107`
- 类别: 测试缺口
- 现象: 两个现有测试全部 `ALL OK`，但：`collate` 从未被测试；`e_table`/`metrics`/`EMA` 无任何测试；`test_icc_flow.py` 手工造的 batch 用**左 padding**（`mask[1,0]=False`）且第 V 列=True，与 `collate` 的右补齐+状态列约定不一致；它的 hinge 回归测试只验证 `logged disp == status quo`（自洽），而 `last_observed` 的 `sum-1` 在该 mask 约定下取到的也不是真正最后一张（测试碰巧通过）。
- 原因: 测试夹具与真实 collate 产出的 mask 不同构；缺少"契约级"断言。
- 验证:
  ```
  D:\ANACONDA\envs\ode\python.exe src\tests\test_icc_flow.py   -> ALL OK (16 项)
  D:\ANACONDA\envs\ode\python.exe src\tests\test_attention.py  -> ALL OK
  train.py --smoke --max-steps 2（极小配置）-> 9.9 s 端到端跑通（但 val 的短行 anchor 仍是 0）
  ```
- 建议: 新增 `src/tests/test_pairs.py`：
  1. `collate` 契约：每行 `vol_mask[:, :V].sum() == 历史长度`、`vol_mask[:, V].all()`、pad 块全 0、`times[V] == query`；
  2. `last_observed`/anchor 的三处实现一致且等于最后一张真实扫描（用 2 行不等长的 batch）；
  3. `build_source` 的加权源对短行应≈最后真实扫描（这是 F1 的回归钉）；
  4. `build_e_table`/`lookup_e` 口径（含 seg 空、dt<=0、max_k）；
  5. `metrics` 的 I6 三条：恒等 change_corr==0、win_rate 约定、nrmse 公式；
  6. `EMA` warmup/state_dict round-trip。
  并把 `test_icc_flow.py` 的 `mask[1,0]=False` 改成全 True（或使用 `collate` 产出的 batch）。

## 发现 F11

- 严重性: **P1（按文档使用会崩；参数语义不清）**
- 位置: `src/utils/metrics.py:104-140`（docstring 118-119 行写 `predict_at(batch, week)`；136 行实际调用 `predict_at(b2)`）；`ICCFlow.predict_at` 在 `src/methods/icc_flow.py:346-354`
- 类别: BUG（API/文档）
- 现象: 按 docstring 传 `model.predict_at` 会 `TypeError: ICCFlow.predict_at() missing 1 required positional argument: 'target_week'`；实际协议是"callable 只接收 batch，且必须自己读 `batch['times'][:, -1]`"；`target_week` 靠调用方预先改写 `times` 隐式传递（`train.py:229-230` 用 lambda 绕过）。
- 原因: docstring 与实现不同构；函数签名 `delta_t_response(predict_at, batch)` 里 `predict_at` 的契约没有类型/说明。
- 验证:
  ```
  python _audit_metrics.py
  M7: passing model.predict_at directly -> TypeError : ICCFlow.predict_at() missing 1 required positional argument: 'target_week'
      lambda wrapper: ... OK
      batch without "last_week" -> KeyError : 'last_week'   (手工 batch 没有该字段)
  ```
- 建议: 二选一：
  - `delta_t_response(predict_at, batch)` 的 docstring 写清楚"`predict_at(b)` 必须读取 `b['times'][:, V]`（最后一列）作为查询周"；
  - 或改成 `delta_t_response(predict_at, batch)` 内部调用 `predict_at(b2, week)`（显式传 week，与 `ICCFlow.predict_at` 对齐）。
  另：`batch['last_week']` 缺失时给出明确报错信息，或在函数内从 history/times 推导。

## 发现 F12

- 严重性: P2（口径/文档；会把本仓库数字与 WM_CRONOS 表直接对比时误导）
- 位置: `src/utils/metrics.py:47-49`、`:96-99`；聚合 `src/train.py:220-222`
- 类别: 指标口径错
- 现象: 注释称 "Same definition as WM_CRONOS: sqrt(mse)"。WM_CRONOS 的 `nrmse` 是 **先对整 batch 的 MSE 取均值再 sqrt**（`WM_CRONOS/src/utils/validation_utils.py:277-279`），ICC-WM 是 **每个 case 先 sqrt 再平均**（`metrics.py` + `train.py:222`）。Jensen 不等式使两者不同：异构 batch 示例差 **20%**（0.2375 vs 0.2969）。mask 分支更不同：ICC 除以 mask 体素数，CRONOS 是把 mask 乘到 pred/gt 上、除以全体素数（实测 4×）。I6-c 的"sqrt(mse)、不做范围归一化"本身满足 ✓。
- 原因: 聚合层次不同。
- 验证:
  ```
  python _audit_metrics.py
  M5: per-case MSE: [0.01, 0.09, 0.0025, 0.25]
      ICC-WM  mean(sqrt(mse_i)) = 0.2375
      CRONOS  sqrt(mean(mse_i)) = 0.296859 -> relative gap 20.00%
      masked MSE: ICC-WM (divide by ROI count) = 0.02122 ; CRONOS-style (zero + full denominator) = 0.005305 ratio 4.000
  ```
- 建议: docstring 改成"per-case RMSE then mean over cases（与 `tools/audit_lumiere_npy.py:164` 一致）"；若要和 CRONOS 表对数字，另提供 pooled `sqrt(mse.mean())` 版本并在报告中注明。

## 发现 F13

- 严重性: P2（边界行为可能导致 hinge 静默失效/低估）
- 位置: `src/data_loaders/lumiere_pairs.py:98-104`（`lookup_e`）
- 类别: BUG（边界）
- 现象: 空表 → 返回 0.0（hinge 静默关闭）；`dt` 超出最大桶 → 取"最近桶"的值（表只有 `{0:0.05}` 时 `dt=200` 也给 0.05，严重低估长随访位移）；负 dt 被 clamp 到桶 0；桶值不单调时按桶原样返回。
- 原因: `nearest = min(keys, key=lambda k: abs(k-b))` 没有区分"外推"与"插值"，也没有覆盖告警。
- 验证:
  ```
  python _audit_data2.py
  T6: e_table={} dt=10.0 -> 0.0   (bucket=1)
      e_table={0: 0.05} dt=200.0 -> 0.05   (bucket=25)
      e_table={0: 0.05, 1: 0.3} dt=200.0 -> 0.3
      e_table={0: 0.05, 5: 0.8} dt=39.0 -> 0.8 (bucket=4)
      e_table={0: 0.2, 1: 0.1, 2: 0.4} dt=12.0 -> 0.1
  ```
- 建议: 表为空时 raise 或返回 NaN；超出 `max(keys)` 时用边界桶并 `warnings.warn`（或对 e 做单调化 `np.maximum.accumulate`）；train 时把 e_table 的 key 范围和 val dt 范围打日志。

## 发现 F14

- 严重性: P2（配置陷阱，静默空数据集 / 无限历史）
- 位置: `src/data_loaders/lumiere_pairs.py:145`、`:150`、`:154-157`
- 类别: BUG（健壮性）
- 现象: `max_k < min_history` 时 `len(hist) < min_history` 把所有样本丢掉 → `len(ds)=0` **无任何报错**；`train.py` 的 `steps_per_epoch = max(1, len(dl_trn))`（train.py:182）使 epoch 循环"空转"，照样每轮跑验证并存 checkpoint（模型完全未训练）。`max_k=0` 被 `(max_k or k)` 当作无限（等价 None），静默改变语义。
- 原因: `__init__` 未校验参数关系；空数据集未检查。
- 验证:
  ```
  python _audit_data.py
  S2: protocol=all min_history=1 max_k=6: len=15 reference=15 match=True
      protocol=last min_history=1 max_k=6: len=4  reference=4  match=True
      max_k=0 -> max history 8 -> max_k=0 silently means UNLIMITED (same as None)
      min_history=3 && max_k=2 -> len = 0 (silently empty, no warning)
  ```
  （结论：`targets=range(min_history,n)` 与 `hist=range(max(0,k-max_k),k)` 本身是正确的；"误杀"只发生在 `max_k < min_history` 这一非法组合，以及 `max_k=0` 的隐式无限。）
- 建议: `if max_k is not None and max_k <= 0: raise ValueError`；`if max_k is not None and max_k < min_history: raise ValueError`；`__init__` 末尾 `if not self.index: raise ValueError('empty dataset, check protocol/max_k/min_history')`；`train.py` 对 `len(dl_trn)==0` 直接报错。

## 发现 F15

- 严重性: P2（真实数据有重复周/坏时点时会静默半错）
- 位置: `src/data_loaders/lumiere_pairs.py:48-54`（`patient_visits` 排序）、`:142-158`（index）、`:180`（dt）
- 类别: BUG
- 现象: 同周重复的实际顺序 = dict 插入序（acquisition 顺序无法从 week 推断；交换插入序就交换历史顺序）；dataset 会为同周 pair 生成样本（`dt=0`），并从 e 表 bucket 0 拿到**非零**的 `e_dt`；而 `build_e_table` 明确跳过 `dt <= 0`（line 86-87）→ 两处口径不一致。float 周数被 `int()` 静默截断（10.7→10）。
- 原因: `rows.sort(key=lambda r: r[0])` 只按周排序（稳定排序 = 插入序）；dt 只跳过 `dt<=0` 的 e 表估计，dataset 未跳过。
- 验证:
  ```
  python _audit_data.py
  S1b: duplicate weeks -> weeks: [10, 10, 20]; tie order follows insertion; same two scans, insertion swapped -> first is img_b -> True
  S2 : duplicate-week patient index: [(0, 1, [0]), (0, 2, [0, 1])]
       sample0 (target=week10, history=week10): times=[10.0, 10.0] dt=0.0 e_dt=0.0
  python _audit_data2.py
  T5: dataset still emits the dt=0 pair with e_dt = 0.25 (looked up in bucket 0)
  S1d: float week 10.7 -> int(): [10]
  ```
- 建议: 排序键改成 `(week, acq_index)`（保留 acquisition 序）；dataset 对 `dt<=0` 的 pair 跳过（或合并同周为一张）；week 校验为整数。

## 发现 F16

- 严重性: P2（判据表声称使用、实际从不产生数据）
- 位置: `src/train.py:198-231`（`evaluate(..., do_dtime=False)` 默认）、`:258`（调用处不传 `do_dtime`）、`:260-261`（打印只保留 `isinstance(v,float)`）
- 类别: 测试/日志缺口
- 现象: `delta_t_response` 在训练主循环中**永不执行**；即使手动 `do_dtime=True`，它返回 dict，打印过滤会跳过，只在 checkpoint 的 `val` 里留痕；HPO_PLAN §4 却把 "Δτ-response 单调性 →1" 列为判据。
- 原因: 默认开关 + 打印过滤。
- 验证: 阅读 `train.py:198-231/258-262` + `_audit_metrics.py M10`（`_as_flat` 出现 1 次仅定义）；`--smoke` 输出里没有 `dtime` 字段。
- 建议: 启用 `do_dtime` 并把 `displacement` 逐点打印/写日志；或从 HPO 判据表删除该条。

## 发现 F17

- 严重性: P2（死代码/哑参数）
- 位置: `src/data_loaders/lumiere_pairs.py:108-117`（`PairSample`）、`:131`/`:140`（`crop`）；`src/utils/metrics.py:32-36`（`_as_flat`）、`:126-128`（`if anchor.shape[1] != hist.shape[2]: pass`）
- 类别: 风格
- 现象: `PairSample` 从未使用；`crop` 被接收/保存但 `__getitem__` 从不裁剪（`crop=64` 时 target 形状不变，静默 no-op）；`_as_flat` 仅定义未被调用；`metrics.py:126-128` 是空分支。
- 验证: `python _audit_data3.py T8`：`PairSample named anywhere besides its definition: False (occurrences: 1)`；`crop=64 accepted ... but target spatial shape is (1, 6, 6, 4) -> crop is a silent no-op knob`；`_audit_metrics.py M10: _as_flat occurrences: 1`。
- 建议: 删除，或把 `crop` 真正接线（并在 config 里暴露）。

## 发现 F18

- 严重性: P2（脏数据时的崩溃模式不友好）
- 位置: `src/data_loaders/lumiere_pairs.py:40-54`（`load_split`/`patient_visits`）
- 类别: BUG（健壮性）
- 现象: 上游 `LumiereDataset` 会过滤"空图 / seg 空 / 字符串时间"的患者（`WM_CRONOS/src/data_loaders/lumiere_loader.py:61-80`，注释明说"原始数据里有空图像，需要过滤掉"）；ICC-WM 完全没有校验：字符串周 `'10'` 会被 `int()` 接受（与上游"字符串时间=非法"的行为不一致），`'W10'` 直接 ValueError，size-0 图像在后续 `np.stack`/collate 崩，4 元组 visit 解包崩。
- 原因: `patient_visits` 无条件 `int(week)`/`np.asarray`，`LongitudinalPairs` 只检查 visit 数量。
- 验证:
  ```
  python _audit_data.py
  S1c: string week 'W10' -> ValueError (int('W10'))
  S1d: float week 10.7 -> int(): [10]
  S1e: size-0 image -> 在混合 batch 的 collate 形状不匹配处崩（单个样本时静默通过）
  ```
- 建议: 加载时镜像上游校验（空数组、非数值 week、非三元组），跳过并计数打印；或至少 `int(float(week))` + 明确异常信息。

## 发现 F19

- 严重性: P2（文档声称与 I2SB 协议相同，实际不同）
- 位置: `src/data_loaders/lumiere_pairs.py:19-26`（模块 docstring）
- 类别: 文档/口径
- 现象: 代码的 `protocol='all'` = "每个 target visit k>=1 一个样本，history=前 min(k,max_k) 个 visit"，样本数 = Σ(n−1)，没有 Δt 下限（相邻 8 周也训）；docstring 称"which is what the I2SB longitudinal paper does (1,229 subjects → 8,499 pairs)"。上游调研（`WM_CRONOS/docs/HISTORY_COND_SURVEY.md:127`）记录的 I2SB 构造是**所有有序就诊对（Δt≥6 月）**，两者不是同一协议，8499 这个数也不能由本代码推出。
- 原因: 注释把"每个 later visit 一个样本 + 历史窗口"与"所有有序对（Δt 下限）"混为一谈。
- 验证: `python _audit_data3.py T10`：`patient with 2 visits -> 1 samples (n-1=1)`；`3 visits -> 2`；`5 visits -> 4`；`8 visits -> 7`（每个 later visit 恰好 1 个样本）。
- 建议: 修正注释：说明本协议 = "last-visit-anchored multi-history targets, no Δt floor"；若要复刻 I2SB，需要另加 `min_dt` 与"target 可为任意后续 visit"的采样器，并用真实数据重新核对样本数。

## 发现 F20

- 严重性: P2（重复造轮子，但可接受）
- 位置: `src/utils/ema.py:10-29`
- 类别: 重复造轮子
- 现象: 自写 EMA 20 行；`torch.optim.swa_utils.AveragedModel(model, avg_fn=..., use_buffers=False)` 等价（配合 priming 后 50 步 max|param diff| = 5.96e-8），且自带的 `state_dict` 含 `n_averaged`、支持 device 迁移、`use_buffers`。
- 原因: 可能为了显式 warmup 公式与最小依赖而自写。
- 验证:
  ```
  python _audit_ema.py
  E2: after 50 identical updates: max|param diff| = 5.960e-08, max|buffer diff| = 0.000e+00
      custom EMA line count: 20 ; replaceable by AveragedModel in ~5 lines
  E1: AveragedModel.update_parameters source printed (torch 2.13.0+cpu), avg_fn 收到 num_averaged
  ```
- 判定: **重复造轮子但可接受**（代码短、语义清晰、无额外依赖、warmup 可读）。若要判"合理"需补上 F21 的 checkpoint 语义；否则建议直接换 `AveragedModel`。

## 发现 F21

- 严重性: P2（resume 时 EMA 历史会被清掉；当前仓库没有 resume 代码，所以暂不触发）
- 位置: `src/utils/ema.py:28-29`（`state_dict` 只返回 shadow 的 state；无 `load_state_dict`；无 `n_updates`）
- 类别: BUG
- 现象: `state_dict()` 只有 shadow 的权重，没有 `n_updates`；`train.py:265-267` 保存 `'ema': ema.state_dict()`，若将来 resume 时把这份 state 加载进一个新 EMA，`n_updates` 从 0 重新 warmup：**第一次 update 就位移 0.1079**（d = 2/11 = 0.182），而按 2000 步后的正确 d≈0.9955 应几乎不动 → 82% 的 EMA 历史一步被覆盖。另外 `state_dict()` 返回的是 shadow 参数的**活引用**（更新后之前拿到的 dict 张量值也变），不是快照。
- 原因: 计数器与参数分离且未持久化；没有 load 接口。
- 验证:
  ```
  python _audit_ema.py
  E3: state_dict entries: 9 ; contains n_updates? False
       EMA methods: ['state_dict', 'update']
       AveragedModel.state_dict contains n_averaged: True
       after 2000 updates: e1.n_updates = 2000
       resume-then-one-update moves the shadow by max 1.079e-01 (d=2/11=0.182); continuing at n=2000 would use d~0.995525 -> EMA history is 82% overwritten
       state_dict() returns live tensors (not a snapshot): changed after update = True
  ```
- 建议: `state_dict() -> {'shadow': self.shadow.state_dict(), 'decay': self.decay, 'n_updates': self.n_updates}` 并加 `load_state_dict`；或改用 `AveragedModel`（自带 `n_averaged`）。

## 发现 F22

- 严重性: P2（效率）
- 位置: `src/utils/ema.py:13`（`copy.deepcopy`）、`:22-26`（逐参数 python 循环）
- 类别: 效率
- 现象: 配置模型（width 384 / depth 6 / 96³）实测 **22,670,801 参数 = 90.7 MB fp32**，EMA 额外常驻同样大小 shadow（+AdamW 状态 ~181 MB）；每步 `update` 在 CPU 上 **14.29 ms**（20 次平均；foreach 版 18.54 ms 更慢，说明不是 Python 循环的锅，是内存带宽）。checkpoint 同时存 `model`+`ema`，文件翻倍。
- 原因: 标准 EMA 代价；deepcopy 初始化一次性成本 0.04 s。
- 验证:
  ```
  python _audit_ema.py
  E5: ICCFlow(config) params = 22,670,801 (90.7 MB fp32), buffers = 0; construction 0.2s
      EMA.__init__ deepcopy time = 0.04s; permanent extra memory = 90.7 MB params (+ optimizer AdamW state ~181.4 MB)
      EMA.update() per-step (per-parameter python loop) = 14.29 ms
      foreach variant per-step = 18.54 ms (0.8x faster)
  ```
- 建议: 无需改实现；但可在 val 时只保留一份（`model` 与 `ema` 二选一存 checkpoint），并考虑每 N 步才 update EMA（warmup 期意义不大）。

## 发现 F23

- 严重性: 合理
- 位置: `src/data_loaders/lumiere_pairs.py:163-166`（`__getitem__` 每次重新 `patient_visits`）
- 类别: 合理（不是 O(全部患者)）
- 现象: 每次取样只解析**该患者自己的** visit 列表（`self.patients[pi]`），不是全部患者；实测 per-item 耗时与数据集大小无关（N=8/400/2000 患者时 ~22–23 µs），真实 96×96×64、8 visits 的历史样本 2.74 ms/次，其中重复 `patient_visits` 仅 4 µs（0.15%）。`__init__` 里对全体患者解析一次（400 患者 28.7 ms）。
- 原因: 疑似"O(全部患者)"来自误读；实际是 O(该患者 visit 数)。
- 验证:
  ```
  python _audit_perf.py
  N=   8 patients x 4 visits | getitem 22.1 us | patient_visits 2.4 us (10.9%)
  N= 400 patients x 4 visits | getitem 23.5 us | patient_visits 2.0 us ( 8.4%)
  N=2000 patients x 4 visits | getitem 23.1 us | patient_visits 1.8 us ( 7.6%)
  realistic 96x96x64, 8 visits: getitem 2.74 ms | patient_visits 4.0 us (0.15%)
  ```
- 建议: 无可改；若想更干净可缓存 `self._visits = [patient_visits(p) for p in patients]`（`__init__` 已解析过，注意 num_workers>0 时的内存复制/COW）。

## 发现 F24

- 严重性: 合理
- 位置: `src/data_loaders/lumiere_pairs.py:175-178`（`hflip`）
- 类别: 合理
- 现象: `hflip` 只翻最后一维（W 轴），且 **history / target / seg 用同一随机开关同时翻**；`times` 不变。空间标签（坏死/强化/水肿）无左右特异性，LUMIERE 在参考空间做全局镜像属合法增强。
- 原因: 一致性正确 —— 图像与 seg 同步翻转。
- 验证:
  ```
  python _audit_data.py
  S4: flip actually happened within 200 calls: True
      history == orig.flip(-1): True  target == orig.flip(-1): True  seg == orig.flip(-1): True  times unchanged: True
  ```
- 建议: 无需修改。

## 发现 F25

- 严重性: 合理
- 位置: `src/utils/metrics.py:52-76`（`change_correlation`）
- 类别: 合理
- 现象: 恒等预测器精确 0（I6-a 达成），mask 分支逐样本循环与 numpy corrcoef 数值一致（7.7e-8），无 mask 向量化分支与"全 True mask"分支逐位相同；常数预测变化返回 0（而不是 nan）是为满足 I6-a 的刻意选择。与参考实现 `WM_CRONOS/tools/audit_lumiere_npy.py:173-187` 的 nan 行为不同，但用于滑动平均时 nan 会污染均值，当前选择可接受。
- 原因: 逐样本计算 Pearson 需要 per-case，循环合理。
- 验证:
  ```
  python _audit_metrics.py
  M1: identity (pred=anchor) change_corr (no mask) = [0.0, 0.0, 0.0] ; (ROI) = [0.0, 0.0, 0.0]
  M4: all-True-mask loop vs vectorised max|diff|: 0.0 ; ROI loop vs numpy.corrcoef max|diff|: 7.66e-08
  ```
- 建议: 在 docstring 里注明"退化（常数变化）返回 0 是刻意选择"，避免与 nan 口径混淆。

## 发现 F26

- 严重性: 合理
- 位置: `src/utils/metrics.py:89-102`（`summarise`） vs `src/train.py:214-223`
- 类别: 合理
- 现象: `summarise` 返回 6 个 key，`train.py` 聚合逻辑为 `f'{key}_{full|roi}'`，选点键 `change_corr_roi` 存在且被使用（train.py:262），无缺失/拼写不一致；`out['win_rate']` 与 `win_rate_full` 重复但无害。`delta_t_response` 返回 dict 被打印过滤器跳过（见 F16）。
- 原因: key 命名自洽。
- 验证:
  ```
  python _audit_metrics.py
  M6: summarise keys: ['nrmse','nrmse_anchor','mse','mse_anchor','change_corr','win_rate']
      aggregated keys: [... 'change_corr_full',..., 'change_corr_roi', ..., 'win_rate']
      train.py selection key change_corr_roi present: True
  ```
- 建议: 无需修改（若要精简，去掉重复的 `win_rate`）。

## 发现 F27

- 严重性: 合理
- 位置: `src/utils/metrics.py:47-49`（`nrmse`）
- 类别: 合理
- 现象: `nrmse = sqrt(mse)`，没有做数值范围归一化；正确 anchor 下恒等预测器 `nrmse == nrmse_anchor`（T4 行 1-2），与 I6-c 一致。
- 原因: 与 WM_CRONOS 的公式一致（仅聚合层次不同，见 F12）。
- 验证: `python _audit_metrics.py`：T4 `true anchor` 行 `nrmse=0.0313 nrmse_anchor=0.0313`（ROI 0.1771/0.1771）。
- 建议: 无需修改；F12 已记录聚合口径差异。

## 发现 F28

- 严重性: 合理
- 位置: `src/utils/ema.py:22`（`d = min(decay, (1+n)/(10+n))`）
- 类别: 合理
- 现象: 这就是 torch_ema / fastai 的标准 warmup 公式（n=1→0.1818，n=10→0.55，n=1000→0.9911，达到 0.999 需要 n≈8989 步）。按 HPO_PLAN 的时间预算（约 400 对/epoch、batch=2 → 200 step/epoch；60–100 epoch ≈ 12k–20k 步），**大部分训练时间都处于 warmup**，EMA 平滑度达不到 0.999 的设定，且前 10 步 shadow 几乎就是当前模型。这不是 bug，但与"warmup 后长期平滑"的预期有偏差。
- 原因: 标准公式在大 decay 下 warmup 很长。
- 验证:
  ```
  python _audit_ema.py
  E1: 1->0.181818 ... 1000->0.991089 ; warmup reaches decay=0.999 only at n ~= 8989 steps
  E4: step 1/10/100/1000/2000 |shadow-model|max = 5.25e-04/1.57e-03/6.88e-03/1.84e-02/3.25e-02
  ```
- 建议: 保持公式（合理），但可暴露 `warmup_steps` 或改用更短 warmup（如 1000 步），并在 HPO 日志里记录实际 `n_updates`，避免误读"EMA 已平滑"。

---

## 附：验证脚本与日志

所有脚本在 workspace（不在仓库内）：
`D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\` 下的
`_audit_data.py`、`_audit_data2.py`、`_audit_data3.py`、`_audit_metrics.py`、`_audit_ema.py`、`_audit_perf.py`，
运行日志同名 `.log`；`_audit_train_smoke.log`（`train.py --smoke` 端到端）。

统一运行方式（在 `D:\WM_NESDE\WM_ICC` 下）：
```powershell
$env:PYTHONIOENCODING='utf-8'
D:\ANACONDA\envs\ode\python.exe "D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_data.py"
D:\ANACONDA\envs\ode\python.exe "D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_data2.py"
D:\ANACONDA\envs\ode\python.exe "D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_data3.py"
D:\ANACONDA\envs\ode\python.exe "D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_metrics.py"
D:\ANACONDA\envs\ode\python.exe "D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_ema.py"
D:\ANACONDA\envs\ode\python.exe "D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_perf.py"
D:\ANACONDA\envs\ode\python.exe src\train.py --config "<workspace>\_audit_tmp_cfg.yaml" --smoke --max-steps 2
D:\ANACONDA\envs\ode\python.exe src\tests\test_icc_flow.py     # ALL OK（未覆盖本报告问题）
D:\ANACONDA\envs\ode\python.exe src\tests\test_attention.py    # ALL OK
```

## 附：任务书中 1–16 条怀疑点逐一结论

| # | 怀疑点 | 结论 |
|---|---|---|
| 1 | `patient_visits` 同周重复 | 排序稳定=dict 插入序，acquisition 顺序不可从 week 恢复；dataset 生成 dt=0 样本并给非零 e_dt（F15） |
| 2 | `__init__` 索引构造 / `protocol='last'` / `min_history` | 索引与"每个后续 visit 一个样本"的语义**正确**（15/15、4/4 对齐参考实现）；`'last'`=每人一个样本 ✓；`min_history` 仅在 `max_k<min_history` 时静默清空数据集（F14） |
| 3 | `__getitem__` O(全部患者) 重复解析 | **不是**；per-item 与 N 无关，真实体积下重复解析仅 0.15%（F23，合理） |
| 4 | `hflip` 只翻 W 轴、seg 也翻 | **正确**；image/target/seg 同步翻（F24，合理） |
| 5 | `collate`：pad 时间=查询时间 / 状态槽 True / 零 pad | **这里是最严重 bug**：状态槽应在第 V 列、pad 块应 False；当前错位 + 假零槽时间=查询时间 → 源塌缩（F1）；单看"零 pad 不复制帧"符合 I1 的第一层 |
| 6 | `build_e_table`：`src=max(0,k-max_k)` / ROI-only / 位移 | `src` 语义正确；**ROI-only 与 hinge 全卷位移不同口径、seg 空时混单位、支撑只看源 visit**（F6） |
| 7 | `lookup_e` 最近桶兜底 | 空表→0（hinge 静默关闭）、远 dt 外推低估（F13） |
| 8 | `mse`/`nrmse` mask 与无 mask 口径 | 全 True mask 与无 mask 完全一致 ✓；**空 mask → 0 假完美分**（F8）；nrmse 聚合与 CRONOS 不同（F12） |
| 9 | `change_correlation` 两分支正确性 | **正确**：identity 精确 0，mask 循环与 corrcoef 差 7.7e-8，两分支全 True 时逐位相同（F25，合理） |
| 10 | `win_rate` 严格 `<` | 恒等=**0**，不是 0.5；平局算输、不连续；文档与 I6 括注自相矛盾（F7） |
| 11 | `summarise` key 与 `train.py` 消费 | **一致**（F26，合理）；但 dtime 是 dict，不会被打印（F16） |
| 12 | `delta_t_response` | anchor 取法本身正确（mask 正确时）；**可调用签名与 docstring 不符**（F11）；`monotone` 用 `>=` 使恒等=1.0，且没消掉 source 漂移（F9）；`last_week` 来自 collate（正确），但手工 batch 缺字段会 KeyError |
| 13 | `EMA.update` warmup 公式 | 标准公式，**合理**；但按 HPO 预算 warmup 偏长（F28） |
| 14 | `EMA.shadow` deepcopy 代价 | 配置模型多 90.7 MB + 14.3 ms/step（CPU），checkpoint 翻倍（F22） |
| 15 | `state_dict` 缺 `n_updates` | 缺；resume 会重启 warmup，一步覆盖 82% 历史；返回活引用（F21） |
| 16 | vs `AveragedModel` | **重复造轮子但可接受**（avg_fn 等价 5.96e-8），换掉可顺带解决 F21（F20） |

## 附：Task B「重复造轮子」判定汇总

| 自写实现 | 标准替代 | 判定 |
|---|---|---|
| `EMA` | `torch.optim.swa_utils.AveragedModel(avg_fn=..., use_buffers=False)` | 重复造轮子但可接受（F20）；替代后自带 `n_averaged` 可修 F21 |
| `mse` | `F.mse_loss(reduction='none')` | **合理**（需要 per-case 均值 + mask 语义；`F.mse_loss` 无法一次给出 per-case masked mean） |
| `nrmse` | `sqrt(mse)` 一行 | 合理（无重复；只是聚合口径需注明，F12） |
| `patient_visits` 排序/分组 | `itertools.groupby` | **合理**（groupby 要求已排序且不提供数组；需要 `np.asarray(float32)` 与排序，自写更直接） |
| `lookup_e` 最近桶 | `bisect` | 合理（表 ≤ ~13 个 key，`min` 完全够；bisect 不能解决外推语义问题，F13 是语义而非实现） |
| `_as_flat` | — | 死代码，建议删除（F17） |

---

## 附：建议修复顺序（按影响排序）

1. **F1 `collate` vol_mask 契约**（一行级修复）→ 重跑 smoke，确认 `last_observed == 最后一张真实扫描`；补 F10 的契约测试。
2. **F5 `load_split` 改 `np.load(..., allow_pickle=True)`**（否则真实数据根本跑不起来）。
3. **F4 `build_source(mode='last')`**（HPO stage4 arm a 是"恒等基线"，现在是"最老扫描"）。
4. **F2/F3 anchor**（修 F1 后自然正确，但请把三份 anchor 提取合并成一份，加单测）。
5. **F6 e(dt) 支撑统一**（开 hinge 前必须修，否则 hinge 阈值偏大 1/f_roi 倍）。
6. **F7 win_rate 约定 + F8 空 mask + F12 nrmse 聚合说明**（指标报告前）。
7. **F9/F11 delta_t_response**（若 HPO 真要用 Δτ 判据）。
8. F13–F22 清理/加固。

---

## 附：局限

- 无真实数据（`DATASET_LOCATION` 未设置），无法核对：LUMIERE 真实 visit 长度分布、真实 seg 空样本比例、真实周数是否含同周重复/float、上游 `.npy` 的实际字节。F5 的格式结论基于 WM_CRONOS 三个生成器源码 + 合成的 `np.save` 文件；请在有数据的机器上 `np.load(path, allow_pickle=True)` 复核一次。
- 端到端训练只跑了极小配置的 `--smoke`（CPU，9.9 s），未验证 96³ 全尺寸/Hinge 开启后的损失量级；F6 的量级论证基于"肿瘤 ROI 位移 ≫ 全卷平均位移"这一结构，真实倍数需用真实 seg 统计一次 `e_roi/e_full`。
- F3/F4 位于 `src/methods/icc_flow.py`（不在本次指定文件内），已按任务要求只报告不修改，请转给对应负责人。
