# ICC-WM 训练循环 / 配置 / 脚本 审计报告

- 审计对象：`D:\WM_NESDE\WM_ICC`（commit `83e1e37`，审计时工作树中 `src/train.py`、`configs/`、`probes/`、`scripts/`、`.gitignore`、`.gitattributes`、`requirements.txt`、`README.md` **无改动**）
- 审计范围：`src/train.py`、`probes/param_table.py`、`configs/lumiere.yaml`、`scripts/hpo_stage1.sh`、`.gitignore`、`.gitattributes`、`requirements.txt`、`README.md`
- 环境：`D:\ANACONDA\envs\ode\python.exe`（Python 3.10.20 / torch 2.13.0+cpu / numpy 2.2.6 / PyYAML），24 核 CPU，**无 CUDA、无真实数据**
- 方法：逐行阅读 + 全部结论用真实执行验证（单元复现、真实 `src/train.py` 端到端冒烟、构造 96³ 假数据的对抗性 run、真实 Git Bash 执行 HPO 脚本的沙箱副本）。复现脚本与日志留在 `D:\Users\李罗诚\Documents\deepseek-harness\default-workspace\_audit_train{,2,3,4,5,6,7}.py`、`_hpo_test{,2}.sh`、`*_out.txt`。
- **并发修改说明**：审计期间另一代理正在修改 `src/data_loaders/lumiere_pairs.py`、`src/methods/icc_flow.py`、`src/utils/metrics.py`（`git diff --stat` 可见）。这**不影响**本报告对 `train.py`/配置/脚本的结论，但与发现 5 有交互（见该条"两个版本"）。所有行号均指 `83e1e37` 的版本；我负责的文件当时无改动。

主要实操证据（全部真实运行）：

| 实验 | 命令 | 关键输出 |
|---|---|---|
| 官方 smoke | `python src/train.py --config configs/lumiere.yaml --smoke --max-steps 6 --out checkpoints/audit_smoke` | `pairs: train=14  val=6`；`params = 22,670,801`；`done in 1.9 min, best val change_corr=0.0343` |
| 参数量表 | `python probes/param_table.py` | 9.30M / 11.66M / 14.03M / 17.35M / 22.67M / 27.99M；patch=8 行 20.46M，4.5 s 跑完 |
| 真实 LR 轨迹（warmup=0.5, total=6） | `--smoke --max-steps 6 --override warmup_ratio=0.5,log_interval=1,val_batches=1,n_eval_steps=5` | `step 1 lr 6.67e-05 … step 6 lr 0.00e+00`（warmup=3 的精确 ramp） |
| 真实 LR 轨迹（warmup=0） | 同上，`warmup_ratio=0.0` | `step 1 lr 9.33e-05 … step 5 lr 6.70e-06`，无除零 |
| 模型自测 | `python src/tests/test_icc_flow.py` | 17 个 `[OK]` / 0 FAIL，5.6 s |

---

# 严重性汇总

| 级别 | 数量 | 含义 |
|---|---|---|
| P0 | 0 | 未发现训练数学算错（LR/EMA/clip/zero_grad/scheduler 全部实测正确） |
| P1 | 5 | 会静默错或让长跑白费 |
| P2 | 15 | 效率 / 配置 / 运维 / 文档 / 测试缺口 |
| 合理 | 13 | 经实测不是问题（含任务 B 的"重复造轮子"判定） |

---

# P1 发现

## 发现 1（P1）checkpoint 不含恢复训练所需状态，没有 resume，也没有周期性保存

- **严重性**: P1（会崩或静默错）
- **位置**: `src/train.py:265-273`；`src/utils/ema.py:28-29`
- **类别**: BUG
- **现象**: `torch.save({'model', 'ema', 'cfg', 'val', 'step'})` 只够**推理**，不够**继续训练**；仓库里没有任何 `torch.load`/`--resume`；`last.pt` 只在正常结束时写一次，训练中途崩溃（OOM、节点抢占、NaN 后手动杀）会丢掉整个 run；`EMA.state_dict()` 只返回 shadow 权重，`n_updates`/`decay` 丢失，resume 后 EMA 会从 `(1+n)/(10+n)` 的 warmup 重新开始（早期验证再次近似原始权重）。
- **原因**: 优化器动量（`exp_avg`/`exp_avg_sq`）、`LambdaLR.last_epoch`、RNG 状态、epoch/best 都未保存，且没有加载代码路径。
- **验证**:
  ```
  last.pt keys : ['cfg', 'ema', 'model', 'step']  step = 6
  best.pt keys : ['cfg', 'ema', 'model', 'step', 'val']  step = 6
  resume-critical keys present: {'optimizer': False, 'scheduler': False,
                                 'ema_n_updates': False, 'rng_state': False, 'epoch': False}
  AdamW exp_avg/exp_avg_sq would take: 2 x 22670801 floats (not saved)
  no torch.load() anywhere in the repo -> nothing can load these checkpoints: True
  ```
  （脚本 `_audit_train2.py` 段 A / `_audit_train4.py` 段 C；ckpt 来自真实 smoke run）
- **建议**: `torch.save` 增加 `optimizer.state_dict()`、`scheduler.state_dict()`、`ema.n_updates`、`torch.get_rng_state()`/`torch.cuda.get_rng_state_all()`、`epoch`、`best`、DataLoader generator 状态；加 `--resume ckpt` 分支；`last.pt` 每 N step/epoch 覆盖写（HPO 一次 5.5 h×6 组，崩溃重跑代价太大）。

## 发现 2（P1）验证/选模只取 val 的前 8 个 batch，而 val loader 是按病人顺序、未 shuffle 的 → 有效样本 ≈ 4~8 个病人

- **严重性**: P1（静默的统计错误，直接影响 HPO 排序与"论文结论"）
- **位置**: `src/train.py:168-171`（`dl_val = DataLoader(..., shuffle=False)`）、`:198,202-216`（`evaluate` 截断）、`:258`（`n_batches=cfg['val_batches']=8`）、`:262-268`（按 epoch 取 max 的选模）；病人顺序来源 `src/data_loaders/lumiere_pairs.py:141-158`
- **类别**: BUG（实验方法学）
- **现象**: `val_batches: 8` × `batch_size: 2` = 只用 16 个 val pair；`LongitudinalPairs` 的 index 是**逐病人连续**生成的，DataLoader 又不 shuffle，所以这 16 个 pair 来自极少数病人（实测 60 病人 × 4 pair/人的假 split：前 8 个 batch 只覆盖 **4 个病人**）。`change_corr_roi` 是主判据（HPO 阶段决策、best.pt 选择都用它），其有效独立样本数≈病人数而不是 pair 数；再叠加"H​​PO 取 60 个 epoch 的最大值"，选中的是噪声尖峰而不是真实更好的配置。
- **原因**: 指标按 case 计算后取平均，但 case 间强相关（同一病人多对）；截断又偏向 split 文件里靠前的病人。极端情况（病人 4~5 个 visit）16 pair 仅覆盖 3~4 个病人。典型 per-case Pearson 的样本间 SD ≈ 0.3，有效 n=4 时 SE≈0.15，远大于 HPO 想区分的 0.02~0.05 量级差异。
- **验证**:
  ```
  val-like split: 240 pairs total (60 patients x 4 pairs each), bs=2 -> 120 batches
  first 8 batches = 16 pairs from 4 distinct patients [0, 1, 2, 3] (of 60)
  effective independent samples for the selection metric: ~4 patients, not 16 pairs
  （_audit_train4.py 段 A；smoke 里 val=6 pairs 来自 2 病人 → 3 batch，被全部使用）
  ```
- **建议**: 把 `val_batches` 设为 **0**（`evaluate` 里 `if n_batches and ...` 对 0 为假 → 用全 val，代码已支持）；或改为 `shuffle=True` + 固定 generator + `drop_last=True` 的固定子集；按病人分层抽样；每 epoch 报告 val 的 pair/病人数；选模用最后 K 个 epoch 的均值或 EMA-val，而不是 max。
- **交叉引用**: 若真实 val split 只有几十个病人，这个改动比任何超参都重要——它决定 HPO 阶段 1 的 6 个配置排序是否可信。

## 发现 3（P1）训练循环没有 NaN/非有限损失保护：一个 NaN 体素就会让整个 run 静默产 NaN 权重

- **严重性**: P1（会崩或静默错；长跑白费 + 产出不可用 ckpt）
- **位置**: `src/train.py:241-249`（loss/backward 无 `isfinite` 检查）、`:262-268`（NaN 不触发保存）
- **类别**: BUG
- **现象**: 只要**一个**体素是 NaN（history 或 target 中），`loss_cfm=nan` → 梯度/权重/EMA 全 NaN → 训练继续跑满整个 schedule（打印 `loss: nan`），`best.pt` 永不保存，`last.pt` 里是 100/100 个非有限张量，进程 **exit code 仍是 0**。对服务器批量实验这是最坏的失败模式：GPU 时间照烧、日志淹没在 tqdm 里、summary 只显示 `n/a`。
- **原因**: 没有 `torch.isfinite(loss)` 守卫，没有跳过 batch，没有 `clip_grad_norm_` 返回值检查，也没有参数非有限断言；NaN 的 `total_norm` 会让 `clip_grad_norm_` 的 clamp 失效（NaN 不被裁掉）。
- **验证**（真实 `src/train.py` 端到端，用假 96³ 数据构造 NaN target/history）:
  ```
  ep   0 step     1 lr 5.00e-05 {'loss_cfm': nan, 'loss': nan}
    [val ep 0] nrmse_full=nan ... change_corr_roi=nan ...
    [val ep 1] ... nan ...
  done in 0.0 min, best val change_corr=-1000000000.0000
  rc = 0
  inspection: {'files': ['last.pt'], 'nonfinite_model_tensors': [...], 'n_nonfinite_model_tensors': 100,
               'n_nonfinite_ema_tensors': 100}
  对照（干净数据同样跑 2 step）：{'files': ['best.pt', 'last.pt'], 'n_nonfinite_model_tensors': 0}
  ```
  （`_audit_train5.py` T-A / T-D；T-B 为对照）
- **建议**: `if not torch.isfinite(loss): 记录/跳过（或 raise）`；每步检查 `torch.nn.utils.clip_grad_norm_` 的返回值是否有限；加载数据后断言 `torch.isfinite(history).all() and torch.isfinite(target).all()`；配合发现 4 让异常直接 fail-fast。

## 发现 4（P1）HPO 脚本不会 fail-fast、也不传播失败：6 个训练全崩仍退出 0；不检查"跑完"标记 → 中途崩掉的 run 也参与排序

- **严重性**: P1（实验管理静默错）
- **位置**: `scripts/hpo_stage1.sh:8`（只有 `set -u`）、`:22-26`（`python ... 2>&1 | tee`）、`:38-51`（汇总）
- **类别**: BUG / 配置隐患
- **现象**:
  1. 没有 `set -e` / `set -o pipefail`，`python | tee` 的退出码是 `tee` 的，训练崩了脚本继续跑下一组；
  2. 全部 6 组都失败时脚本仍 **exit 0**；
  3. 汇总只从日志里抠最后一条 `new best change_corr=`，**不检查** `done in ...` 完成标记：一个跑到第 30/60 epoch 被 OOM 杀掉的 run，它第 25 epoch 的 best 会被当成最终成绩，与跑完 60 epoch 的配置公平比较 → 阶段 1 选型可能选中"提前崩溃但早熟"的配置。
- **原因**: 流水线状态被 `tee` 吞掉；汇总脚本把"日志存在"当成"run 完成"。
- **验证**（Git Bash 沙箱副本，真实执行原脚本，仅把 `DATASET_LOCATION` 指向不存在的路径）:
  ```
  === T0: isolated pipeline-status test (no pipefail) ===
  PIPESTATUS=(3 0)                      # python 退出 3，但 $? = 0
  HPO_EXIT=0  (0 would mean every training run failed but the script reported success)
  runs that raised FileNotFoundError: 6
  === 汇总（按 change_corr_roi 排序）===
    L4_d256      change_corr_roi = n/a
    ...（6 行全 n/a）
  ```
  另：`grep -c 'set -e'`=0、`grep -c pipefail`=0、`grep -c 'done in'`=0（`_hpo_test.sh` T0/T2/T6）。
- **建议**:
  ```bash
  set -euo pipefail
  python src/train.py ... 2>&1 | tee "${log}" ; st="${PIPESTATUS[0]}"
  [ "$st" -eq 0 ] && grep -q 'done in' "${log}" || { echo "FAIL $tag"; FAILED=1; }
  ...
  exit ${FAILED:-0}
  ```
  汇总时只接受含 `done in` 的日志，并打印"完成 epoch 数"；失败组用 `FAIL` 标出。

## 发现 5（P1）`evaluate()` 的跨 batch 平均不处理空 ROI/NaN：HEAD 上把空 ROI 的 0 值平均进主判据（实测 -50% 偏置），修好 `metrics.py` 后会变成 NaN 污染 → 永不保存 best.pt

- **严重性**: P1（主判据被静默扭曲）
- **位置**: `src/train.py:214-223`（`summarise` → `sum(d[key] ...)/len(acc[k])`）、`:262`（score 取 `change_corr_roi`）；旧 `src/utils/metrics.py:41-44,52-76,89-102`
- **类别**: BUG
- **现象**:
  - **审计时的 HEAD**：`mse()` 用 `den.clamp_min(1)`、`change_correlation()` 对空 mask 返回 0 → 一个**全 0 seg** 的随访（肿瘤完全切除/无标注，LUMIERE 里真实存在）贡献 `nrmse=0`（看起来完美）、`change_corr=0`（看起来等于恒等预测器）。`evaluate()` 又按 batch 求普通平均，于是主判据 `change_corr_roi` 被系统性拉向 0。
  - **并发修复后**：`mse/change_correlation` 对空 mask 返回 NaN、`summarise` 用 `nanmean`（单 batch 内会跳过 NaN）——但 `train.py:222` 仍是普通 `sum/len`，只要**某个 val batch 的所有 case 都空 ROI**，该 batch 的 `change_corr_roi=nan` 就会让整个 epoch 指标 NaN，`score=NaN` → `if score > best` 恒 False → **best.pt 永不保存**。另外 `win_rate` 仍把空 ROI 的 NaN 比较算成 False（0），同一批里 `win_rate_roi` 依然被稀释。
- **原因**: 指标层和聚合层都没有"跳过无效 case"的约定；空 mask 在旧代码里被当成"完美/恒等"而不是"无效"。
- **验证**:
  - 旧行为（真实 `train.py` 端到端，val = 1 个有 ROI + 1 个全 0 seg）：
    ```
    [val ep 0] nrmse_full=0.4079 ... nrmse_roi=0.1885 ... change_corr_roi=-0.0220 ...
    per-case summarise(mask=roi):
      case 0 (ROI):      {'nrmse': 0.377012, 'mse': 0.142138, 'change_corr': -0.035909, ...}
      case 1 (EMPTY seg):{'nrmse': 0.0,      'mse': 0.0,      'change_corr': 0.0, ...}
    relative bias of reported nrmse=0.188506 vs ROI-only 0.377012: -50.0%
    change_corr reported -0.017955 vs ROI-only -0.035909
    ```
    （`_audit_train6.py`；-50% 正好等于"1/2 个 case 空 ROI"）
  - 修复后的交互（工作树已打 `nanmean` 补丁，真实 run）：
    ```
    T-F2（val 两个 case 都空 seg）:
      [val ep 0] nrmse_roi=nan ... change_corr_roi=nan ... win_rate_roi=0.0000
      done in 0.0 min, best val change_corr=-1000000000.0000
      ckpt files = ['last.pt']            # 没有 best.pt
    T-F1（一个空一个 ROI）：change_corr_roi=0.0730（只由 ROI case 决定，nanmean 生效），
      win_rate_roi=0.5000（空 ROI 那个 case 仍按 0 计入）
    ```
    （`_audit_train7.py`）
  - `build_e_table` 早就用 `segs[j].sum() > 0` 守卫空 seg（`lumiere_pairs.py:89-92`），说明作者知道空 seg 是真实数据形态，但评估侧没同步。
- **建议**: 让 `evaluate()` 用与指标层一致的 nan 语义（`nanmean` / 累加有限值 + 有效计数），并统计"空 ROI case 占比"打印；`win_rate` 也要返回 NaN 或显式排除；最彻底：`summarise` 返回 `(metrics, n_valid)`，聚合按有效数加权；若 NaN 占比超过 X% 直接报警。

---

# P2 发现

## 发现 6（P2）`do_dtime` 分支从未被调用，Δτ-response 指标实际从不计算；且 `delta_t_response` 与 `predict_at` 签名不兼容

- **严重性**: P2（测试缺口；一旦接上就崩）
- **位置**: `src/train.py:198,224-231`；`src/utils/metrics.py:106-140`（`:136` 调 `predict_at(b2)`）；`src/methods/icc_flow.py:347`
- **类别**: 测试缺口 / BUG（latent）
- **现象**: 全仓库没有 `do_dtime=True`；DESIGN.md §5 与 HPO_PLAN.md §4 都把"Δτ-response 单调性"列为判据，但训练脚本永不计算它。`metrics.delta_t_response` 文档说 `predict_at(batch, week)`，实际却调用 `predict_at(b2)`；真实 `ICCFlow.predict_at(batch, target_week, n_steps)` 需要第二个位置参数 → 直接 TypeError。train.py:229 用 `lambda b: ema.shadow.predict(...)` 能工作（因为它自己改写了 `times[:,-1]`），但这是**未验证的死代码**。
- **验证**:
  ```
  files/lines containing literal "do_dtime=True": NONE
  ICCFlow.predict_at signature: (self, batch, target_week, n_steps=None)
  delta_t_response(ICCFlow.predict_at, batch) -> TypeError: missing 1 required positional argument: 'target_week'
  delta_t_response(lambda b: predict(b, n_steps=2), batch) -> OK: {'monotone': 1.0, ...}
  ```
  （`_audit_train2.py` 段 D）
- **建议**: 在最后一个 epoch（或每 K epoch）真正调用 `evaluate(do_dtime=True)` 并写入日志/ckpt；把 `delta_t_response` 改成 `predict_at(b2, week)`（或明确只接受改过 `times` 的 `predict`）；在测试里钉住这条路径。

## 发现 7（P2）`configs/lumiere.yaml` 里 `dataset`、`model_type`、`num_workers_val` 被静默忽略；YAML 无 schema 校验，拼错的键也静默丢弃

- **严重性**: P2（配置隐患）
- **位置**: `configs/lumiere.yaml:9,10,18`；`src/train.py:52-76`（`build_model`）、`:154`、`:170-171`
- **类别**: 配置隐患
- **现象**: `dataset`/`model_type` 是装饰性的（没有任何 dispatch）；`num_workers_val` 写了但 `dl_val` 硬编码 `num_workers=0`。`build_model` 只读它认识的白名单键，YAML 里多写/拼错的键（例：`depht: 8`）不报错——只有 `--override` 路径会检查键名。
- **验证**:
  ```
  SILENTLY IGNORED: ['dataset', 'model_type', 'num_workers_val']
  build_model(cfg) vs build_model(cfg with dataset/model_type changed) identical: True
  cfg has depht=8 + depth=6; build_model built depth=6 (no warning, typo silently dropped)
  --override depht=8 -> KeyError: override key 'depht' not in config (...)
  ```
  （`_audit_train3.py` 段 A）
- **建议**: 显式校验（`unknown = set(cfg) - KNOWN_KEYS; assert not unknown`，或至少打印机警告）；删掉/用起来 `dataset`、`model_type`；`num_workers_val` 接到 `dl_val`；把"配置键 ↔ 参数"映射集中成一张表（现在 `dt0_weeks→dt0`、`identity_hinge_w→hinge_w` 等映射散在 build_model 里）。

## 发现 8（P2）`parse_overrides` 的列表分支不可用/易踩：逗号先被拆开、`strip('[]')` 只去两端、空列表崩溃、`int(float(v))` 截断

- **严重性**: P2（配置隐患；HPO 扩容/消融时容易踩）
- **位置**: `src/train.py:102-127`（关键 `:106` `spec.split(',')`、`:124` `v.strip('[]').split(';')`）
- **类别**: 配置隐患
- **现象**:
  - `--override enc_channels=[32,64]`（**YAML 原生写法**）→ 被外层 `,` 拆成 `enc_channels=[32` 和 `64]` → `ValueError: override must be key=value, got '64]'`；
  - 能工作的语法是分号：`enc_channels=32;64` 或 `[32;64]`——但 README 完全没写，且 `;` 在 shell 里不加引号会被当命令分隔符；
  - `enc_channels=[]` → `int('')` ValueError；
  - `num_epochs=6.9` → 静默变成 6（`int(float(v))` 截断，不报错）；
  - 未知键直接 KeyError，**无法用 override 新增键**（如 `dataset_location`、未来的新开关）。
- **验证**（`_audit_train1.py`/`_audit_train3.py` 段 C/F）:
  ```
  'enc_channels=[32,64]'  -> ValueError: override must be key=value, got '64]'
  'enc_channels=32;64'    -> OK  changed={'enc_channels': [32, 64]}
  'enc_channels=[32;64]'  -> OK
  'enc_channels=[]'       -> ValueError: invalid literal for int() with base 10: ''
  'num_epochs=6.9'        -> OK changed={'num_epochs': 6}      # 静默截断
  'unknown_key=1'         -> KeyError
  端到端: --override patch=8,enc_channels=32;64;128,dec_channels=128;64;32 -> OK params=20,460,929
  HPO_PLAN.md §7 的 --override "depth=6 width=384"（空格分隔）-> train.py: error: unrecognized arguments: width=384
  ```
- **建议**: 换分隔约定（如整值用 `yaml.safe_load`，或用 `;` 作顶层分隔并文档化）；`int` 分支用 `int(v)` 并对非整数报错；允许新增键（给个已知键列表 + `--set`）；更新 README/HPO_PLAN 的示例（HPO_PLAN §7 那条空格分隔命令是错的）。

## 发现 9（P2）HPO 脚本的运维缺口：无 tmux/nohup、不预检数据、假设 CWD=仓库根、不记录 commit/seed

- **严重性**: P2（服务器长跑风险）
- **位置**: `scripts/hpo_stage1.sh:1-16,22-27`
- **类别**: 配置隐患
- **现象**:
  - 6 组 × 60 epoch ≈ 5.5 h（HPO_PLAN §5），脚本/README 都没提示用 `tmux`/`nohup`，SSH 断开即全灭；
  - 不检查 `DATASET_LOCATION`（只在注释里），路径错时每组都抛 `FileNotFoundError`（还算可见）；
  - 脚本不 `cd` 到仓库根：从别的目录 `bash /path/to/scripts/hpo_stage1.sh` 时，`python src/train.py` 直接 "can't open file"，`checkpoints/stage1/` 会建在错误 CWD，且**仍然 exit 0**；
  - 不记录 `git rev-parse HEAD`、seed、GPU 型号/显存，实验不可追溯。
- **验证**（Git Bash 沙箱副本）:
  ```
  T4: 从 $SB/elsewhere 运行：exit=0；6 组都报
      can't open file '...\elsewhere\src\train.py': [Errno 2] No such file or directory
      checkpoints/ 被建在 elsewhere/ 下
  T6: tmux/nohup present: 0 ; DATASET_LOCATION preflight: 0（只有 1 行注释）; git hash logged: 0
  ```
- **建议**: 头部 `cd "$(dirname "$0")/.."`；`[ -d "${DATASET_LOCATION:-}" ] || { echo ...; exit 1; }`；README/脚本提示 `tmux new -s hpo`；把 `git rev-parse HEAD`、`torch.cuda.get_device_name()`、seed、`nvidia-smi` 摘要 tee 进每组日志；失败重试 1 次并记录。

## 发现 10（P2）`--smoke` 硬编码 `protocol='all'`，忽略配置/override 的 protocol

- **严重性**: P2（配置隐患/测试缺口）
- **位置**: `src/train.py:149-152`
- **类别**: BUG
- **现象**: `--smoke` 分支写死 `protocol='all'`；非 smoke 分支才读 `cfg['protocol']`。想用 smoke 验证 `protocol='last'` 的代码路径时会静默测错。
- **验证**（monkeypatch 记录真实传入值 + 真实 main 运行）:
  ```
  --override protocol=last requested, but LongitudinalPairs got protocol= ['all', 'all']
  ```
  （`_audit_train3.py` 段 B；用 `--smoke --max-steps 1 --override protocol=last,...` 真实跑通）
- **建议**: `protocol = str(cfg.get('protocol','all'))`（与正式分支一致）。

## 发现 11（P2）`--max-steps` 的假值语义：`0` 被当成"未设置"→ 跑完整训练；负数 → 训 1 步后停

- **严重性**: P2（配置隐患/脚枪）
- **位置**: `src/train.py:184-186`、`:254`
- **类别**: BUG
- **现象**: `if args.max_steps:` 对 0 为假 → `--max-steps 0` **静默变成完整 100-epoch 训练**（在服务器上很危险：本想快速检查环境，结果占满 GPU 数天）。`--max-steps -1` → `total=-1`，训 1 步后 `step >= total` 触发停止，LR 用 base（cos 的 `p=0`）。
- **验证**（`_audit_train4.py` 段 B）:
  ```
  --max-steps   None -> if=False total=12000 warmup=1200
  --max-steps      0 -> if=False total=12000 warmup=1200   FULL 12000-step run (flag silently ignored)
  --max-steps     -1 -> if=True  total=-1    warmup=0      trains 1 step, total negative
  ```
- **建议**: `if args.max_steps is not None: total = min(total, max(0, args.max_steps))`；`<0` 抛 argparse error；在启动日志里打印 `total`（现在只打印配置）。

## 发现 12（P2）空 train split 被 `max(1, len(dl_trn))` 掩盖 → 0 步训练却"正常"结束

- **严重性**: P2（静默错）
- **位置**: `src/train.py:182-186`
- **类别**: BUG
- **现象**: `len(dl_trn)==0` 时 `steps_per_epoch=1`、`total=epochs`、`warmup` 照算，但训练循环一个 batch 都没有 → 模型从未训练、最后仍写 `last.pt` 并打印 `done ... best=-1e9`；`build_e_table([])={}` 时 hinge 的 `e_dt` 也静默为 0。数据准备错误（split 文件为空/全是单 visit 病人）会被掩盖。
- **验证**（`_audit_train1.py` 段 E）:
  ```
  len(ds)=0 -> len(dl)=0, steps_per_epoch=1, schedule total=100; actually executed steps in 3 epochs = 0
  build_e_table([])={}, lookup_e({}, 8)=0.0 (hinge silently inactive)
  ```
- **建议**: `assert len(ds_trn) > 0`（最好 `>= 100`）；启动日志打印 `pairs/total steps/warmup`；`build_e_table` 为空时报警（hinge 的 e_dt 全 0 会让 hinge 永远不激活）。

## 发现 13（P2）没有 AMP/bf16，纯 fp32 训练；验证每 epoch 还要 8×20 个 Euler 前向

- **严重性**: P2（效率；影响 HPO 时间预算）
- **位置**: `src/train.py:238-249`（无 autocast）；`configs/lumiere.yaml:55-56`；`src/train.py:198-208`
- **类别**: 效率
- **现象**: 整个训练循环没有任何 `torch.autocast`/`GradScaler`，22.67 M 参数、每步 2×(V+1) 个 96×96×64 体积全 fp32。24 GB GPU 上纯 fp32 会明显浪费吞吐（通常可换 1.5~2×），而 HPO_PLAN §5 的 42 GPU·h 预算是在这个前提下估的。另外每 epoch 验证 = `val_batches(8) × n_eval_steps(20)` ≈ 160 次前向（~1/3 训练步成本的 160 步）→ 额外 ~25% 时间。
- **验证**（静态 + 实际耗时观测）：warm-cache 的 smoke（6 step + 1 次 val）CPU 上 1.9 min；代码中 `grep -c autocast` 在 `src/` 为 0。无法在本机测 GPU 加速比，故只作结构性结论。
- **建议**: `with torch.autocast('cuda', dtype=torch.bfloat16):` 包 forward/backward（bf16 不需要 GradScaler，且本模型是 LayerNorm/GroupNorm，bf16 稳定）；或至少 `torch.backends.cudnn.benchmark=True`；验证频率降到每 K epoch、或降低 `n_eval_steps`；HPO 前用 `--max-steps` 实测 s/step 再更新预算。

## 发现 14（P2）`probes/param_table.py`：不校验 shape/patch 整除关系 → 打印错误的 token 数并让后续 forward 崩溃；docstring 声称"确认搜索空间里的点都可跑"但从不前向/不估显存/MAC

- **严重性**: P2（工具/文档）
- **位置**: `probes/param_table.py:21-26,42-49`；`src/methods/fm_utils/dit3d.py:286-289`（`grid = s // patch` 为 floor）
- **类别**: BUG / 测试缺口
- **现象**: 脚本只做 `m.n_tokens = prod(s//patch)`，不做整除检查。给非整除 shape（如 `--shape 100,100,64`）时打印 `n_tokens=144`，而 ConvStem 实际输出 196（stride-2 卷积的 floor 行为）→ 切 token 时 `RuntimeError: shape '[1,1,144,64]' is invalid`。另外 docstring 说"确认搜索空间里的点都可跑"，实际只建模块、不跑 forward、不估显存/MAC（CRONOS 的 "~204.7 GMAC" 也只是注释，从未计算）。
- **验证**（`_audit_train2.py` 段 E）:
  ```
  shape=(96,96,64) patch=16: n_tokens=144 ((6,6,4)), real stem N=144 -> OK
  shape=(100,100,64) patch=16: n_tokens=144, real stem N=196 -> MISMATCH
      forward -> RuntimeError: shape '[1, 1, 144, 64]' is invalid for input of size 12544
  shape=(96,96,60) patch=16: n_tokens=108, real stem N=144 -> MISMATCH
  ```
  附带正面结论：默认运行时 7 行参数（9,297,617 … 27,990,737）与 `build_model` 实际参数完全一致，patch=8 行 20,460,929 也与 `--override` 构造的模型逐位一致——工具本身默认路径是对的。
- **建议**: `assert all(s % patch == 0 for s in shape), 'shape must be divisible by patch'`；docstring 改成"参数量/序列长度估算表（不做前向，不估显存）"；若要"都可跑"，加一次 1 样本 dummy forward 并报激活显存峰值；`--max-volumes` 的默认 7 应注明 = `max_k(6)+1`。

## 发现 15（P2）`requirements.txt` 声明了从未使用的 `scipy`、`tqdm`；且 `>=` 不锁版本，论文复现性差

- **严重性**: P2（依赖卫生 / 可复现性）
- **位置**: `requirements.txt:1-5`
- **类别**: 配置隐患
- **现象**: 仓库源码中没有任何 `import scipy`/`import tqdm`（`np.quantile` 是 numpy）；两个包都白装、扩大了环境面。`torch>=2.0` 不锁版本，而代码用了 SDPA 的 bool mask 语义、`LambdaLR` 等会随版本演进行为的东西；论文复现实验应记录精确版本。
- **验证**（`_audit_train3.py` 段 D）:
  ```
  import scipy in repo source: False   installed in env: yes
  import tqdm  in repo source: False   installed in env: yes
  np.quantile (numpy, not scipy) is used by build_e_table: True
  ```
  对怀疑 #17 的回答：**不是漏了 scipy，而是写了一个没用到的 scipy**（`lumiere_pairs.build_e_table` 用的是 `np.quantile`，numpy 自带，不缺依赖）。
- **建议**: 删掉未用依赖；把 `torch` 固定到实测版本（如 `torch==2.13.0` 或 `>=2.0,<2.4`），`numpy` 同理；训练日志打印 `torch.__version__`/`numpy.__version__`/CUDA 版本。

## 发现 16（P2）README 与事实的小偏差 + 关键 CLI 未文档化

- **严重性**: P2（文档）
- **位置**: `README.md:24-42`（快速开始）、`:68`
- **类别**: 测试缺口/文档
- **现象**:
  - README 写"CPU 自测（16 项）"，实际 `test_icc_flow.py` 跑出 **17** 个 `[OK]`（17/17 通过，5.6 s）；
  - `--override`、`--out`、`--max-steps`、`--smoke` 的真实语义/语法（分号分隔列表）都没文档；
  - smoke 命令（README step 3）没给 `--out`，默认会把 2×181 MB checkpoint 写进 `checkpoints/lumiere_icc`（`save_dir`）；
  - 没有 GPU 显存/预计时间/`--resume`（不存在）说明；`docs/HPO_PLAN.md §7` 里 `--override depth=6 width=384` 的空格写法实际会 argparse 报错（`unrecognized arguments: width=384`）。
- **验证**: `test_icc_flow.py` → `OK_COUNT=17 FAIL_COUNT=0`；smoke 实跑产生 `checkpoints/audit_smoke/{best,last}.pt` 各 181,425,989 / 181,425,541 B；`_audit_train3.py` 段 E 检查 README 无 `--override`/`resume`/AMP 字样。
- **建议**: 更新为 17；补一节 CLI 说明（含 `--override k=v,k2=v2` 与列表用 `;`）；smoke 示例加 `--out checkpoints/audit_smoke`；README 标注 GPU 需求（smoke 的 fp32 需要 >X GB）与 HPO 预计时长；修正 HPO_PLAN §7 的空格示例（虽然不在本文件范围，但会直接误导使用者）。

## 发现 17（P2）`.gitignore`/`.gitattributes`：`docs/audit/` 不被忽略（要不要入仓需要明确决策）；缺 `*.safetensors`/`wandb/`/`.venv/`/`outputs/` 等；HPO 日志与结果不可回溯；png 未显式 binary

- **严重性**: P2（仓库卫生）
- **位置**: `.gitignore:1-29`；`.gitattributes:1-12`
- **类别**: 配置隐患
- **现象**:
  - `docs/audit/train.md` 与 `docs/audit/` **不被忽略** → 审计报告默认会进 git。我的意见：**应该提交**（审计/答辩/复现证据，纯文本很小），所以无需加 `docs/audit/`；如果不想让内部批评性文档进公开仓库，才加一行 `.gitignore`。
  - `checkpoints/` + `*.log` 被忽略 → HPO 的 6 组训练日志、唯一的结果表都在本地，仓库里没有任何实验记录；建议把 `tag → change_corr_roi → 完成 epoch → git hash` 的小 CSV/Markdown 提交到 `docs/`（或让脚本 `--summary-json`）。
  - 缺 `*.safetensors`、`wandb/`、`outputs/`、`.venv/`、`env/`、`*.ckpt`（当前布局没用到，但 `_weights`/wandb 一旦引入就会误提交）；`.ants_*.tmp` 是别的项目残留。
  - `.gitattributes` 正确地把 `*.sh` 强制 LF（实测 `CRLF count=0 BOM=False`），但 `*.png/jpg/pdf/safetensors` 未显式 `binary`（`text=auto` 依赖 git 内容嗅探，显式更稳）；缺 `*.safetensors binary`。
- **验证**:
  ```
  tracked files = 24; tracked *.pt/*.npy/*.log/*.pyc = 0
  git check-ignore: docs/audit/train.md NOT-IGNORED; checkpoints/stage1/x.log -> .gitignore:9
                    data/*.npy -> .gitignore:8; weights/model.safetensors NOT-IGNORED; wandb/run-1 NOT-IGNORED
  git check-attr: scripts/hpo_stage1.sh eol=lf text=set; docs/audit/fig.png text=auto; best.pt binary=set
  scripts/hpo_stage1.sh: CRLF=0, LF=51, BOM=False
  ```
- **建议**: 明确 `docs/audit/` 政策（建议提交）；补 `*.safetensors`/`wandb/`/`outputs/`/`.venv/`/`*.ckpt`；让 HPO 输出一个小结果文件进 `docs/`；`.gitattributes` 加 `*.png binary`、`*.jpg binary`、`*.pdf binary`、`*.safetensors binary`。

## 发现 18（P2）`evaluate` 的统计口径细节：batch 均值未加权、`win_rate` 算三份、val(20 步)与 test(50 步) 口径不同、配置日志被截断成非法 JSON

- **严重性**: P2（数值小偏差/可读性）
- **位置**: `src/train.py:145-146`（`json.dumps(...)[:1200]`）、`:214-223`（平均与重复 win_rate）、`:258`；`configs/lumiere.yaml:55-56`
- **类别**: BUG（小）/风格
- **现象**:
  - `out[k] = sum(batch_means)/len(batch_means)`：batch 是等权的，最后一个 batch 若只有 1 个样本会被高估权重（3 个 batch 时最大 1/3 权重给 1/3 样本；极端构造下偏差可达 +47%）；
  - `summarise` 已给 `win_rate_full/win_rate_roi`，`evaluate` 又单独算一遍未加 mask 的 `win_rate`（`:216,223`）→ 同一个量三份、口径易混；
  - 验证用 `n_eval_steps=20` Euler 步而测试用 `n_infer_steps=50`，选模指标与最终报告指标不是同一离散化误差；
  - `print(json.dumps(cfg)[:1200])` 把配置 JSON 截断（本次 smoke 46 个键的输出已接近 1200 字符）→ 日志里的配置不是合法 JSON，无法机器解析；真正完整的 cfg 只在 ckpt 里。
- **验证**（`_audit_train1.py` 段 C）:
  ```
  per-batch mse means = [0.009497, 0.009542], plain mean = 0.009520
  true per-case mean over all 3 cases = 0.009512 (diff=+0.000008)   # 本例很小
  构造极端依赖分布（2 case=0.01 + 1 case=0.5）时 未加权均值 0.255 vs 真值 0.173（+47%）
  ```
- **建议**: 用 `(sum_over_cases, count)` 累加（`summarise` 返回 count 或在 evaluate 里展开 per-case）；只保留一套 `win_rate`；明确 val/test 的 Euler 步数并保持一致或记录两套；日志写成两行合法 JSON 或单独 `config.json`。

## 发现 19（P2）`best.pt['val']` 是在 EMA 权重上算的，但 ckpt 不标注；下游加载 `ck['model']` 无法复现该数字

- **严重性**: P2（可复现性）
- **位置**: `src/train.py:206`（`ema.shadow.predict`）、`:265-267`（保存 `model`+`ema`+`val`）
- **类别**: BUG（契约）
- **现象**: 选模指标来自 EMA shadow，但 `val` 字典、`model`、`ema` 并列保存，没有任何字段说明"val 对应哪套权重"。实测 6 步时 raw model 与 EMA 的 `change_corr_roi` 已相差 ~9%；长跑会更大。下游（本仓库没有 eval 脚本）若加载 `model` 会得到与 `best.pt['val']` 不一致的数。
- **验证**（`_audit_train2.py` 段 B）:
  ```
  ||ema - model|| / ||model - init|| = 0.0474
  raw model @step6: change_corr_roi=+0.0376
  ema shadow @n=6 : change_corr_roi=+0.0343     # best.pt['val'] = 0.034291，与 EMA 对应
  ```
- **建议**: 保存 `'val_on': 'ema'`、`'ema_n_updates'`；或干脆约定"训练用 model、一切评估/部署用 ema"并在 README/ckpt 里写死；加载脚本据此选择。

## 发现 20（P2）可复现性：没有 `--seed` CLI、只 `torch.manual_seed`、cudnn 非确定性、提前加载顺序改变 augmentation 流

- **严重性**: P2（可复现性）
- **位置**: `src/train.py:141`（只有 `torch.manual_seed`）、`argparse` 段 `:131-138`（无 `--seed`）
- **类别**: 配置隐患
- **现象**: seed 只能通过 `--override seed=...` 改（未文档化）；`numpy.random`/`random` 未固定（当前训练路径恰好没用到，但 `hflip` 用 `torch.rand`，受 DataLoader worker 数与 worker seed 影响）；无 `torch.backends.cudnn.deterministic/benchmark` 设置；日志不打印 seed。HPO 阶段 5 要求 3 seeds 报 mean±std，seed 管理应显式。
- **验证**: `argparse` 只有 `--config/--smoke/--out/--max-steps/--override`（源码 `:131-138`）；日志中无 seed（真实 run 输出无 seed 行）；`--override seed=1` 可用但只能改 torch seed。
- **建议**: 加 `--seed`；`random.seed`/`np.random.seed`；`torch.backends.cudnn.deterministic=True`（或显式声明非确定性并记录）；把 seed 写进每组日志/ckpt（ckpt 的 cfg 已有 seed，但 last.pt 里 cfg 有——补日志即可）。

---

# 合理判定（已验证不是问题）

## R1 学习率调度：`LambdaLR` 的 `lr_lambda` 与 `lr_at(step)` 逐 step 完全对齐（怀疑 #1）
- 10/10 步实测 `lr_used == base*lr_at(step)`：`step 0: 3.333333e-04 == 3.333333e-04` … `step 9 match=True`。`LambdaLR` 构造时 `last_epoch=0` 已调用一次 `lr_at(0)`，之后每 `sched.step()` 使 `last_epoch += 1`，与训练循环里的 `step` 计数（`opt.step(); sched.step(); step += 1` 的顺序）一一对应 → **第 s 个训练步用 `lr_at(s)`，正确**。
- 真实 main 轨迹也符合：`warmup_ratio=0.5, total=6` 时 `step 2 lr 1.00e-04`、`step 4 lr 7.50e-05`、`step 5 lr 2.50e-05`；唯一的"怪"是日志里的 lr 是**下一步**的（`sched.step()` 在打印前），最后一行 `0.00e+00` 是幽灵值（下一步不存在）——纯日志瑕疵（见 P2-18）。
- `LRScheduler` 用官方 `LambdaLR`，不是手写轮子 → 任务 B 判定**合理**。

## R2 `warmup_ratio=0` 不会除零（怀疑 #2）
- `warmup=int(0*total)=0`；`step<0` 恒 False，`p=step/max(1,total-0)` 有 `max(1,·)` 保护；真实 main 运行 `warmup_ratio=0.0` 正常：`step 1 lr 9.33e-05 … step 5 lr 6.70e-06`，无 ZeroDivisionError。`warmup==total` 的退化情况也被 `max(1, total-warmup)` 保护（实测 `total=1,warmup=1 → lr[0]=1.0`）。

## R3 `total`/`steps_per_epoch` 的计算正确；`--max-steps` 截断后 warmup 行为符合预期（怀疑 #3）
- `len(dl_trn)` 确实是 batch 数（`ceil(n_pairs/batch_size)`），1 epoch = 那么多个 optimizer step，`total = steps_per_epoch*epochs` 正确。
- `warmup = int(ratio*total)` 在 `total` 截断**之后**计算：planned 12000→`max_steps=6` 时 warmup 1200→0。smoke 里 warmup=0 是预期（否则 6 步里 3 步都在 warmup）；只要理解"`--max-steps` 会按比例缩短 warmup"，这是合理设计。真实 run 已验证（warmup=0 时首步直接用 base LR）。

## R4 EMA 的 warmup 公式在小 n 下不会造成"虚高/虚低"（怀疑 #4）
- n=6 时 d=0.4375，shadow = 0.5625·θ₆ + 0.2625·θ₅ + 0.1125·θ₄ + … + 8.74e-04·θ_init；`||ema-model||/||model-init||=4.7%` → EMA ≈ 近 2 步的滑动平均，**早期验证≈当前权重**（不是"虚高"）。
- 实测同一 val 上 raw model 与 EMA 的指标几乎相同（`change_corr_roi` +0.0376 vs +0.0343，nrmse 完全一致）；结论：短 run 里 EMA 不会扭曲验证数字；但 `--smoke` 的 val 数字本身是**噪声**（模型基本未训练 + 合成数据退化：init 的 `win_rate_full=0.0`，6 步后变 1.0），不能用来验证指标管线（测试缺口，见 R13/P2-16）。
- `(1+n)/(10+n)` 到 0.999 需要 n=8990 步（≈ 45 epoch @200 step/epoch）——对 60/500 epoch 的计划 OK；对 <100 步的调试 run 要记住 EMA 只是 2~11 步平均。

## R5 梯度裁剪/清梯度顺序正确（怀疑 #9 #10）
- `opt.zero_grad(set_to_none=True)` → `loss.backward()` → `clip_grad_norm_(..., grad_clip)` → `opt.step()` → `sched.step()` → `ema.update()`：裁剪在 step 前（正确），`set_to_none=True` 在 backward 前清上一轮梯度（正确；标准写法允许）。没有累积梯度需求（batch=2，显存足够）。

## R6 `synthetic_patients` 返回格式与 `patient_visits`/`collate` 完全一致（怀疑 #11）
- 实测：`img(96,96,64) float32, seg(96,96,64) float32, week=int`（**不是** `(1,D,H,W)`）；`patient_visits()` 正常解析；collate 后 `history (2,2,1,96,96,64)`、`times (2,3)`、`vol_mask (2,3) bool×torch.bool`、`target (2,1,96,96,64)`、`seg`、`e_dt`、`patient`、`target_week`、`last_week` 全部正确；真实 smoke run 跑通（1.9 min）。

## R7 `--smoke` 的 val 不会为空（怀疑 #12）
- `pats[6:]` = 2 病人，每个 2~5 visit → `val pairs=6` → bs=2 时 3 个 batch，`evaluate()` 不会返回 `{}`。真实 smoke 打印 `pairs: train=14 val=6` + 三行 val 指标。**但真实数据不分空**：若 val split 全是单-visit 病人则 `val=0`，`evaluate()` 返回 `{}`，无 best.pt 且 exit 0——已用假数据实测（`_audit_train5.py` T-C：`pairs: train=2 val=0`，无 `[val...]` 行、只有 `last.pt`、`best=-1000000000.0000`）；见 P2-12 的建议。

## R8 `parse_overrides` 的 `int(float(v))` 对负数/科学计数法安全（怀疑 #15 的一半）
- `num_epochs=-6` → -6；`num_epochs=1e3` → 1000；`grad_clip=-1.5e-2` → -0.015，均正常。唯一的问题是**小数被静默截断**（`num_epochs=6.9→6`），见 P2-8。

## R9 HPO 脚本的 heredoc 在 `set -u` 下安全；EPOCHS 拼接正确；汇总正则取最后一条 = best（怀疑 #16 的前 3 点）
- `python - <<'PY'`（quoted delimiter）在 `set -u` 下实测正常（沙箱里 6 组失败后 summary 仍打印 6 行 n/a）；`EPOCHS="${EPOCHS:-60}"` 对 unset/空字符串都取 60，拼出的 argv 实测为 `--override num_epochs=1,depth=4,width=256,heads=4`（`_hpo_test2.sh` T5）；`EPOCHS=60.0` 也可用（`int(float(...))`）。
- 汇总正则 `re.search(r'new best change_corr=([\-0-9.]+)')` 取**最后一条**：真实日志里只有"刷新 best"时才打印，所以最后一条就是 best（构造多条的假日志实测取 0.2120）；负值也能匹配；无匹配 → n/a。**但缺完成标记检查**，见 P1-4。
- `.sh` 实测 LF（CRLF=0，无 BOM），`.gitattributes` 的 LF 规则生效。

## R10 手写 checkpoint 保存/自定义 EM​A/自定义指标：属于"合理重复造轮子"（任务 B）
- checkpoint：用的是 `torch.save` + `state_dict()`，这就是 PyTorch 惯例本身，不存在"重造轮子"；问题只在**内容不完整**（P1-1）。
- EMA 29 行、带 `min(decay,(1+n)/(10+n))` 自定义 warmup：`torch.optim.swa_utils.AveragedModel` 可替代，但它的 EMA/warmup 语义不同（`avg_fn`/`multi_avg_fn`），且 fit；判定**合理**。可选的改进：用 `AveragedModel` 可免费把 `n_averaged` 放进 state_dict（正好解决 P1-1 的 EMA 恢复问题）。
- `change_corr`/`win_rate`/`delta_t_response` 是领域自定义指标（恒等预测器必须为 0），没有现成库能替代 → 手写**合理**；问题在空 mask 语义与 batch 均值（P1-5/P2-18）。

## R11 `probes/param_table.py` 默认路径正确（并交叉验证了 build_model）
- 4.5 s 打印 7 行；`stage1 L6 d384 = 22,670,801` 与真实 `train.py --smoke` 打印的 `params = 22,670,801` **完全一致**；`stage2 p8 L6 d384 = 20,460,929` 与 `--override patch=8,enc_channels=32;64;128,dec_channels=128;64;32` 构造的模型参数一致 → 参数统计无错。问题只在非法 shape 的 token 数（P2-14）。

## R12 requirements **没有漏 scipy**（怀疑 #17）
- `scipy>=1.10` 已在 `requirements.txt:4`；真正的问题是它在全仓库**从未被 import**（`np.quantile` 是 numpy，numpy 已声明）。没有缺失依赖（torch/numpy/PyYAML 都齐）。见 P2-15。

## R13 模型自测通过（README 的"16 项"数字差 1）
- `python src/tests/test_icc_flow.py` → **17 个 `[OK]`、0 FAIL、5.6 s**（source modes×4、weighted×2、forward×3、gradient、predict、predict_at、sigma×3、hinge/seg、hinge 口径等）。训练循环本身没有对应测试（`--smoke` 是唯一覆盖），这是 `train.py` 改动的主要测试缺口（建议加 1 个用假 96³ 数据的 2-step 端到端测试，钉住 scheduler/ckpt/NaN 行为）。

---

# 任务 B：重复造轮子判定

| 手写实现 | 更标准的替代 | 判定 | 理由 |
|---|---|---|---|
| `lr_at` + `LambdaLR` | `LinearLR`+`CosineAnnealingLR`+`SequentialLR` | **合理** | 已用官方 `LambdaLR`，只写 8 行 lambda；warmup 起点语义（首步=base/warmup）和 `total` 从数据长度动态算出，`SequentialLR` 也行但需要额外约定；无新增依赖。实测正确（R1）。 |
| `parse_overrides` | argparse（YAML 兜底默认值）/ OmegaConf / Hydra | **合理但有 bug** | 只有 ~25 行、无新依赖、HPO shell 脚本依赖 `key=value` 形式；对这么小的扁平配置是可接受的。但必须修逗号/方括号/截断/不可新增键四个坑（P2-8），或干脆用 `yaml.safe_load` 解析值。 |
| checkpoint 保存 | `torch.save` 惯例 | **合理** | 就是官方惯例；问题在键不全（P1-1），不是"重造轮子"。 |
| EMA | `torch.optim.swa_utils.AveragedModel` | **合理** | 29 行、自定义 warmup 公式；用 AveragedModel 可少写代码并自动保存 `n_averaged`，但非必须。 |
| 指标平均（`summarise` + 手工 mean） | `torchmetrics` / 逐 case tensor 累加 | **合理但应改实现** | 指标本身是领域自定义（恒等预测器=0），库替代不了；但聚合应改成 sum/count 累加（P2-18），空 mask 语义要统一（P1-5）。 |
| `synthetic_patients` | 无（测试夹具） | **合理** | 就是给 smoke 用的最小夹具，格式与真实 loader 一致（R6）。 |

---

# 对 18 条重点怀疑的逐条结论

| # | 怀疑 | 结论 | 对应条目 |
|---|---|---|---|
| 1 | `LambdaLR` 传进去的是不是第几步 | ✅ 是第 s 步，逐 step 实测对齐 | 合理 R1 |
| 2 | `warmup_ratio=0` 会除零吗 | ✅ 不会，有 `max(1,·)` 保护，真实 run 验证 | 合理 R2 |
| 3 | `total` 计算 / `--max-steps` 截断后 warmup | ✅ 计算正确；截断会按比例缩短 warmup（6 步时 warmup=0），属预期 | 合理 R3 |
| 4 | EMA 小 n 下 shadow≈当前权重，验证指标虚高/虚低？ | ⚠️ n=6 时 median 权重在最近 2 步（4.7% 滞后），early val≈raw model；不造成系统性虚高/虚低，但 smoke 的 val 本身是噪声 | 合理 R4 + P2-16 |
| 5 | `evaluate` 的 `sum/len` 遇 NaN 会污染 | ⚠️ 空 mask 在 HEAD 上返回 **0 而不是 NaN**（0 值稀释主判据，实测 -50% 偏置）；打了 nanmean 补丁后若整个 batch 全空 ROI → NaN 污染 → 永不保存 best.pt | **P1-5** |
| 6 | `do_dtime=True` 有没有调用点 | ❌ 没有（全仓库 0 处）；Δτ 指标从不计算，且 `predict_at` 签名与 `delta_t_response` 不兼容（TypeError） | **P2-6** |
| 7 | `best=-1e9` 时第一轮 val 是 NaN 会怎样 | ⚠️ `NaN > -1e9` 为 False → 永不保存 best.pt（若之后出现有限值才恢复）；全 NaN → 只有 last.pt + `best=-1000000000.0000` | **P1-3** 的子项 |
| 8 | `torch.save` 内容够 resume 吗 | ❌ 远不够：无 optimizer/scheduler/EMA 计数/RNG/epoch，且无 resume 代码；last.pt 只在结束时写 | **P1-1** |
| 9 | 梯度裁剪在 `opt.step()` 前 | ✅ 正确 | 合理 R5 |
| 10 | `opt.zero_grad(set_to_none=True)` 位置 | ✅ 正确（backward 前清上轮梯度，标准） | 合理 R5 |
| 11 | `synthetic_patients` 格式与 `patient_visits` 一致吗 | ✅ 一致：`(img(D,H,W), seg(D,H,W), int week)`，不是 `(1,D,H,W)`；真实 smoke 跑通 | 合理 R6 |
| 12 | `--smoke` 时 val 只有 2 病人，`dl_val` 会有 0 个 batch 吗 | ✅ smoke 下不会（val pairs=6 → 3 batch）；但真实数据若 val 全单-visit 病人会 0 batch → 静默无 best | 合理 R7 + P2-12 |
| 13 | 配置里列出但 `build_model` 未读取的键 | ❌ `dataset`、`model_type`、`num_workers_val` 被静默忽略；YAML 拼错键也不报错 | **P2-7** |
| 14 | `parse_overrides` 列表分支 `strip('[]')` 能处理 `[32,64]` 吗 | ❌ 不能：外层 `,` 先拆分导致 ValueError；可用语法是 `32;64` / `[32;64]`（未文档化）；空列表崩溃 | **P2-8** |
| 15 | `int(float(v))` 对负数/科学计数安全吗 | ✅ 负数/科学计数正常（-6、1e3、-1.5e-2）；但小数被静默截断（6.9→6） | 合理 R8 + P2-8 |
| 16 | HPO 脚本：heredoc/set -u、EPOCHS 拼接、regex 取最后、tmux 提示 | heredoc ✅ 安全；EPOCHS ✅ 正确；regex 取最后 ✅ = best（但无完成检查）；tmux/nohup ❌ 缺；另外无 fail-fast、不预检数据、假设 CWD、exit 0 | 合理 R9 + **P1-4** + **P2-9** |
| 17 | requirements 是否漏 scipy（`np.quantile`） | ❌ 不缺：scipy 已声明但**从未使用**；`np.quantile` 是 numpy | 合理 R12 + P2-15 |
| 18 | `.gitignore` 会漏 `docs/audit/` 吗 | ✅ 不会被忽略（默认会进 git）。我的意见：审计报告应当提交；若不想入仓再显式加 ignore。另缺 `*.safetensors`/`wandb/`/`.venv/` 等；HPO 日志全被 ignore 导致实验不可回溯 | **P2-17** |

---

# 附：复现命令

```powershell
# 环境
D:\ANACONDA\envs\ode\python.exe -V        # 3.10.20 / torch 2.13.0+cpu

# 官方 smoke（本报告所有 ckpt 证据的来源，~1.9 min，CPU）
cd D:\WM_NESDE\WM_ICC
D:\ANACONDA\envs\ode\python.exe src/train.py --config configs/lumiere.yaml --smoke --max-steps 6 --out checkpoints/audit_smoke

# 参数量表
D:\ANACONDA\envs\ode\python.exe probes/param_table.py

# 模型自测
D:\ANACONDA\envs\ode\python.exe src/tests/test_icc_flow.py    # 17 OK / 5.6 s

# 审计复现脚本（在工作区，不在仓库内）
cd D:\Users\李罗诚\Documents\deepseek-harness\default-workspace
D:\ANACONDA\envs\ode\python.exe _audit_train.py    # LR / EMA / 指标累计 / config / 数据格式 / overrides
D:\ANACONDA\envs\ode\python.exe _audit_train2.py   # ckpt 内容 / EMA-vs-raw val / NaN best / dtime / param_table shape
D:\ANACONDA\envs\ode\python.exe _audit_train3.py   # 配置键 / --smoke protocol / override 端到端 / requirements / README
D:\ANACONDA\envs\ode\python.exe _audit_train4.py   # val 子集病人覆盖 / --max-steps 边界 / resume / 行尾
D:\ANACONDA\envs\ode\python.exe _audit_train5.py   # 端到端 NaN 对抗（target / history / 空 val）
D:\ANACONDA\envs\ode\python.exe _audit_train6.py   # 端到端空 ROI 偏置（HEAD 版）
D:\ANACONDA\envs\ode\python.exe _audit_train7.py   # 空 ROI 与 nanmean 补丁的交互
& 'D:\git\Git\bin\bash.exe' -c "cd 'D:/Users/李罗诚/Documents/deepseek-harness/default-workspace' && bash _hpo_test.sh"
& 'D:\git\Git\bin\bash.exe' -c "cd 'D:/Users/李罗诚/Documents/deepseek-harness/default-workspace' && bash _hpo_test2.sh"
```

---

**统计：P0=0 P1=5 P2=15 合理=13**

> 一句话结论：训练循环的**数学**（LR 调度/EMA/裁剪/scheduler 时序）经逐 step 实测是正确的；真正威胁论文结论的是**实验层面**的五件事——验证集只取极少病人 + 取 max 选模、无 NaN 守卫、checkpoint 不可恢复、HPO 脚本吞掉失败、以及空 ROI 时主判据被静默扭曲（HEAD 版）/NaN 永不存 best（修复后版）。
