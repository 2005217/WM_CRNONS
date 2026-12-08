# ICC-WM 接通链路审计报告（eval.py / baselines.py / train.py 增强 / test_pipeline.py / 配置 / HPO）

- **审计对象**：`D:\WM_NESDE\WM_ICC`，最终核对 HEAD = **cf111a1**（`fix(eval): Δτ 扫描拆成"相对源的位移"与"相对最后一次观测的位移"`），工作树干净。
- **审查期间仓库在动**：审计开始时 HEAD 是 `3041c62`，期间作者自审提交了 `53dabca`（last.pt 补 optimizer/scheduler/EMA/RNG）、`3ae653c`（linear 负 dt、win_rate NaN 口径）、`cf111a1`（Δτ 源漂移拆分，并顺带把本报告初版入库）。本报告**所有条目都在 cf111a1 上重新运行验证**；发现 10 已按 cf111a1 改写为"剩余问题"。若之后仍有提交，请用工作区脚本重跑复核。
- **范围**：`src/eval.py`、`src/utils/baselines.py`、`src/tests/test_pipeline.py`（新增）；`src/train.py`（AMP / grad_accum / resume / early stop / dtime 日志 / 配置键校验）；`src/methods/icc_flow.py::predict_at`；`configs/lumiere.yaml`；`scripts/hpo_stage1.sh`。`utils/metrics.py`、`data_loaders/lumiere_pairs.py`、`utils/ema.py` 仅作为口径参照读取。
- **环境**：`D:\ANACONDA\envs\ode\python.exe`（torch 2.13.0+cpu / numpy 2.2.6 / PyYAML），**无 CUDA、无真实 LUMIERE 数据**。
- **方法**：逐行阅读 + 全部结论用真实执行验证。真实跑了：`src/train.py`（合成 np.save split，多种 override）、`src/eval.py`（真实 best.pt + 含空 ROI 的 tst split）、`scripts/hpo_stage1.sh`（Git Bash 沙箱 + stub python，覆盖成功/崩溃/SIGKILL/无 done-in/缺环境变量 5 种）、6 套测试；其余用构造 batch / 构造 checkpoint / CPU 版 GradScaler 状态机复现。
- **证据脚本**（工作区，不入库）：`_review_wiring.py` ~ `_review_wiring10.py`、`_review_workers.py`、`_review_mkdata.py`、`_hpo_test.sh`；运行产物在 `_review_tmp/`、`_hpo_sandbox/`。
- **当前测试状态（HEAD cf111a1）**：6 套全过 —— `test_pipeline`（端到端）、`test_baselines`（14 OK）、`test_pairs`（25）、`test_fixes`（11）、`test_attention`（8）、`test_icc_flow`（17）。

## 严重性汇总

| 级别 | 数量 | 含义 |
|---|---|---|
| P0 | **0** | 未发现"主判据结果算错"。`change_corr_roi` 的 NaN-aware + 按 count 加权聚合经实测与逐 case 平均严格一致（发现 R2）。 |
| P1 | **3** | `--resume` 已完成 run 必崩；fp16 GradScaler 的非有限梯度保护分支会让下一窗口崩溃；`grad_accum > 每 epoch batch 数` 时静默零更新但 exit 0。 |
| P2 | **17** | 口径/测试/效率/文档/边界问题，或只在特定配置/异常路径触发。 |
| 合理 | **14** | 重点怀疑方向里经实测确认正确的行为。 |

> 审查期间作者已自行修掉 3 个我原本会报的问题（`53dabca`、`3ae653c`）：resume 检查点缺 optimizer/scheduler/EMA 计数/RNG；`baseline_linear` 负 dt 爆炸；`win_rate` 把空 ROI 的 NaN 算成失败（并顺带使 ROI win_rate 的 count 加权重新自洽）。本报告只列**当前 HEAD 仍存在**的问题，这 3 条在"合理"里给出复验证据。

---

# P1 发现

## 发现 1
- **严重性**: P1
- **位置**: `src/train.py:503-505`（`save(..., epoch=ep, ...)`）、循环边界 `src/train.py:290-305,407`
- **类别**: BUG
- **现象**: 从"已经跑完/正常结束"的 `last.pt` 恢复（`--resume`，且 `num_epochs` 不变或调小）时，训练循环一次都不执行，随后 `UnboundLocalError: local variable 'ep' referenced before assignment`，进程 exit 1、不写任何检查点。
- **原因**: `start_epoch = int(ck['epoch']) + 1`；完成的 run 其 `epoch == num_epochs-1`，于是 `range(start_epoch, epochs)` 为空，`ep` 从未被赋值，而循环后的最终 `save` 无条件引用 `epoch=ep`。
- **验证**:
  ```
  # 先跑一个 num_epochs=1 的完整 run（写 last.pt: epoch=0, step=5），再同配置 resume
  python src/train.py --config configs/lumiere.yaml --out .../fin --override "...num_epochs=1..."
  #   done in 0.0 min, best val change_corr=0.0949
  python src/train.py --config configs/lumiere.yaml --out .../fin_resume \
      --resume .../fin/last.pt --override "...num_epochs=1..."
  #   resumed from .../fin/last.pt at epoch 1 step 5 (best=0.0949)
  #   Traceback (most recent call last):
  #     File "src/train.py", line 504, in main
  #       step=step, epoch=ep, best=best, n_skipped=n_skipped),
  #   UnboundLocalError: local variable 'ep' referenced before assignment
  # RESUME_EXIT=1
  ```
- **建议**: 循环前 `ep = start_epoch - 1`（或 `last_ep = start_epoch - 1` 全程维护）；并对 `start_epoch >= epochs` 打印明确信息（"run already finished, nothing to do"）后正常 return 0。补一条 `--resume` 从"完成 run"恢复的测试。

## 发现 2
- **严重性**: P1
- **位置**: `src/train.py:437-448`（`scaler.unscale_(opt)` 后 `not isfinite(gn)` 分支直接 `continue`）
- **类别**: BUG
- **现象**: `amp_dtype=fp16`（或 GPU 不支持 bf16 回退 fp16）时启用了 GradScaler。一旦某窗口反传出的梯度非有限，代码 `unscale_` 后跳过 `scaler.step()/update()`；**下一个窗口**再次 `scaler.unscale_` 会抛 `RuntimeError: unscale_() has already been called on this optimizer since the last update()`，训练直接崩——而这个分支正是为"训练已经发散"准备的保护，最需要它的时候崩。
- **原因**: PyTorch `GradScaler` 对每个 optimizer 维护 `OptState`：`unscale_()` 后必须 `step()`+`update()`（或至少 `update()`）才能复位到 `UNSCALED` 之外的合法状态；只 `zero_grad()+continue` 留在 `UNSCALED`，下一次 `unscale_` 触发断言。
- **验证**（CPU 版 GradScaler 可完整复现该状态机）:
  ```
  sc = torch.amp.GradScaler('cpu', enabled=True)
  sc.scale(l1).backward(); sc.unscale_(o)       # train.py:437
  o.zero_grad(set_to_none=True)                 # train.py:443 分支，跳过 step()/update()
  sc.scale(l2).backward(); sc.unscale_(o)
  #   RuntimeError: unscale_() has already been called on this optimizer
  #   since the last update().
  # torch 源码（inspect GradScaler.unscale_）:
  #   if optimizer_state["stage"] is OptState.UNSCALED:
  #       "unscale_() has already been called on this optimizer since the last update()."
  ```
- **建议**: 在 `not isfinite(gn)` 分支里先 `scaler.update()`（让 scaler 复位并降 scale）再 `zero_grad()/continue`；或去掉手写 unscale 检查，改用 `scaler.step(opt)` 内置的 found_inf 跳过（`clip_grad_norm_` 可对 `scaler.unscale_` 后的梯度做，但必须配对 `update`）。注意默认配置是 bf16（scaler disabled），所以这条是 fp16 路径专有。

## 发现 3
- **严重性**: P1
- **位置**: `src/train.py:270-271`（`steps_per_epoch = max(1, len(dl_trn)//grad_accum)`）与 `src/train.py:410-435`（micro 计数）
- **类别**: BUG
- **现象**: 当 `len(dl_trn) < grad_accum`（例如小数据调试、或 `grad_accum` 调大）时，每个 epoch 只采到 `micro < grad_accum` 个 batch 就结束，**整个 run 一次 optimizer.step() 都不执行**；但脚本照常打印 val 曲线、写 best.pt/last.pt、`done in ... best val change_corr=...`、exit 0。等于"随机初始化模型 + 一份看起来成功的日志"。
- **原因**: `max(1, ...)` 让 `total = 1*epochs >= 1`，但内层循环永远不会 `micro == grad_accum`，`step` 恒为 0；没有任何"本 epoch 没产生优化步"的断言。
- **验证**（合成 trn split 只有 1 个 pair → 1 个 batch；`grad_accum=2`）:
  ```
  python src/train.py --config configs/lumiere.yaml --out .../tiny \
      --override "...num_epochs=2,grad_accum=2..."
  #   pairs: train=1  val=2
  #   [val ep 0] change_corr_roi=-0.1481 ...   （与 [val ep 1] 完全相同）
  #   done in 0.0 min, best val change_corr=-0.1481 (skipped 0 non-finite steps)
  # TINY_EXIT=0
  # last.pt: step=0  epoch=1  ema_n_updates=0  best=-0.1481
  ```
- **建议**: `len(dl_trn) < grad_accum` 时直接 `raise SystemExit`；或在 epoch 结束时若 `step` 未增加则打印 `[ERROR] no optimizer step in epoch` 并 exit 非 0。同时把 `steps_per_epoch` 与实际 flush 逻辑统一（见发现 4）。

---

# P2 发现

## 发现 4
- **严重性**: P2
- **位置**: `src/train.py:270`、`src/train.py:428-435`
- **类别**: BUG（数据浪费 / 训练协议不精确）
- **现象**: `len(dl_trn)` 不能被 `grad_accum` 整除时，每个 epoch 末尾不足一个窗口的 micro-batch 被**静默丢弃**（梯度留在 `.grad` 里，下个 epoch 开头 `zero_grad` 清掉），且从未 flush。10 个 batch、`grad_accum=3` 时每 epoch 只做 3 步（消耗 9 个 batch），1 个 batch（10% 数据）从未参与训练。
- **原因**: `for batch in dl_trn` 全量迭代，但 `micro < grad_accum` 时 `continue`，epoch 结束不补一次 step；`steps_per_epoch = len//g` 也按向下取整算，二者一致地"少学"。
- **验证**:
  ```
  # 20 pairs, bs=2 -> 10 batches, grad_accum=3, num_epochs=2
  ep 0 step 1..3 ; ep 1 step 4..6 ; done in ...（每 epoch 只有 3 步 = 9 batch，1 batch 丢弃）
  ```
- **建议**: 显式选择并写进配置：要么 `drop_last=True` + 文档说明，要么在 `micro > 0` 时于 epoch 末尾补一次 `clip/step/ema`（注意与新 epoch 的 `zero_grad` 顺序）；并打印 `batches_used/epoch`。

## 发现 5
- **严重性**: P2
- **位置**: `src/train.py:419-429`（非有限 loss 跳过时 `step += 1`）、`src/train.py:444,454`（`step` 同时用于 total 判断和日志）
- **类别**: BUG（训练计划/日志口径）
- **现象**: 非有限 loss 被跳过时仍 `step += 1`，但 `sched.step()`/`ema.update()` 不执行。`step` 因此不再等于优化步数：LR 余弦计划按 `step` 提前"用完"，实际优化步数少；`ema_n_updates`、`sched.last_epoch` 与 `step` 对不上（实测 skip 3 次：step=10、ema_n_updates=7、sched_last_epoch=7，最后一步 LR 仍 2.06e-05 未退火到 0）。
- **原因**: 一个 `step` 变量同时承担"数据尝试次数（用于 total/停止条件）"和"优化步索引（用于 LR/日志/resume）"两种语义；skip 分支只给前者 +1。
- **验证**:
  ```
  # data_nan：患者 0 的 visit-1 图像含 NaN -> 每 epoch 有 1 个 batch loss=nan
  [WARN] non-finite loss at step 2, skipping (1 total)
  [WARN] non-finite loss at step 4, skipping (2 total)
  [WARN] non-finite loss at step 9, skipping (3 total)
  done in 0.0 min, best val change_corr=0.1035 (skipped 3 non-finite steps)
  # last.pt: step=10  ema_n_updates=7  sched_last_epoch=7  n_skipped=3
  ```
- **建议**: 拆成 `opt_step`（真优化步，驱动 LR/EMA/resume/total）与 `attempt`（含 skip，仅用于日志）；或 skip 时同步 `sched.step()`/`ema.update()` 并接受"空步"。至少把 `total` 与停止条件绑定到 `opt_step`。

## 发现 6
- **严重性**: P2
- **位置**: `src/train.py:293-309`（resume 恢复项）、`src/train.py:315-321`（save 的 `cuda_rng`）、`src/train.py:270-278`（resume 后重算 total/warmup）
- **类别**: BUG（resume 不逐位一致 / 易误用）
- **现象**: `--resume` 的"happy path"已修好（model/ema/optimizer/scheduler/step/best/ema_n_updates 都能恢复，见 R10），但仍有多处不一致：① `cuda_rng` 只保存（315-321）**从未恢复**，`n_skipped` 只保存不恢复；② GradScaler 的 scale 状态未保存/恢复（fp16 时 resume 从头开始 65536 的 scale）；③ `random`/`np.random` 在启动时 seed，但 resume 不恢复，只有 torch RNG 被恢复；④ 从 `best.pt` resume 时没有 optimizer/scheduler/`best` 三个键，`best` 会被读成 `-1e9`（`ck.get('best', -1e9)`），优化器/scheduler 静默从头开始；⑤ resume 时 `total`、`warmup` 按当前 `num_epochs`/`--max-steps`/数据长度**重算**，若与崩溃前不同，LambdaLR 的余弦形状改变，LR 会跳变。
- **原因**: save 只挑了部分状态；resume 未校验 checkpoint 完整性；LR 计划与 `total` 强耦合。
- **验证**:
  ```
  # ① grep：cuda_rng 只出现在 src/train.py:320（save），全仓库无 set_rng_state_all
  # ④ best.pt keys = ['cfg','ema','epoch','model','score','step','val','val_on']
  #    （无 optimizer/scheduler/best）
  # ⑤ 同一 last.pt、max-steps 4 -> 8 resume：
  #    base:    ep 0 step 4 lr 0.00e+00
  #    resume:  resumed ... at epoch 1 step 4 ; ep 1 step 5 lr 3.09e-05
  #    （total 由 4 变成 8，lr_at(5) 从 0 跳到 3.09e-05）
  ```
- **建议**: save 时把 `scaler.state_dict()`、`torch.cuda.get_rng_state_all()`、`np.random.get_state()`、`random.getstate()` 一并存（或明确文档"只保证 torch CPU RNG 可复现"）；resume 时恢复 cuda_rng/scaler；从 best.pt resume 时打印 `[WARN] no optimizer state, starting fresh`；在 resume 时若 `total/warmup` 与 checkpoint 中记录的不一致则拒绝或告警（把 `total`/`warmup` 也存进 last.pt）。

## 发现 7
- **严重性**: P2
- **位置**: `src/train.py:116-134`（`synthetic_patients` 固定 `shape=(96,96,64)`）、`src/train.py:227-229`（`--smoke` 分支不传 `in_shape`）
- **类别**: BUG（smoke 路径与新配置键 `in_shape` 不兼容）
- **现象**: 新增/显式化 `in_shape` 配置后，文档推荐的快速路径 `--smoke` 仍生成 96×96×64 合成数据；一旦用 `--smoke --override in_shape=[32;32;16],...`（CPU 上想快速冒烟的自然做法）会以难懂的 shape 错误崩溃。
- **原因**: `synthetic_patients()` 的 shape 是写死默认参数，`main` 的 smoke 分支不传 `tuple(cfg['in_shape'])`。
- **验证**:
  ```
  python src/train.py --config configs/lumiere.yaml --smoke --max-steps 1 \
    --override 'in_shape=[32;32;16],patch=16,depth=2,width=64,heads=4,
                enc_channels=[16;32;64;128],dec_channels=[64;32;16;8],num_workers=0'
  # RuntimeError: shape '[2, 2, 4, 64]' is invalid for input of size 36864
  #   (dit3d.py:367, ConvStem 按 in_shape 切 token 但数据仍是 96x96x64)
  # SMOKE_SMALL_EXIT=1
  ```
- **建议**: `pats = synthetic_patients(shape=tuple(cfg.get('in_shape', (96,96,64))))`；这也让 HPO/调试不必造真实 npy。

## 发现 8
- **严重性**: P2
- **位置**: `src/eval.py:298-308`
- **类别**: BUG（结果覆盖 / 可追溯性）
- **现象**: `--out` 默认 `eval/{split}`，无时间戳/run 标签，且 `summary.json`、`per_case.csv` 都是 `'w'` 直接覆盖。对同一 split 评估第二个 checkpoint 会静默覆盖第一个。
- **原因**: 输出目录只按 split 命名；没有"目标已存在"检查。
- **验证**:
  ```
  # cwd=workspace, 不传 --out
  run1: best.pt, which=ema  -> eval/tst/summary.json checkpoint=.../best.pt
  run2: last.pt, which=model -> eval/tst/summary.json checkpoint=.../last.pt
  # 同一路径文件被重写；RUN1 csv mtime 20:14:11 -> RUN2 20:14:14
  ```
- **建议**: 默认 `eval/{split}/{ckpt_parent}/{step or timestamp}`；或目标存在时报错，提供 `--force`。至少把 ckpt 名写进目录名。

## 发现 9
- **严重性**: P2
- **位置**: `src/eval.py:48`、`src/train.py:294`
- **类别**: BUG（安全/健壮性，非功能错误）
- **现象**: 两处 `torch.load(..., weights_only=False)`。torch 2.6+ 默认 `weights_only=True`；本仓库 checkpoint 只含 dict/list/float/str/Tensor（`cfg`、`val`、`rng` ByteTensor、optimizer state），不需要关闭安全反序列化。
- **原因**: 可能为兼容旧版 torch 而写，但当前环境（2.13）完全支持 `weights_only=True`。
- **验证**:
  ```
  torch.load(runs/base/last.pt, weights_only=True)  -> OK (keys: best,cfg,cuda_rng,ema,...)
  torch.load(runs/base/best.pt, weights_only=True)  -> OK
  ```
- **建议**: 默认 `weights_only=True`，需要时加 `--unsafe-load` 开关。

## 发现 10
- **严重性**: P2
- **位置**: `src/eval.py:176-222`（`delta_t_sweep`，cf111a1 后）、`src/train.py:378-383`（训练期 dtime 仍用旧口径）、`src/utils/metrics.py:131-173`（`delta_t_response` 未同步）
- **类别**: 指标口径错（源漂移的核心已修，但 train 侧未同步 + 仍有 OOD/单 batch/噪声源问题）
- **现象**: cf111a1 已把 eval 侧拆成 `|pred - source(h)|`（模型自己的运动，`v=0` 时恒 0）与 `|pred - last_obs|`（含源漂移）+ `source_drift`，并把 monotone 改到 from_source 上——这部分**已验证修好**（见验证 M1）。仍存在的剩余问题：
  1. **train.py 侧的 dtime 没有同步**：`train.py:383` 仍调用 `M.delta_t_response`（`utils/metrics.py:131-173`，anchor 口径、返回键 `displacement`），训练日志里打印的位移/单调性仍然混着源漂移；而 `docs/EXPERIMENT_PLAN.md:136` 把"Δτ-response 单调性"当"检测是否学到变化"的判据。也就是说 eval 与 train 报的量不同、键名不同（`displacement` vs `displacement_from_source/anchor/source_drift`），`best.pt` 里 `val['dtime']` 与 eval 的 `summary.json['dtime']` 结构不一致。
  2. 仍只对**第一个 batch** 做 sweep（bs=2，2 个病人，`src/eval.py:195`），统计噪声大。
  3. horizons `(4,13,26,52,104)` 仍是**绝对周数**加到 `t_last` 上，104 周 = 2 年；真实 tst 观测周 5..55 时查询周被推到 109/130，完全在分布外（OOD），却仍参与 monotone。
  4. 新实现直接调用私有 `model._source(...)`（`src/eval.py:209`）；对 `source_mode='noise'`（config 注释里的合法选项）`_source` 每次调用都重新抽噪声，sweep 里的 `_source` 与 `predict()` 内部各抽一次 → `displacement_from_source` 实测 ~1.0-1.2，完全无意义（见验证 M2）。
  5. `summary.json` 的 `dtime` schema 变了（旧键 `displacement` 不存在了）；仓库内已同步（test_pipeline 更新），但任何外部读旧键的脚本会 KeyError。
- **原因**: 核心修法只改了 eval 的一份实现；`metrics.delta_t_response` 与 train.py 的调用点没有同步；`next(iter(loader))` 只为省算力；horizons 是手写常量；`_source` 是确定性假设不成立（noise 模式）。
- **验证**（HEAD cf111a1）:
  ```
  # M1 构造 v==0 模型（predict 返回与 _source 完全相同）：
  displacement_from_source = [0.0, 0.0, 0.0, 0.0, 0.0]   # 修好了
  displacement_from_anchor = [0.004,0.013,0.026,0.052,0.104]
  source_drift             = [0.004,0.013,0.026,0.052,0.104]  # == from_anchor
  monotone (from_source)   = 0.0
  # 真实 best.pt + tst（eval.py 实跑）：
  dtime keys = ['displacement_from_anchor','displacement_from_source',
                'horizons','monotone','source_drift']
  from_source = 0.008365 恒定（该模型输出与 query time 几乎无关）; monotone=0
  from_anchor = 0.008365 -> 0.007960（下降，源漂移）; source_drift 0 -> 0.000435
  query weeks for h=104: [109.0, 130.0]（tst 观测周 5..55）
  # M2 real ICCFlow(source_mode='noise')：from_source=[1.19,1.15,1.04,1.07,1.16]
  # M3 train.py 旧口径：metrics.delta_t_response keys=['displacement','horizons','monotone']
  ```
- **建议**: ① `metrics.delta_t_response` 与 eval.py 的新口径合并成**一份**，train.py 调用同一个函数（并在 `best.pt` 里存同一 schema）；② horizons 改成"相对 target 周"或限制在观测到的 dt 分位数内（104 周只用来说明 panic，并显式标 OOD）；③ sweep 至少跨 N 个 batch 或在全 val/tst 上聚合；④ 避免调私有 `_source`：让 `predict` 返回 `(pred, source)` 或加一个 `predict_with_source`，并为 `source_mode='noise'` 禁用/单独解释 from_source；⑤ 若保留旧键，可在 summary 里同时写 `displacement`（= from_anchor）做兼容。

## 发现 11
- **严重性**: P2
- **位置**: `src/eval.py:121-159`（summary 键与 per-case 列）
- **类别**: 测试缺口 / 数据完整性（无法从 CSV 复算 win_rate_roi）
- **现象**: (a) `per_case.csv` 只有 `{name}_nrmse_anchor`（全卷版），**没有 ROI 版 anchor 误差**，因此 `win_rate_roi` 无法从 CSV 独立复算/审计；(b) `M.summarise` 在每个 method 下都写一份 `nrmse_anchor_*`/`mse_anchor_*`，summary 里 4 个 method 的 anchor 指标完全相同（各重复 4 份），per-case CSV 同理，既占空间又容易被误读成"每个 method 的 anchor"。
- **原因**: anchor 指标与 method 无关，但聚合循环按 method 复制；ROI anchor 只算了全卷版就被略过。
- **验证**:
  ```
  per_case.csv columns: model_nrmse, model_nrmse_anchor, model_change_corr,
    model_nrmse_roi, model_change_corr_roi, lci_..., mean_..., linear_...
    -> 无 *_nrmse_anchor_roi / *_mse_anchor_roi
  summary: nrmse_anchor_*_full = {model:0.025489055862029392,
    lci:0.025489055862029392, mean:0.025489055862029392,
    linear:0.025489055862029392}  （四个完全相同）
  ```
- **建议**: 加 `{name}_nrmse_anchor_roi`（或直接存每 case 的 anchor MSE ROI）；anchor 指标只在 summary 顶层出现一次（`nrmse_anchor_full/roi`），不要按 method 复制。

## 发现 12
- **严重性**: P2
- **位置**: `src/eval.py:162-168`（`nanavg`）；`src/train.py:326-333,369-371`
- **类别**: 指标口径错（残留的 count 权重假设）
- **现象**: `nanavg` 的权重是 batch 的**case 数** `b`，但 `M.summarise` 内部的 `nanmean` 会剔除 NaN case。因此当 batch 内出现 NaN（数据损坏/全 NaN 样本）时，`_full` 指标的实际有效 case 数 < b，仍按 b 加权 → 与"逐 case 平均"不再等价。ROI 侧因为权重是 `n_roi` 且空 ROI 已由 metrics 层 NaN 化，这条不影响；影响的是 `_full`。3ae653c 修 win_rate 后，`win_rate` 自己也做了 NaN 过滤，但 `nrmse/mse/change_corr` 没有 count 修正。
- **原因**: `nanavg` 只知道 `(value, count)`，不知道 value 内部实际跳过了几个 case。
- **验证**（构造 batch1=[NaN case + 正常 case]、batch2=[两个正常 case]，让两批均值不同）:
  ```
  per-case model_nrmse = [nan, 0.5, 0.1, 0.1]
  summary nrmse_model_full = 0.30000001192092896
  正确 NaN-aware 逐 case 平均 = 0.23333334811031659
  代码等价于 (0.5*2 + 0.1*2)/4 = 0.3
  ```
- **建议**: `M.summarise` 同时返回每个指标的 `valid_count`（或直接返回 per-case 向量），`nanavg` 用 valid_count 加权；至少对 `_full` 也一样。

## 发现 13
- **严重性**: P2
- **位置**: `src/tests/test_pipeline.py:86-87`（"collate pad 槽为假"）、`:106-110`（baseline 有界）、`:118-123`（死变量 `m1`）
- **类别**: 测试缺口（恒真断言）
- **现象**: ① `not bool(batch['vol_mask'][:, :v].sum(1).gt(v).any())` 数学上恒为真（每行最多 v 个 True，`sum > v` 不可能），把历史 bug"pad 槽被标 True"原样复现出来它仍然通过；② `baseline[...] 有界` 检查对 `linear` 无意义：`baseline_linear` 末尾 `clamp(0,1)`，即使外推系数爆炸到 4e7、整卷饱和成 1.0，也照样 `[0,1]` 通过；③ `m1` 定义后未使用。
- **原因**: 断言写成了"不可能失败的形式"；边界检查代替了数值公式检查。
- **验证**:
  ```
  vol_mask 全 True（最坏情况，pad 槽全被标真）:
    vol_mask[:, :v].sum(1) = [4, 4] ; ".gt(v).any()" -> False ; 测试 PASS
  baseline_linear 在时间戳乱序（dt=-10）时旧实现: out 全 1.0 -> 有界检查 PASS
  ```
- **建议**: 改成真正检查契约：`mask[:, v].all()`、`mask[i, :vi].all()`、`mask[i, vi:v].any() == False`（需要从 batch 恢复每行真实长度）；baseline 用"等距外推数值 == 期望值"（如 `0.4 + 0.2*1 == 0.6`，测试作者在 `test_baselines.py` 已经这么写了）+ `linear` 的负 dt/越界行为，而不只是 bounds。

## 发现 14
- **严重性**: P2
- **位置**: `src/tests/test_pipeline.py:144-176`
- **类别**: 测试缺口（新接通的链路几乎没有行为断言）
- **现象**: end-to-end 测试对 eval.py 只断言了：退出码 0、文件存在/非空、method 集合、`dtime` 里几个键存在且长度 5、LCI 的 change_corr≈0。以下都**没有**覆盖：空 ROI / `win_rate_roi` 聚合（正是 3ae653c 之前静默错的那个量，当时测试仍然全绿）、`--limit-batches`、`--which model`、`--resume`（发现 1 会崩）、`save_every`、`grad_accum` 步数、`--smoke` + `in_shape`、per_case.csv 与 summary 的一致性、Δτ 数值语义。cf111a1 后新增的 Δτ 断言仍然只检查 `displacement_from_source`/`source_drift`/`displacement_from_anchor` **三个键存在**，不检查"v=0 模型 from_source≈0""曲线随 h 单调"这类数值性质；源漂移这个缺陷本身又是作者自审（不是测试）发现的。
- **原因**: 测试目标是"链路不崩"，不是"链路算对"；且新增的 `test_baselines.py` 只覆盖 metrics/baselines 层，不覆盖 eval.py 的聚合与 CLI 分支。
- **验证**: `cf111a1` 提交信息自述"自审发现 Δτ 扫描的口径缺陷"；本审计在 `3ae653c` 上实测该缺陷（`v=0` 模型 from_anchor 仍从 0.004 漂到 0.104）时，仓库原有 6 套测试全绿。
- **建议**: 至少补三条回归：① 构造含空 ROI 的小 split，断言 `summary['win_rate_model_roi'] == 从 per-case 复算的 case-level 值`；② `--resume` 从完成 run 恢复返回 0 而不是 traceback；③ 用 fake model 断言 Δτ：`predict==source` 的模型 `displacement_from_source` 全 0、`displacement_from_anchor` 随 h 增长；"恒速外推"模型 from_source 随 h 严格增、monotone==1。此外覆盖 `--limit-batches`/`--which model`/`--smoke+in_shape`。

## 发现 15
- **严重性**: P2
- **位置**: `src/tests/test_pipeline.py:20-21,56,177-179`
- **类别**: 测试缺口（资源泄漏 / 不可移植）
- **现象**: `tempfile.mkdtemp(prefix='icc_e2e_')` 创建的目录从不清理（无 try/finally、无 `TemporaryDirectory`），每跑一次泄漏约 18–25 MB（含 best.pt/last.pt 各 ~3 MB + 数据）；实测机器上已积累 **8 个目录 / 156 MB**（本轮又新增一个）。另外 `REPO = r'D:\WM_NESDE\WM_ICC'`、`PY = r'D:\ANACONDA\envs\ode\python.exe'` 写死，换机器/服务器（Linux，无该 python 路径）测试直接不可用。
- **原因**: 用 `mkdtemp` 而非上下文管理器；路径硬编码（其他测试用 `Path(__file__).resolve().parent...`）。
- **验证**:
  ```powershell
  Get-ChildItem $env:TEMP -Directory -Filter 'icc_e2e_*'
  # 8 个目录，合计 156.1 MB（每个 5.8–25 MB）
  ```
- **建议**: `with tempfile.TemporaryDirectory(prefix='icc_e2e_') as td:`（失败也自动清理）；`REPO = Path(__file__).resolve().parents[2]`、`PY = sys.executable`，并允许 `ICC_PY` 环境变量覆盖。

## 发现 16
- **严重性**: P2
- **位置**: `configs/lumiere.yaml:16` 与 `configs/lumiere.yaml:60`
- **类别**: BUG（配置静默覆盖）
- **现象**: `batch_size: 2` 在文件中出现两次（data 段与 optimisation 段）。PyYAML 对重复键**静默取后一个**；当前两处都是 2 所以无行为差异，但任何一方改成不同值都会静默生效后者，且 `yaml.safe_load` 不报错、`build_model_empty_keys` 校验也看不出。
- **原因**: 编辑时复制了同一行。
- **验证**:
  ```
  raw.count('batch_size:') = 2 ; yaml.safe_load(...)['batch_size'] = 2（后一个）
  ```
- **建议**: 删除 data 段重复行（保留 optimisation 段或反之），并在 CI 前用 `yaml.compose` 查重复键（研究代码可只留这条）。

## 发现 17
- **严重性**: P2
- **位置**: `src/train.py:54-67`（known key 集合）、`src/train.py:203-212`（校验逻辑）
- **类别**: BUG（配置校验名不副实 + 死键）
- **现象**: 注释说 "Reject silently-ignored config keys ..."，实际只 `print('[WARN] ...')` 并继续训练（实测未消费键 `amp_typo` 照常跑完、exit 0）；同时 known 集合里列了 `dtime_batch`，但全仓库没有任何代码读取它——如果用户把它写进 config，`unknown` 检查不会告警（它在 known 里），却完全不生效。`dataset_location` 同理（YAML 里没有；`main` 走环境变量），属于"允许但无用"。
- **原因**: known 集合是手写白名单，没有和真实消费点绑定；注释与实现不一致。
- **验证**:
  ```
  # workspace 配置副本 + "amp_typo: true" + "seg_aux_w: 0.1"
  [WARN] config keys not consumed by train.py: ['amp_typo']
  # 训练继续 -> done in ... best val change_corr=0.1259 ; BADCFG_EXIT=0
  # grep dtime_batch -> 只在 train.py:66 known 集合出现
  ```
- **建议**: 要么真的 raise（默认推荐，研究代码 fail-fast），要么把注释改成 "warn"；删掉 `dtime_batch`（或真正接通它）；`dataset_location` 保留则注释说明"env 优先"。

## 发现 18
- **严重性**: P2
- **位置**: `src/train.py:287`
- **类别**: 风格/兼容性
- **现象**: torch 2.13 已废弃 `torch.cuda.amp.GradScaler(args...)`，每次训练 stderr 都打一条 `FutureWarning: ... Please use torch.amp.GradScaler('cuda', args...)`；在 HPO 6 组日志里会重复出现，也会把 stderr 污染成"有警告=可能有错"的假信号。
- **原因**: 旧 API。
- **验证**: 每次真实运行都出现该 FutureWarning（见发现 1 的日志）。
- **建议**: `from torch.amp import GradScaler; scaler = GradScaler('cuda', enabled=(amp_dtype is torch.float16))`（对 CPU/无 CUDA 构建，`enabled` 由 device 决定，可保持 `enabled=(amp_dtype is torch.float16)`）。

## 发现 19
- **严重性**: P2
- **位置**: `src/eval.py:59-82`（`build_model` 复制）、`src/eval.py:176-222`（`delta_t_sweep` 复制）、`src/eval.py:162-168` 与 `src/train.py:326-333`（`_nanavg` 复制）
- **类别**: 效率/可维护性
- **现象**: `eval.py` 重新实现了 `train.py` 的 `build_model`（20 个 cfg 键的映射逐字重复）；Δτ sweep 又重写了一遍 `metrics.delta_t_response`——cf111a1 只改了 eval 的这份（新增 `displacement_from_source/source_drift`），metrics 的旧实现仍是 anchor 口径、键名 `displacement`，导致 **eval 与 train 报同一个"Δτ 响应"却是两个量/两套 schema**（见发现 10）；`evaluate` 的加权平均也在两处各写一份。任何一处口径修改都要同步两份：`win_rate` 修复只改了 metrics 层，eval/train 两份 `_nanavg` 仍各自假设 count；Δτ 修复只改了 eval 层，train 侧没跟上。
- **原因**: 新文件从 train.py 复制而不是 import（train.py 有 `main()` 但 import 无副作用，可以直接 import）；Δτ 有两份独立实现。
- **验证**: `grep -n "def build_model" src/train.py src/eval.py` 两处；`def _nanavg`/`def nanavg` 两处；`delta_t_response`（metrics.py:131-173，键 `displacement`）与 `delta_t_sweep`（eval.py:176-222，键 `displacement_from_source/...`）两套 schema。
- **建议**: `eval.py` 从 `train.py` import `build_model`/`_nanavg`（或抽到 `utils/`）；Δτ 只保留一份实现（`metrics.delta_t_response` 改成 from_source 口径），train/eval 调同一个函数。

## 发现 20
- **严重性**: P2
- **位置**: `src/utils/baselines.py:37-44`（`last_valid_index` 末尾 `clamp_min(0)`）、`src/eval.py:105-108`
- **类别**: BUG（边界行为静默）
- **现象**: 全 padding 行（mask 全 False）时 `last_valid_index` 返回 0，`baseline_lci` 于是返回第 0 槽（零体积），`baseline_mean` 返回全 0（`clamp_min(1.0)` 兜底），`eval.py` 的 anchor 也拿第 0 槽。当前 `collate` 保证每行至少 1 个历史（`min_history>=1`），所以**当前不可达**；但函数是公共工具（左补齐/未来 loader/手工 fixture 都可能出现全空行），会静默把"零体积"当成真实 anchor，指标看起来仍然正常。
- **原因**: `clamp_min(0)` 把"没有合法下标"（-1）映射成了合法下标 0。
- **验证**（构造全 padding 行）:
  ```
  mask = [F,F,F,F,(state)] ; last_valid_index(mask[:, :4]) = 0
  lci  = [0.0, 0.0, 0.0]      # 零体积
  mean = [0.0, 0.0, 0.0]
  linear 在左补齐（[F,T,F,F]）时正确回退到最后真实访视（0.7）-> 行为本身正确
  ```
- **建议**: 全 padding 行返回 -1 并在调用处 `raise ValueError('empty history row')`；或在 `last_valid_index` 用 `torch.where(valid.any(1), max_idx, -1)`，让下游显式处理。单测覆盖左补齐/右补齐/全 False（作者新增的 `test_baselines.py` 已覆盖 idx 本身，但 `eval.py` 的 anchor 路径没有）。

---

# 合理（重点怀疑方向里实测正确的部分）

## 发现 R1
- **严重性**: 合理
- **位置**: `src/eval.py:90-130,225-241`
- **类别**: 合理
- **现象/结论**: `evaluate()` 的 `keys` 初始化与 `setdefault` 路径完整：第一个 batch 的 model 建 key，后续 lci/mean/linear 全部补齐；`markdown_table` 的 `f'{k}_{name}_full/roi'` 与 summary 键严格一致，不会出现 `n/a` 或 KeyError。
- **验证**:
  ```
  summary keys = 50（6 metric × 2 mask × 4 method + n_cases + n_empty_roi）
  missing metric/method keys = [] ; unexpected keys = []
  markdown_table(...).count('n/a') = 0
  ```
- **建议**: 无。

## 发现 R2
- **严重性**: 合理
- **位置**: `src/eval.py:127-170`；`src/utils/metrics.py:90-135`
- **类别**: 合理
- **现象/结论**: `nanavg` 用 `(batch 内 nanmean 值, case 数)` 加权，对"逐 case 后平均"的 `nrmse/mse/change_corr` **严格等价于逐 case 平均**（两种算法差 ≤1e-9）；`n_roi==0` 的 batch 被跳过（不除零）；全空 ROI 时 ROI 指标为 NaN、markdown 打 `n/a`；3ae653c 把 `win_rate` 改成剔除 NaN case 后，ROI win_rate 的 count 加权也重新自洽（e2e 实测与 case-level 一致）。
- **验证**:
  ```
  nrmse_model_full:   summary 0.29433121 == 逐 case mean 0.29433121
  change_corr_model_full: summary 0.84573594 == 0.84573594
  nrmse_model_roi:    0.0192809028（summary）vs 0.0192809030（逐 case）  // float 累积
  n_roi=0 的 batch：被跳过；全空 ROI：nrmse_roi=nan, markdown n/a=8
  win_rate_roi：e2e（2/6 空 ROI）summary=1.0 == 真实 case-level 1.0；
                受控 batch 中 summary=0.3333 == 1/3
  ```
- **建议**: 无（发现 12 是"NaN 数据"下的残留，不是这条）。

## 发现 R3
- **严重性**: 合理
- **位置**: `src/eval.py:140-159`；`src/utils/metrics.py:32-87`
- **类别**: 合理
- **现象/结论**: 逐 case `row` 用 `pred[i:i+1]` 切单样本重算 `mse/change_correlation`，与整 batch 的结果**逐位一致**（full 与 ROI mask 都是），因为这两个指标本来就是逐样本独立计算；mask 语义（空 ROI → NaN）在单样本与 batch 两条路径一致。
- **验证**:
  ```
  B=4，含 1 个空 ROI case：
  max|mse(batch) - mse(single)|（nan-safe）= 0.0
  max|change_corr(batch) - change_corr(single)| = 0.0
  整条 eval 端到端：max|per_case row - 单样本复算| = 0.0
  ```
- **建议**: 无（`mse_anc` 在每个 method 循环里重复算 4 次，纯效率，可提为 P2 备注）。

## 发现 R4
- **严重性**: 合理
- **位置**: `src/eval.py:283-292`
- **类别**: 合理
- **现象/结论**: `--limit-batches` 用生成器包 loader 可正常工作；`n_cases` 按真实 case 数累计，summary 键仍完整，`delta_t_sweep` 仍用原 loader 的第一个 batch（不受 limit 影响）。
- **验证**:
  ```
  --limit-batches 1（bs=2）：n_cases=2.0，rows=4（model+3 基线），keys 完整
  不限：n_cases=6.0
  ```
- **建议**: 无（负数 limit 会 yield 空、写出空 summary，属边缘，不单列）。

## 发现 R5
- **严重性**: 合理
- **位置**: `src/utils/ema.py:28-29`；`src/eval.py:48-56`；`src/train.py:296-298`
- **类别**: 合理
- **现象/结论**: `EMA.state_dict()` 返回的是 `self.shadow.state_dict()`（shadow 模型的 state_dict），所以：`ck['ema']` 可直接 `model.load_state_dict()`（eval.py）或 `ema.shadow.load_state_dict()`（train.py resume），两条路径都正确；`n_updates` 不在 state_dict 里，但 53dabca 起通过 `ema_n_updates` 单独存取，resume 实测恢复（4 + 4 = 8）。
- **验证**:
  ```
  --resume 后 last.pt: ema_n_updates=8（base=4）; eval.py --which ema 正常出表
  ```
- **建议**: 无。

## 发现 R6
- **严重性**: 合理
- **位置**: `src/utils/baselines.py:57-114`
- **类别**: 合理
- **现象/结论**: 三个基线的 lambda 签名 `(hist, times, mask)` 与 `build_baseline`/eval 调用一致；`lci` 与 `collate` 的 last-valid anchor 逐 bit 相等；`mean` 对混合长度历史用 mask 加权，形状/广播正确（`w.sum(1).clamp_min(1.0)` 正确广播到 (B,1,1,1,1)）；`linear` 正间隔时与手算公式完全一致、只有 1 次历史或 dt=0 时退化为 LCI、越界被 clamp；3ae653c 后负 dt 保留符号不再爆炸。
- **验证**:
  ```
  BASELINES[name](...) == build_baseline(...) 三个都 True
  mean: max|mean - manual| = 0.0 ; shape (2,1,2,2,2)
  linear 手算：coef=2.0, out == manual formula True
  单历史/左补齐/dt=0 -> linear == lci (True)
  负 dt 修复后：系数保留符号，输出有界（不再 4e7 饱和）
  ```
- **建议**: 无（全 padding 行见发现 20）。

## 发现 R7
- **严重性**: 合理
- **位置**: `src/methods/icc_flow.py:403-419`
- **类别**: 合理
- **现象/结论**: `predict_at` 改成 `target_week: float | None = None` 后：`predict_at(batch)`、`predict_at(batch, 50.0)`、`predict_at(batch, target_week=60, n_steps=4)`、`predict_at(batch, n_steps=4)` 全部工作且互相一致，不修改传入 `batch['times']`；旧的"必须传 target_week"调用方式仍然兼容；`metrics.delta_t_response(model.predict_at, batch)` 现在可以直接调用（修掉了 `docs/audit/data.md` F11 的 TypeError）。
- **验证**:
  ```
  predict_at(batch) == predict(batch)                 True
  predict_at(batch, 50.0) == predict(times rewritten) True
  keyword/positional target_week 一致                True
  predict_at(batch, n_steps=4) == predict(batch,4)    True
  batch['times'] 未被修改                             True
  M.delta_t_response(model.predict_at, batch) 工作    displacement=[3.4e-05, 4.1e-04]
  ```
- **建议**: 无（`metrics.delta_t_response` docstring 仍写 `predict_at(batch, week)`，但现在两种都支持，属文档小漂移）。

## 发现 R8
- **严重性**: 合理
- **位置**: `src/train.py:70-85,287,412-449`
- **类别**: 合理
- **现象/结论**: AMP 的基本接线正确：CPU/无 AMP 时 `amp_dtype=None`、`torch.autocast(device_type='cpu', dtype=None, enabled=False)` 不报错；bf16 不启用 GradScaler（`enabled=(amp_dtype is fp16)`）符合最佳实践；fp16 时 `scale(loss).backward()` → `unscale_(opt)` → `clip_grad_norm_` → `scaler.step` 的顺序正确；scaler disabled 时 `scale/unscale_/step/update` 都是纯 no-op（实测梯度不变）。bf16 autocast 下 `training_step` 产出的 loss/梯度有限（CPU bf16 代理：loss 0.162056、grad_norm 0.1990、无 NaN 梯度）。唯一问题是 fp16 的非有限梯度分支（发现 2）。
- **验证**:
  ```
  autocast(cpu, dtype=None, enabled=False) -> 不报错, dtype float32
  GradScaler(enabled=False): scale(loss) is loss True; unscale_ 不改梯度
  CPU bf16 autocast（conv3d/groupnorm/matmul 正常切 dtype）下 training_step finite
  ```
- **建议**: 无（除发现 2/18）。

## 发现 R9
- **严重性**: 合理
- **位置**: `src/train.py:461-498`
- **类别**: 合理
- **现象/结论**: 早停逻辑没有"多跑一个 epoch"：`stop` 在 eval 后设置，随即 `if stop: break`；`patience` 按验证次数计数（与 config 注释一致），`min_epochs` 按 epoch 门槛生效；`eval_every` 控制评估频率，最后一次 epoch 与 stop 时强制评估。实测 patience=1 时在 eval ep1 后停止，没有 ep2。
- **验证**:
  ```
  --override eval_every=1,patience=1,min_epochs=0,num_epochs=10
  [val ep 0] ... [val ep 1] ... [early stop] no val improvement for 1 epochs (best=0.0873)
  done in ...（没有 ep 2）
  ```
- **建议**: 无（`min_epochs` 用 epoch 数、`patience` 用 eval 次数，单位混用但 config 注释分别写明了）。

## 发现 R10
- **严重性**: 合理
- **位置**: `src/train.py:293-309,313-324,491-505`
- **类别**: 合理
- **现象/结论**: `--resume` 的正常路径（从周期性 last.pt 恢复）已可用且检查点状态齐全：周期性保存（`save_every`）会在 epoch 结束时写带 optimizer/scheduler/ema_n_updates/rng 的 last.pt（实测 kill 掉训练进程后 last.pt 为 epoch=1/step=10、含 optimizer）；resume 后打印正确 epoch/step/best，LR 从 scheduler 恢复后的位置继续（不是重新 warmup），ema_n_updates 累加正确。
- **验证**:
  ```
  kill 运行中的 run 后 last.pt: epoch=1 step=10 ema_n_updates=10 has_optimizer=True
  resume 后：resumed ... at epoch 2 step 10；第一行 ep 2 step 11 lr 1.00e-04
  （与未中断轨迹在 step 11 的 lr 相同；若 scheduler 未恢复会是 8.33e-06）
  last.pt: ema_n_updates=8（base 4 + resume 4）
  ```
- **建议**: 无（边界见发现 1、6）。

## 发现 R11
- **严重性**: 合理
- **位置**: `src/train.py:54-67,203-212`
- **类别**: 合理
- **现象/结论**: 当前 `configs/lumiere.yaml` 的所有键都在 known 集合里（`set(cfg) - known = []`），`in_shape/in_ch/amp/amp_dtype/grad_accum/patience/min_epochs/eval_every/dtime_every/save_every` 都已列入；未知键会打印 `[WARN]`（行为争议见发现 17）。
- **验证**:
  ```
  config keys NOT in known set = []
  known not in config = ['dataset_location', 'dtime_batch']
  unknown key -> [WARN] config keys not consumed by train.py: ['amp_typo']
  ```
- **建议**: 无（发现 17 的两点除外）。

## 发现 R12
- **严重性**: 合理
- **位置**: `src/train.py:213-216,256-257`；`src/data_loaders/lumiere_pairs.py:188-191`
- **类别**: 合理
- **现象/结论**: 没有 `worker_init_fn` 时，DataLoader 多 worker 的 `hflip` 仍然**可复现**：PyTorch 在 iterator 创建时从父进程 torch RNG 取 `base_seed`，每个 worker 用 `base_seed + worker_id` 给 torch RNG 播种；`hflip` 只用 `torch.rand`，因此同一 seed 的两个独立进程得到完全相同的翻转序列（实测 num_workers=2 两次运行指纹一致；nw=2 与 nw=0 自然不同，因为 RNG 流不同）。`persistent_workers=True` 跨 epoch 的 RNG 连续性也是确定的。
- **验证**:
  ```
  NW2_reproducible=True ; NW0_reproducible=True ; NW2_eq_NW0=False
  （fingerprint = 每 case target 翻转敏感的前/后元素）
  ```
- **建议**: 无；但若未来 dataset 用 `random`/`numpy` 随机数，需补 `worker_init_fn` 恢复这两个 RNG（目前不用）。

## 发现 R13
- **严重性**: 合理
- **位置**: `scripts/hpo_stage1.sh:12-94`
- **类别**: 合理
- **现象/结论**: HPO 脚本上一轮审计的 fail-fast 修复经实测有效：`set -euo pipefail` + `PIPESTATUS[0]` 能拿到 python 退出码（rc=3 中止、SIGKILL 137 中止）；`grep -q "done in"` 能拒绝"跑一半被杀"的 run（只写了 best 也中止）；缺 `DATASET_LOCATION`/目录不存在会先报错退出；`EPOCHS` 正确拼进 6 组 `--override num_epochs=5,...`；tag/日志路径正确；文件 LF 行尾、`bash -n` 通过；Git Bash 实跑成功路径 exit 0、汇总排序 6 行。
- **验证**（Git Bash 沙箱副本 + stub python，5 种场景）:
  ```
  ok         -> HPO_EXIT=0, stub_calls=6, 汇总 6 行
  fail(rc=3) -> HPO_EXIT=3, stub_calls=1, "ERROR: L4_d256 退出码 3，中止整个 HPO。"
  kill(137)  -> HPO_EXIT=137, stub_calls=1
  incomplete -> HPO_EXIT=1, "ERROR: L4_d256 没有正常结束（日志里没有 'done in'），中止。"
  no_data_env-> HPO_EXIT=1, "ERROR: DATASET_LOCATION 未设置。..."
  EPOCHS=5   -> 6 × num_epochs=5, 6 个 tag 正确
  git ls-files --eol scripts/hpo_stage1.sh -> i/lf w/lf attr/text eol=lf
  ```
- **建议**: 无（可选：`DATASET_LOCATION` 的相对路径检查发生在 `cd` 之前，若从仓库外以相对路径调用会先检验后换目录；文档已要求从仓库根运行）。

## 发现 R14
- **严重性**: 合理
- **位置**: `src/train.py:227-229,115-134`
- **类别**: 合理
- **现象/结论**: 文档推荐的默认 `--smoke`（96³）路径仍能跑通：14 train pairs / 6 val pairs、22,670,801 参数、1 step + val、exit 0；`in_shape` 未 override 时无回归。
- **验证**:
  ```
  python src/train.py --config configs/lumiere.yaml --smoke --max-steps 1 \
    --override 'num_workers=0,log_interval=1,val_batches=1,n_eval_steps=2,dtime_every=0'
  pairs: train=14  val=6 ; params = 22,670,801 ; done in 0.0 min ; SMOKE_EXIT=0
  ```
- **建议**: 无（`in_shape` override 场景见发现 7）。

---

P0=0 P1=3 P2=17 合理=14
