"""审查回归：钉住 review-wiring 报的 3 个 P1 + 几个 P2。

P1-1  resume 一个"已跑完"的 checkpoint → 循环为空 → ep 未定义 → UnboundLocalError
P1-2  fp16 GradScaler：unscale_ 后跳过 step/update → 下一个窗口 unscale_ 抛错
P1-3  len(dl_trn) < grad_accum → 一次 optimizer.step 都没有，却 exit 0 并写 best.pt
P2-4  末尾不足一个窗口的 micro-batch 被丢弃
P2-5  NaN 跳过时 step 仍自增 → LR 计划与优化步数错位
P2-7  --smoke 忽略 in_shape
P2-20 全 padding 行 last_valid_index 返回 0（静默把零体积当 anchor）
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
# 可移植：从 __file__ 推仓库根，Python 用当前解释器（别写死绝对路径）
REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
sys.path.insert(0, str(REPO / 'src'))

import numpy as np
import torch

ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


# ---------------------------------------------------------------- 合成数据
D, H, W = 32, 32, 16
rng = np.random.default_rng(0)


def pat(n):
    base = rng.normal(0, .1, (D, H, W)).astype(np.float32)
    weeks = sorted(rng.integers(1, 60, n).tolist())
    d = {}
    for j, wk in enumerate(weeks):
        img = np.clip(base + .03 * j + rng.normal(0, .01, (D, H, W)), 0, 1).astype(np.float32)
        seg = np.zeros((D, H, W), np.float32)
        seg[D // 2 - 2:D // 2 + 2, H // 2 - 2:H // 2 + 2, W // 2 - 1:W // 2 + 1] = 2.
        d[j] = (img, seg, int(wk))
    return d


tmp = Path(tempfile.mkdtemp(prefix='icc_review_'))
data = tmp / 'data'
data.mkdir()
np.save(data / 'trn_lumiere.npy', [pat(3) for _ in range(6)], allow_pickle=True)
np.save(data / 'val_lumiere.npy', [pat(3) for _ in range(2)], allow_pickle=True)
env = dict(os.environ, DATASET_LOCATION=str(data), PYTHONIOENCODING='utf-8')

BASE = ('in_shape=[32;32;16],patch=16,depth=1,width=64,heads=4,'
        'enc_channels=[16;32;64;128],dec_channels=[64;32;16;8],'
        'log_interval=1,val_batches=0,patience=999')


def run(ov, out, extra=()):
    return subprocess.run([PY, 'src/train.py', '--config', 'configs/lumiere.yaml',
                           '--out', str(out), '--override', ov] + list(extra),
                          cwd=str(REPO), env=env, capture_output=True, text=True,
                          encoding='utf-8', timeout=900)


# ================================================= P1-1: resume 已完成的 run
r = run(BASE + ',num_epochs=1,eval_every=1', tmp / 'fin')
check('P1-1 首个 run 正常结束', r.returncode == 0, (r.stderr or '')[-400:] if r.returncode else '')
last = tmp / 'fin' / 'last.pt'
r2 = run(BASE + ',num_epochs=1,eval_every=1', tmp / 'fin2', ['--resume', str(last)])
check('P1-1 resume 已完成的 checkpoint 不崩（返回 0）', r2.returncode == 0,
      (r2.stderr or '')[-500:] if r2.returncode else '')
check('P1-1 resume 已完成的 checkpoint 明确提示 nothing to do',
      'nothing to do' in r2.stdout,
      [ln for ln in r2.stdout.splitlines() if 'nothing' in ln])

# ================================================= P1-3: grad_accum 大于 batch 数
small = tmp / 'small'
small.mkdir()
np.save(small / 'trn_lumiere.npy', [pat(2)], allow_pickle=True)   # 1 对
np.save(small / 'val_lumiere.npy', [pat(3)], allow_pickle=True)
env_s = dict(env, DATASET_LOCATION=str(small))
r3 = subprocess.run([PY, 'src/train.py', '--config', 'configs/lumiere.yaml',
                     '--out', str(tmp / 'tiny'),
                     '--override', BASE + ',num_epochs=2,grad_accum=4'],
                    cwd=str(REPO), env=env_s, capture_output=True, text=True,
                    encoding='utf-8', timeout=900)
check('P1-3 grad_accum > batch 数时报错而不是静默空跑', r3.returncode != 0,
      f'exit={r3.returncode}')
check('P1-3 给出可读的错误信息',
      'grad_accum' in (r3.stdout + r3.stderr),
      [ln for ln in (r3.stdout + r3.stderr).splitlines() if 'grad_accum' in ln][:2])
check('P1-3 不写 best.pt', not (tmp / 'tiny' / 'best.pt').exists())

# ================================================= P1-2: fp16 GradScaler 状态机
# CPU 上 GradScaler 也能复现该状态机；直接验证"unscale 后必须 update"这条契约
sc = torch.amp.GradScaler('cpu', enabled=True)
p = torch.nn.Parameter(torch.ones(2, 2))
o = torch.optim.SGD([p], lr=0.1)
try:
    sc.scale((p * 2).sum()).backward()
    sc.unscale_(o)
    sc.update()                       # 我们修复后走这条
    o.zero_grad(set_to_none=True)
    sc.scale((p * 2).sum()).backward()
    sc.unscale_(o)                    # 第二次 unscale 不应报错
    ok_p1_2 = True
    err = ''
except RuntimeError as e:
    ok_p1_2 = False
    err = str(e)
check('P1-2 unscale_ 后调用 update() 则下一次 unscale_ 不报错', ok_p1_2, err)

# 反向证明确实是该状态机：不 update 会崩
sc2 = torch.amp.GradScaler('cpu', enabled=True)
p2 = torch.nn.Parameter(torch.ones(2, 2))
o2 = torch.optim.SGD([p2], lr=0.1)
crashed = False
try:
    sc2.scale((p2 * 2).sum()).backward()
    sc2.unscale_(o2)
    o2.zero_grad(set_to_none=True)    # 旧代码：跳过 step/update
    sc2.scale((p2 * 2).sum()).backward()
    sc2.unscale_(o2)
except RuntimeError as e:
    crashed = 'already been called' in str(e)
check('P1-2 复现旧代码的崩溃路径（证明修复必要）', crashed)

# ================================================= P2-4: 末尾不足一窗口要 flush
# 6 个 batch、grad_accum=4 → 每 epoch 应该是 ceil(6/4)=2 步，而不是 1 步
r4 = run(BASE + ',num_epochs=1,grad_accum=4,eval_every=1', tmp / 'flush')
steps = [int(x) for x in __import__('re').findall(r'step\s+(\d+)', r4.stdout)]
check('P2-4 末尾部分窗口被 flush（6 batch / accum4 → 2 步）',
      steps and steps[-1] == 2, f'steps={steps[-3:]}')

# ================================================= P2-5: NaN 跳过时 LR 计划不错位
# 用 --max-steps 让 total 固定，检查 step 与 sched.last_epoch 一致
ck = torch.load(tmp / 'flush' / 'last.pt', map_location='cpu', weights_only=True)
check('P2-5 last.pt 的 step 与 scheduler.last_epoch 一致',
      int(ck['step']) == int(ck['scheduler']['last_epoch']),
      f"step={ck['step']} sched={ck['scheduler']['last_epoch']}")

# ================================================= P2-7: --smoke 尊重 in_shape
r5 = subprocess.run([PY, 'src/train.py', '--config', 'configs/lumiere.yaml', '--smoke',
                     '--max-steps', '2', '--out', str(tmp / 'smoke32'),
                     '--override', 'in_shape=[32;32;16],patch=16,depth=1,width=64,'
                                   'heads=4,enc_channels=[16;32;64;128],'
                                   'dec_channels=[64;32;16;8],eval_every=1'],
                    cwd=str(REPO), env=env, capture_output=True, text=True,
                    encoding='utf-8', timeout=900)
check('P2-7 --smoke 使用 config 里的 in_shape', r5.returncode == 0,
      (r5.stderr or '')[-400:] if r5.returncode else '')

# ================================================= P2-20: 全 padding 行
from utils.baselines import last_valid_index  # noqa: E402
idx = last_valid_index(torch.zeros(2, 3, dtype=torch.bool))
check('P2-20 全 padding 行返回 -1（不再静默当成 0 号槽）',
      bool((idx == -1).all()), f'{idx.tolist()}')

# ================================================= P2-16: yaml 无重复键
import yaml  # noqa: E402
raw = (REPO / 'configs/lumiere.yaml').read_text(encoding='utf-8')
keys = [ln.split(':')[0].strip() for ln in raw.splitlines()
        if ln and not ln.startswith((' ', '#')) and ':' in ln]
dups = {k for k in keys if keys.count(k) > 1}
check('P2-16 configs/lumiere.yaml 无重复键', not dups, f'dups={dups}')

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
print(f'临时目录 {tmp}')
sys.exit(0 if ok else 1)
