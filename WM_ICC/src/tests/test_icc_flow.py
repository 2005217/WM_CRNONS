# -*- coding: utf-8 -*-
"""CPU 自测：ICC-Flow 的前向/损失/采样/源构造全部跑通（随机张量，不用真实数据）。"""
import sys

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'src')

import torch

from methods.icc_flow import ICCFlow, build_source

torch.manual_seed(0)
ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


D, H, W = 96, 96, 64
B, V = 2, 3

model = ICCFlow(depth=2, width=128, heads=2,
                enc_channels=(16, 32, 64, 128), dec_channels=(64, 32, 16, 8))
print(f'params = {model.num_parameters():,}')

hist = torch.rand(B, V, 1, D, H, W)
times = torch.tensor([[1.0, 8.0, 20.0, 32.0], [2.0, 10.0, 30.0, 40.0]])
mask = torch.ones(B, V + 1, dtype=torch.bool)
mask[1, 0] = False  # 第二条样本第一个历史槽是 padding
tgt = torch.rand(B, 1, D, H, W)
seg = torch.zeros(B, 1, D, H, W)

batch = dict(history=hist, times=times, vol_mask=mask, target=tgt, seg=seg,
             e_dt=torch.tensor([0.2, 0.2]))

# ---------------------------------------------------------------- source modes
for mode in ('weighted', 'last', 'mean', 'noise'):
    s = build_source(hist, times, mask, mode=mode)
    check(f'source[{mode}] shape', tuple(s.shape) == (B, 1, D, H, W), tuple(s.shape))

# weighted: 越靠近 query 的 visit 权重越大
s_w = build_source(hist, times, mask, mode='weighted', sigma_b=0.5)
dt = (times[:, :V] - times[:, V:V + 1]).abs()
near = dt.argmin(dim=1)
for i in range(B):
    d = (s_w[i] - hist[i, near[i]]).abs().mean()
    d_other = min((s_w[i] - hist[i, j]).abs().mean() for j in range(V) if j != near[i])
    check(f'weighted 更接近最近 visit (样本{i})', d < d_other, f'{d:.4f} < {d_other:.4f}')

# -------------------------------------------------------------------- forward
resp = model.training_step(batch)
check('training_step 返回 loss', torch.isfinite(resp['loss']), f"{resp['loss'].item():.6f}")
check('x0/x1_hat 形状', resp['x0'].shape == tgt.shape and resp['x1_hat'].shape == tgt.shape)

# 零初始化 => 初始输出速度恰为 0
check('初始速度为零（零初始化）', resp['x1_hat'].sub(resp['x0']).abs().max().item() < 1e-6)

# ------------------------------------------------------------------ gradients
resp['loss'].backward()
grad_ok = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
check('有非零梯度', grad_ok)

# ------------------------------------------------------------------- sampling
pred = model.predict(batch, n_steps=4)
check('predict 形状', tuple(pred.shape) == (B, 1, D, H, W), tuple(pred.shape))
pred2 = model.predict_at(batch, target_week=60.0, n_steps=4)
check('predict_at 形状', tuple(pred2.shape) == (B, 1, D, H, W))

# -------------------------------------------------------- sigma schedule 性质
tau = torch.linspace(0, 1, 5)
for smax in (0.0, 0.3):
    m = ICCFlow(depth=1, width=64, heads=1, enc_channels=(8, 16, 32, 64),
                dec_channels=(32, 16, 8, 4), sigma_max=smax)
    sg = m.sigma(tau)
    if smax == 0:
        check('sigma_max=0 时 sigma 恒 0', sg.abs().max().item() == 0)
    else:
        check('i2sb sigma 两端为 0', sg[0].item() == 0 and sg[-1].item() == 0,
              f'{sg.tolist()}')
        check('i2sb sigma 中点为最大', sg[2].item() > sg[1].item())

# ------------------------------------------------------------- hinge / seg aux
m2 = ICCFlow(depth=2, width=128, heads=2, enc_channels=(16, 32, 64, 128),
             dec_channels=(64, 32, 16, 8), hinge_w=0.1, seg_w=0.1)
r2 = m2.training_step(batch)
check('hinge+seg 损失有限', torch.isfinite(r2['loss']),
      {k: round(float(v), 5) for k, v in r2['logs'].items()})

# --------------------------------------------------- hinge 口径（关键回归测试）
# Identity hinge 的位移必须相对「最后一次观测」算，不能相对加权平均源：
# 零初始化下 x1_hat == 源，若相对源算 disp 会恒为 0，约束永远不激活。
from methods.icc_flow import last_observed  # noqa: E402

anchor = last_observed(hist, mask)
m3 = ICCFlow(depth=2, width=128, heads=2, enc_channels=(16, 32, 64, 128),
             dec_channels=(64, 32, 16, 8), hinge_w=0.1, source_mode='weighted')
r3 = m3.training_step(batch)
disp_logged = float(r3['logs']['disp'])
disp_source = float((r3['x1_hat'] - r3['x0']).abs().mean())          # 相对源
disp_anchor = float((r3['x1_hat'] - anchor).abs().mean())            # 相对最后观测
check('hinge disp 相对最后一次观测（非源）',
      abs(disp_logged - disp_anchor) < 1e-6 and disp_source < disp_anchor,
      f'logged={disp_logged:.5f} anchor={disp_anchor:.5f} source={disp_source:.5f}')

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
