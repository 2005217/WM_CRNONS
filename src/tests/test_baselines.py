# -*- coding: utf-8 -*-
"""自审：基线边界 + win_rate 的 NaN 语义。"""
import sys

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'src')

import torch

from utils import metrics as M
from utils.baselines import (baseline_lci, baseline_linear, baseline_mean,
                             last_valid_index)

torch.manual_seed(0)
ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


D, H, W = 4, 4, 2


def vol(v):
    return torch.full((1, D, H, W), float(v))


# ============================================== linear: 负的 dt 不能爆炸
# 构造一个"时间倒序"的行：t_last - t_prev < 0（理论上不该出现，但代码要稳）
hist = torch.stack([vol(1.0), vol(2.0)], 0)          # (V,C,D,H,W)
hist = hist.unsqueeze(0)                              # (1,V,C,D,H,W)
times = torch.tensor([[10.0, 5.0, 20.0]])             # t_prev=10 > t_last=5
mask = torch.ones(1, 3, dtype=torch.bool)
out = baseline_linear(hist, times, mask)
check('linear 在 t_last<t_prev 时不爆炸（有限且量级可控）',
      torch.isfinite(out).all() and float(out.abs().max()) <= 10.0,
      f'max|out|={float(out.abs().max()):.3f}')

# 正常情况：等距外推 1 步 => 值应该 = last + (last-prev)
# 默认**不裁剪**（LUMIERE 的强度范围不是 [0,1]，见 baseline_linear 的 docstring）
hist2 = torch.stack([vol(0.2), vol(0.4)], 0).unsqueeze(0)
times2 = torch.tensor([[1.0, 3.0, 5.0]])              # dt=2, 查询再 +2
out2 = baseline_linear(hist2, times2, torch.ones(1, 3, dtype=torch.bool))
check('linear 等距外推正确（0.4 + 0.2*1 = 0.6）', abs(float(out2.mean()) - 0.6) < 1e-5,
      f'{float(out2.mean()):.3f}')

# 查询时间等于上次访视 => 退化为 LCI
times3 = torch.tensor([[1.0, 3.0, 3.0]])
out3 = baseline_linear(hist2, times3, torch.ones(1, 3, dtype=torch.bool))
check('linear 在 dt=0 时退化为 LCI', abs(float(out3.mean()) - 0.4) < 1e-5,
      f'{float(out3.mean()):.3f}')

# 默认不裁剪：默认值必须能超出 [0,1]（否则说明还有硬编码 clamp）
times4 = torch.tensor([[1.0, 3.0, 100.0]])
out4 = baseline_linear(hist2, times4, torch.ones(1, 3, dtype=torch.bool))
check('linear 默认不裁剪（可超出 [0,1]，因为 LUMIERE 强度不在 [0,1]）',
      float(out4.max()) > 1.0 and torch.isfinite(out4).all(),
      f'[{float(out4.min()):.3f},{float(out4.max()):.3f}]')

# 显式给 value_range 时才裁剪
out5 = baseline_linear(hist2, times4, torch.ones(1, 3, dtype=torch.bool),
                       value_range=(0.0, 1.0))
check('linear 显式 value_range 时被裁剪到 [0,1]',
      float(out5.min()) >= 0.0 and float(out5.max()) <= 1.0,
      f'[{float(out5.min()):.3f},{float(out5.max()):.3f}]')

out6 = baseline_linear(hist2, times4, torch.ones(1, 3, dtype=torch.bool),
                       value_range=(-0.4, 0.5))
check('linear 显式 value_range 生效（上界 0.5）',
      abs(float(out6.max()) - 0.5) < 1e-6, f'{float(out6.max()):.3f}')

try:
    baseline_linear(hist2, times4, torch.ones(1, 3, dtype=torch.bool),
                    value_range=(1.0, 0.0))
    check('非法 value_range 报错', False)
except ValueError:
    check('非法 value_range 报错', True)

# build_baseline 也要能透传
from utils.baselines import build_baseline  # noqa: E402
check('build_baseline 透传 value_range',
      abs(float(build_baseline('linear', hist2, times4,
                               torch.ones(1, 3, dtype=torch.bool),
                               value_range=(0.0, 0.5)).max()) - 0.5) < 1e-6)

# ============================================== win_rate 的 NaN 语义
pred = torch.zeros(3, 1, D, H, W)
gt = torch.ones(3, 1, D, H, W) * 2.0
anchor = torch.ones(3, 1, D, H, W) * 1.5               # LCI 比 pred 好
roi = torch.zeros(3, 1, D, H, W)
roi[0] = 1.0                                            # 只有第 0 个 case 有 ROI
wr_roi = M.win_rate(pred, gt, anchor, mask=roi)
check('win_rate 在只有一个有效 ROI 时不把空 ROI 算成失败',
      float(wr_roi) == 0.0, f'{float(wr_roi):.3f}')
# 构造一个"只有一个 case 有 ROI 且它赢了"的情形
pred2 = gt.clone()
wr2 = M.win_rate(pred2, gt, anchor, mask=roi)
check('win_rate 在赢的那个 case 上 = 1', float(wr2) == 1.0, f'{float(wr2):.3f}')
# 全空 mask 应该返回 NaN 而不是 0
wr3 = M.win_rate(pred, gt, anchor, mask=torch.zeros(3, 1, D, H, W))
check('全空 mask 的 win_rate 是 NaN', bool(torch.isnan(wr3)), f'{float(wr3)}')

# ============================================== lci / mean 定义
hist3 = torch.stack([vol(1.0), vol(2.0), vol(9.0)], 0).unsqueeze(0)
mask_rp = torch.tensor([[True, True, True, True]])     # V=3, 全有效
check('lci 取最后一帧', abs(float(baseline_lci(hist3, mask_rp).mean()) - 9.0) < 1e-6)
check('mean 取三帧平均', abs(float(baseline_mean(hist3, mask_rp).mean()) - 4.0) < 1e-6)
mask_pad = torch.tensor([[True, False, False, True]])   # 只有 1 次历史
check('lci 在有 pad 时仍取最后真实帧',
      abs(float(baseline_lci(hist3, mask_pad).mean()) - 1.0) < 1e-6)
check('mean 忽略 pad 槽', abs(float(baseline_mean(hist3, mask_pad).mean()) - 1.0) < 1e-6)

# ============================================== last_valid_index 边界
check('全 False 行返回 -1（不再静默当成 0 号槽）',
      int(last_valid_index(torch.zeros(1, 3, dtype=torch.bool))) == -1)
# 全 padding 行在基线里必须报错，而不是拿零体积当真值
try:
    baseline_lci(torch.stack([vol(0.5)], 0).unsqueeze(0),
                 torch.zeros(1, 2, dtype=torch.bool))
    check('全 padding 行在 lci 里报错', False)
except ValueError:
    check('全 padding 行在 lci 里报错', True)
check('左补齐取最后真实位', int(last_valid_index(
    torch.tensor([[False, True, True]]))) == 2)
check('右补齐取最后真实位', int(last_valid_index(
    torch.tensor([[True, True, False]]))) == 1)

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
