# -*- coding: utf-8 -*-
"""数据契约回归测试 —— 每个断言都钉住一个**真实发生过**的 bug。

  F1  collate 把 pad 槽标成真实、把状态槽标成无效
      → 加权源塌缩到全零体积，任务变成"从零生成图像"
  F2  （F1 下游）anchor 取到零体积 → change_corr 退化成 corr(pred,gt)
  F4  build_source(mode='last') 返回最老扫描而不是最新
  F5  load_split 用 pickle.load 读 np.save 写的文件 → 真实数据一读就崩
  F6  e(dt) 用 ROI 平均而 hinge 用全卷平均 → 量纲差 1/f_roi 倍
  F8  ROI mask 为空时 mse 返回 0（满分）而不是 nan
"""
import pickle
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'src')

import numpy as np
import torch

from data_loaders.lumiere_pairs import (LongitudinalPairs, build_e_table, collate,
                                        load_split, lookup_e)
from methods.icc_flow import build_source, last_observed
from utils import metrics as M

ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


D, H, W = 8, 8, 4          # 小体积，只为验证契约，不追求真实分辨率


def vol(v):
    return torch.full((1, D, H, W), float(v))


def make_sample(n_hist, tag=0.0):
    """历史值 1..n_hist，目标值 99。"""
    hist = torch.stack([vol(i + 1 + tag) for i in range(n_hist)], 0)      # (n,1,D,H,W)
    times = torch.tensor([float(i + 1) for i in range(n_hist)] + [float(n_hist + 10)])
    return {'history': hist, 'times': times, 'target': vol(99.0),
            'seg': torch.ones(1, D, H, W), 'e_dt': 0.1,
            'patient': 0, 'target_week': n_hist + 10, 'last_week': n_hist}


# ============================================================ F1: collate 契约
batch = [make_sample(1), make_sample(3)]        # 长度不等 → 触发 pad
out = collate(batch)
v = 3
vm = out['vol_mask']
print(f'vol_mask =\n{vm.int()}')
check('F1 历史槽标记正确（第 0 行只 1 个历史）', int(vm[0, :v].sum()) == 1, f'sum={int(vm[0, :v].sum())}')
check('F1 历史槽标记正确（第 1 行 3 个历史）', int(vm[1, :v].sum()) == 3)
check('F1 状态槽在索引 v 且为 True', bool(vm[:, v].all()), f'{vm[:, v].tolist()}')
check('F1 pad 槽为 False', not bool(vm[0, 1:3].any()), f'{vm[0, 1:3].tolist()}')
check('F1 pad 体积确实是全零', float(out['history'][0, 1:3].abs().max()) == 0.0)

# --------------------------------------------- F1 下游：源不能塌缩成零体积
src = build_source(out['history'], out['times'], out['vol_mask'], mode='weighted')
check('F1 源非零（不再塌缩到 pad 零体积）', float(src[0].abs().max()) > 0.5,
      f'|src|max={float(src[0].abs().max()):.3f}')
nz = (src[0].abs() > 0).float().mean()
check('F1 源没有被 pad 拉成稀疏', nz > 0.99, f'非零占比={float(nz):.3f}')

# --------------------------------------------- F1 下游：anchor 必须是真实扫描
anchor = last_observed(out['history'], out['vol_mask'])
check('F2 anchor[0] 是第 1 次随访（值 1）', float(anchor[0].mean()) == 1.0,
      f'{float(anchor[0].mean()):.2f}')
check('F2 anchor[1] 是第 3 次随访（值 3）', float(anchor[1].mean()) == 3.0,
      f'{float(anchor[1].mean()):.2f}')

# ================================================ F4: source 'last' 取最后一帧
def hist_batch(values):
    """(1, V, 1, D, H, W) —— build_source 要的是 (B, V, C, D, H, W)。

    注意 shape 不能写成 (1, V, D, H, W)：`vol()` 已经是 (C, D, H, W)，
    stack 到 dim=1 会把 C 当成 batch 消耗掉，后面 weighted 的 6 维广播就错了。
    """
    return torch.stack([vol(x) for x in values], 0).unsqueeze(0)


times5 = torch.tensor([[1., 2., 3., 4., 5., 9.]])
hist5 = hist_batch([1.0, 2.0, 3.0, 4.0, 5.0])

mask5 = torch.ones(1, 6, dtype=torch.bool)
s_last = build_source(hist5, times5, mask5, mode='last')
check('F4 last = 最新扫描（值 5）', float(s_last.mean()) == 5.0, f'{float(s_last.mean()):.1f}')

# 右补齐：[1,1,1,0,0] -> 最后真实是索引 2（值 3）
mask_rp = torch.tensor([[True, True, True, False, False, True]])
s_rp = build_source(hist5, times5, mask_rp, mode='last')
check('F4 右补齐 last = 最后一个真实槽（值 3）', float(s_rp.mean()) == 3.0,
      f'{float(s_rp.mean()):.1f}')

# 左补齐：[0,0,1,1,1] -> 最后真实是索引 4（值 5）
mask_lp = torch.tensor([[False, False, True, True, True, True]])
s_lp = build_source(hist5, times5, mask_lp, mode='last')
check('F4 左补齐 last = 最后一个真实槽（值 5）', float(s_lp.mean()) == 5.0,
      f'{float(s_lp.mean()):.1f}')

# ------------------------------------------- weighted 对"等距"历史应接近最新
# V=3 个历史 + 1 个查询时间，所以 times 是 4 列
times3 = torch.tensor([[1., 3., 5., 7.]])
hist3 = hist_batch([1.0, 2.0, 3.0])
mask3 = torch.ones(1, 4, dtype=torch.bool)
s_w = build_source(hist3, times3, mask3, mode='weighted', sigma_b=0.5)
check('weighted 更靠近最近一次（值 3）',
      abs(float(s_w.mean()) - 3.0) < abs(float(s_w.mean()) - 1.0),
      f'均值={float(s_w.mean()):.3f}')

# =========================================== F5: load_split 能读 np.save 格式
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    patients = [{'a': 1}, {'b': 2}]
    # 上游格式：np.save(..., allow_pickle=True)
    np.save(td / 'np.npy', patients, allow_pickle=True)
    got = load_split(td / 'np.npy')
    check('F5 能读 np.save 写的 split', got == patients, f'{got}')

    # 裸 pickle 也要能读（手工夹具）
    with open(td / 'pk.npy', 'wb') as f:
        pickle.dump(patients, f)
    got2 = load_split(td / 'pk.npy')
    check('F5 裸 pickle 也能读（兼容夹具）', got2 == patients)

# ================================================== F6: e(dt) 口径一致性
# 构造：两张图只有 1/4 的体素不同，且 ROI 正好覆盖这 1/4
img0 = np.zeros((D, H, W), np.float32)
img1 = np.zeros((D, H, W), np.float32)
n_changed = D * H * W // 4
img1.reshape(-1)[:n_changed] = 1.0
seg_roi = np.zeros((D, H, W), np.float32)
seg_roi.reshape(-1)[:n_changed] = 1.0
seg_full = np.ones((D, H, W), np.float32)

pat_roi = {0: (img0, seg_roi, 0), 1: (img1, seg_roi, 8)}
e_full = build_e_table([pat_roi], bucket_weeks=8, roi_only=False)
e_roi = build_e_table([pat_roi], bucket_weeks=8, roi_only=True)
check('F6 默认 roi_only=False（与 hinge 的全卷口径一致）', abs(e_full[1] - 0.25) < 1e-6,
      f'e_full={e_full[1]:.4f}')
check('F6 ROI 口径在此构造下给出 1.0（全卷 0.25），差 4 倍 → 必须二选一',
      abs(e_roi[1] - 1.0) < 1e-6, f'e_roi={e_roi[1]:.4f}')

# ---------------------------------------------------------- lookup_e 边界
check('F6 lookup_e 空表 → 0.0', lookup_e({}, 10.0) == 0.0)
# bucket = int(9 // 8) = 1，最近键是 1 → 0.3
check('F6 lookup_e 正常查表', lookup_e({0: 0.1, 1: 0.3}, 9.0) == 0.3,
      f'{lookup_e({0: 0.1, 1: 0.3}, 9.0)}')

# =================================================== F8: 空 mask 返回 nan
pred = torch.zeros(2, 1, D, H, W)
gt = torch.ones(2, 1, D, H, W)
mask_empty = torch.zeros(2, 1, D, H, W)
mask_empty[0] = 1.0                                   # 第 1 个样本有 ROI，第 2 个没有
m = M.mse(pred, gt, mask_empty)
check('F8 空 mask 的 mse 是 nan', bool(torch.isnan(m[1])), f'{m.tolist()}')
check('F8 非空样本的 mse 正常', abs(float(m[0]) - 1.0) < 1e-6, f'{float(m[0]):.3f}')
cc = M.change_correlation(pred, gt, gt.clone(), mask_empty)
check('F8 空 mask 的 change_corr 是 nan', bool(torch.isnan(cc[1])), f'{cc.tolist()}')

# ------------------------------------ I6-a: 恒等预测器 change_corr 必须恰好 0
gt2 = torch.rand(2, 1, D, H, W)
anchor2 = torch.rand(2, 1, D, H, W)
cc_id = M.change_correlation(anchor2, gt2, anchor2)
check('I6-a 恒等预测器 change_corr = 0', float(cc_id.abs().max()) == 0.0,
      f'{cc_id.tolist()}')

# ------------------------------------ win_rate 严格 < ⇒ 恒等预测器 = 0
wr = M.win_rate(anchor2, gt2, anchor2)
check('恒等预测器 win_rate = 0（严格 beats-floor 口径）', float(wr) == 0.0, f'{float(wr):.3f}')

# ------------------------------------ F9: 平坦曲线不能被判成单调
class FlatPredict:
    """恒等预测器：无论查询时间怎么变，都输出最后一次观测。"""

    def __call__(self, batch):
        return batch['history'][:, -1]

    def source(self, batch):
        return batch['history'][:, -1]


hist_flat = torch.zeros(1, 2, 1, D, H, W)
hist_flat[0, 1] = 1.0
b_flat = dict(history=hist_flat, times=torch.tensor([[1.0, 2.0, 9.0]]),
              vol_mask=torch.ones(1, 3, dtype=torch.bool))
fp = FlatPredict()
r = M.delta_t_response(fp, b_flat, horizons=(1.0, 2.0, 4.0, 8.0),
                       source_fn=fp.source)
check('F9 恒等预测器的 Δt 响应单调性 = 0（不是 1）', r['monotone'] == 0.0,
      f"monotone={r['monotone']}")
check('F9 恒等预测器相对源的位移恒为 0',
      max(r['displacement_from_source']) == 0.0,
      f"{[round(d, 8) for d in r['displacement_from_source']]}")
check('F9 同时给出相对 anchor 的曲线', 'displacement_from_anchor' in r)

# 一个"真的随时间外推"的假模型：位移必须严格增、单调性 = 1
class LinearExtrap:
    """假模型：输出 = 最后一次观测 + rate * 查询时间（随 h 线性增长）。"""

    def __init__(self, rate=0.01):
        self.rate = rate

    def __call__(self, batch):
        base = batch['history'][:, -1]
        t = batch['times'][:, -1]
        return base + self.rate * t.view(-1, 1, 1, 1, 1)

    def source(self, batch):
        return batch['history'][:, -1]


le = LinearExtrap()
r2 = M.delta_t_response(le, b_flat, horizons=(1.0, 2.0, 4.0, 8.0),
                        source_fn=le.source)
check('F9 真外推模型的单调性 = 1', r2['monotone'] == 1.0, f"{r2['monotone']}")
check('F9 真外推模型的位移严格递增',
      all(b > a for a, b in zip(r2['displacement_from_source'],
                                r2['displacement_from_source'][1:])),
      f"{[round(d, 5) for d in r2['displacement_from_source']]}")

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
