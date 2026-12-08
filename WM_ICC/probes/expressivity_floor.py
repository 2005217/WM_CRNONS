# -*- coding: utf-8 -*-
"""change_expressivity 的加强版：补上「绝对能量」和「LCI 残差」两个关键量。

为什么必须补
------------
原 probe 只报「保留比例」。但决定要不要上 patch=8 的不是比例，而是
**绝对的可达误差下限**：

    floor(patch) = (1 − 保留比例) × E[(target − source)^2]

然后和 LCI 自己的 MSE 比：

    floor(16) < mse_anchor  ?  =>  patch=16 还有空间打赢 LCI
    floor(16) ≈ mse_anchor     =>  patch=16 在信息上就已经和 LCI 打平
    floor(16) > mse_anchor     =>  patch=16 永远赢不了 LCI（数字上）

同时报两套残差：
  cfm = target − source          （模型实际要预测的位移）
  lci = target − last_observed   （在 LCI 之上需要补的修正）
"""
import os
import sys

sys.path.insert(0, 'src')

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from data_loaders.lumiere_pairs import (LongitudinalPairs, build_e_table,
                                        collate, load_split)
from methods.icc_flow import last_observed
from train import build_model

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'val'
PATCHES = (16, 8, 4)

cfg = yaml.safe_load(open('configs/lumiere.yaml', encoding='utf-8'))
root = os.environ['DATASET_LOCATION']
pats = load_split(os.path.join(root, f'{SPLIT}_lumiere.npy'))
e_tab = build_e_table(pats, bucket_weeks=float(cfg.get('bucket_weeks', 8)),
                      max_k=int(cfg.get('max_k', 6)))
ds = LongitudinalPairs(pats, protocol=str(cfg.get('protocol', 'all')),
                       max_k=int(cfg.get('max_k', 6)), e_table=e_tab)
dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate)
model = build_model(cfg)
in_shape = tuple(int(s) for s in cfg.get('in_shape', (96, 96, 64)))

acc = {}
n_cases = 0
n_vox = 0
with torch.no_grad():
    for batch in dl:
        src = model._source(batch['history'], batch['times'], batch['vol_mask'])
        anchor = last_observed(batch['history'], batch['vol_mask'])
        res = {'cfm': batch['target'] - src, 'lci': batch['target'] - anchor}
        b = batch['target'].shape[0]
        n_cases += b
        n_vox += batch['target'].numel()
        for tag, r in res.items():
            den = (r ** 2).sum().item()
            for p in PATCHES:
                g = tuple(s // p for s in in_shape)
                low = F.adaptive_avg_pool3d(r, g)
                up = F.interpolate(low, size=in_shape, mode='trilinear',
                                   align_corners=False)
                num = ((r - up) ** 2).sum().item()
                k = (tag, p)
                acc.setdefault(k, [0.0, 0.0])   # [kept, den]
                acc[k][0] += den - num
                acc[k][1] += den

print(f'split={SPLIT}  cases={n_cases}  voxels={n_vox:,}')
print()
print('E[r^2] = 残差均方（归一化强度单位）;  保留 = 在 grid 上能表达的份额')
print('floor  = 该 patch 下**理论上可达的最小 MSE**（只考虑表达力上限）')
print()
hdr = (f'{"残差":<6}{"patch":>6}{"每 token 覆盖":>15}{"E[r^2]":>10}'
       f'{"保留":>8}{"floor":>10}')
print(hdr)
print('-' * len(hdr))
for tag in ('cfm', 'lci'):
    for p in PATCHES:
        kept, den = acc[(tag, p)]
        e = den / n_vox
        floor = (den - kept) / n_vox
        vox = [182.0 / in_shape[0], 218.0 / in_shape[1], 182.0 / in_shape[2]]
        mm = ' x '.join(f'{v * p:.0f}' for v in vox) + ' mm'
        print(f'{tag:<6}{p:>6}{mm:>15}{e:>10.5f}{kept / den:>7.1%}{floor:>10.5f}')
    print()

mse_anchor = acc[('lci', PATCHES[0])][1] / n_vox
print(f'LCI 自己的 MSE（= lci 残差的 E[r^2]）= {mse_anchor:.5f}')
print()
print('判读（拿 cfm 的 floor 和 LCI 的 MSE 比）：')
for p in PATCHES:
    kept, den = acc[('cfm', p)]
    floor = (den - kept) / n_vox
    ratio = floor / mse_anchor
    verdict = ('还有空间赢 LCI' if ratio < 0.95
               else ('和 LCI 基本打平' if ratio < 1.05 else '在信息上赢不了 LCI'))
    print(f'  patch={p:<3} floor={floor:.5f}  = {ratio:.2f} x LCI的MSE  -> {verdict}')
