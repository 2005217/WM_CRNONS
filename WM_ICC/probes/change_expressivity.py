# -*- coding: utf-8 -*-
"""诊断：patch=16 的 144 token 够不够表达"真实的访视间变化"？

疑问
----
144 个 token 覆盖 6x6x4 的网格，每个约 30x36x45 mm。输出虽然被解码回
96x96x64，但**速度场 v** 是从这 144 个 token 生成的。如果真实的
(target - source) 残差里有很多小于 30 mm 的结构，那 v 表达不了它。

输出仍然是高分辨率的（因为 pred = source + v，而 source 是**全分辨率**
体素加权平均，细结构从 source 来），但**修正量的空间粒度**受 144 token 限制。

方法
----
对每个验证 pair：
    r = target - source                      # 全分辨率残差，模型要预测的就是它
    对 patch in {16, 8, 4}：
        r_low  = adaptive_avg_pool3d(r, (96/patch, 96/patch, 64/patch))
        r_up   = interpolate(r_low, 96x96x64, trilinear)
        未表达能量 = ||r - r_up||^2 / ||r||^2

判读
----
  patch=16 的未表达能量 < 10%   -> 144 token 够用，瓶颈不在这
  10% ~ 30%                     -> 有损失但可接受
  > 30%                         -> 144 token 是真实瓶颈，应该上 patch=8

用法
----
  export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
  python probes/change_expressivity.py --split val
  python probes/change_expressivity.py --split val --patch 16 8 4 --limit 40
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import torch
import torch.nn.functional as F


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(Path(__file__).resolve().parents[1]
                                            / 'configs' / 'lumiere.yaml'))
    ap.add_argument('--split', default='val', choices=['trn', 'val', 'tst'])
    ap.add_argument('--patch', type=int, nargs='+', default=[16, 8, 4])
    ap.add_argument('--limit', type=int, default=0, help='0 = all batches')
    ap.add_argument('--batch-size', type=int, default=2)
    args = ap.parse_args(argv)

    import yaml
    from torch.utils.data import DataLoader

    from data_loaders.lumiere_pairs import (LongitudinalPairs, build_e_table,
                                            collate, load_split)
    from train import build_model

    cfg = yaml.safe_load(open(args.config, encoding='utf-8'))
    root = Path(__import__('os').environ['DATASET_LOCATION'])
    pats = load_split(root / f'{args.split}_lumiere.npy')
    e_table = build_e_table(pats, bucket_weeks=float(cfg.get('bucket_weeks', 8)),
                            max_k=int(cfg.get('max_k', 6)))
    ds = LongitudinalPairs(pats, protocol=str(cfg.get('protocol', 'all')),
                           max_k=int(cfg.get('max_k', 6)),
                           e_table=e_table, hflip=False)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    collate_fn=collate, num_workers=0)
    print(f'split={args.split}  patients={len(pats)}  pairs={len(ds)}')

    model = build_model(cfg)
    in_shape = tuple(int(s) for s in cfg.get('in_shape', (96, 96, 64)))

    # 累积器：e_kept[patch] = 保留了原来 r 的多少能量
    kept = {p: [0.0, 0.0] for p in args.patch}       # patch -> [kept, total]
    kept_roi = {p: [0.0, 0.0] for p in args.patch}
    n_cases = 0

    with torch.no_grad():
        for bi, batch in enumerate(dl):
            if args.limit and bi >= args.limit:
                break
            src = model._source(batch['history'], batch['times'], batch['vol_mask'])
            r = batch['target'] - src                      # 模型要预测的东西
            roi = (batch['seg'] > 0)
            n_cases += r.shape[0]
            for p in args.patch:
                g = tuple(s // p for s in in_shape)
                low = F.adaptive_avg_pool3d(r, g)
                up = F.interpolate(low, size=in_shape, mode='trilinear',
                                   align_corners=False)
                num = ((r - up) ** 2).sum().item()
                den = (r ** 2).sum().item()
                kept[p][0] += den - num
                kept[p][1] += den
                # ROI 内单独统计
                rm = roi.expand_as(r)
                if rm.any():
                    num_r = (((r - up) ** 2) * rm).sum().item()
                    den_r = ((r ** 2) * rm).sum().item()
                    kept_roi[p][0] += den_r - num_r
                    kept_roi[p][1] += den_r

    print(f'\ncases = {n_cases}')
    print(f'{"patch":>6}{"grid":>12}{"每 token 覆盖":>16}'
          f'{"全卷保留能量":>14}{"ROI 保留能量":>14}')
    print('-' * 74)
    vox = [182 / in_shape[0], 218 / in_shape[1], 182 / in_shape[2]]
    for p in args.patch:
        g = tuple(s // p for s in in_shape)
        mm = ' x '.join(f'{v * p:.0f}' for v in vox) + ' mm'
        k_full = kept[p][0] / kept[p][1] if kept[p][1] else float('nan')
        k_roi = kept_roi[p][0] / kept_roi[p][1] if kept_roi[p][1] else float('nan')
        print(f'{p:>6}{str(g):>12}{mm:>16}{k_full:>13.1%}{k_roi:>13.1%}')
    print()
    print('判读：patch=16 那一行的「保留能量」越高，说明 144 token 越够用。')
    print('  >90%  够用；70-90% 有损失；<70% 144 token 是真实瓶颈')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
