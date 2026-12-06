# -*- coding: utf-8 -*-
"""打印各个候选配置的参数量与序列长度，确认搜索空间里的点都可跑。

    python probes/param_table.py
    python probes/param_table.py --shape 96,96,64 --max-volumes 7

对照基线：WM_CRONOS 的 3D U-Net = 7,804,856 参数 / ~204.7 GMAC。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from methods.fm_utils.dit3d import ICC3DDiT

CRONOS_PARAMS = 7_804_856


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', default='96,96,64')
    ap.add_argument('--max-volumes', type=int, default=7)
    args = ap.parse_args(argv)
    shape = tuple(int(s) for s in args.shape.split(','))

    cfgs = [
        ('stage1 L4 d256', dict(depth=4, width=256, heads=4, patch=16)),
        ('stage1 L6 d256', dict(depth=6, width=256, heads=4, patch=16)),
        ('stage1 L8 d256', dict(depth=8, width=256, heads=4, patch=16)),
        ('stage1 L4 d384', dict(depth=4, width=384, heads=6, patch=16)),
        ('stage1 L6 d384', dict(depth=6, width=384, heads=6, patch=16)),
        ('stage1 L8 d384', dict(depth=8, width=384, heads=6, patch=16)),
        ('stage2 p8  L6 d384', dict(depth=6, width=384, heads=6, patch=8)),
    ]

    print(f'volume {shape}, up to {args.max_volumes} volumes in the sequence')
    print(f'CRONOS U-Net baseline = {CRONOS_PARAMS:,} params\n')
    print(f'{"config":<22}{"patch":>6}{"L":>4}{"d":>6}{"tok/vol":>9}'
          f'{"tokens":>8}{"params":>12}{"vs CRONOS":>11}')
    print('-' * 78)
    for name, kw in cfgs:
        enc = (32, 64, 128, 256) if kw['patch'] == 16 else (32, 64, 128)
        dec = (128, 64, 32, 16) if kw['patch'] == 16 else (128, 64, 32)
        m = ICC3DDiT(in_shape=shape, enc_channels=enc, dec_channels=dec, **kw)
        p = m.num_parameters()
        tok = m.n_tokens * args.max_volumes
        print(f'{name:<22}{kw["patch"]:>6}{kw["depth"]:>4}{kw["width"]:>6}'
              f'{m.n_tokens:>9}{tok:>8}{p:>12,}{p / CRONOS_PARAMS:>10.1f}x')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
