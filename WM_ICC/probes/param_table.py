# -*- coding: utf-8 -*-
"""打印各个候选配置的参数量与序列长度，确认搜索空间里的点都可跑。

    python probes/param_table.py
    python probes/param_table.py --shape 96,96,64 --max-volumes 7
    python probes/param_table.py --layout factored     # 只看设计 B

对照基线：WM_CRONOS 的 3D U-Net = 7,804,856 参数 / ~204.7 GMAC。

两种注意力布局（``attn_layout``）：
  full     -- 一次全局自注意力，序列 (V+1)×N，RoPE 4 轴等分（每轴 8 个频率对）
  factored -- 设计 B：时间轴 V+1（1 轴 RoPE，占满 head=32 个频率对）
              + 空间轴 N（3 轴 RoPE，32/16/16 维 = 16/8/8 个频率对）
              注意力对数从 (V+1)²N² 降到 (V+1)N² + N(V+1)²
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from methods.fm_utils.dit3d import ATTENTION_LAYOUTS, ICC3DDiT

CRONOS_PARAMS = 7_804_856

BASE_CFGS = [
    ('L2 d256', dict(depth=2, width=256, heads=4, patch=16)),
    ('L4 d256', dict(depth=4, width=256, heads=4, patch=16)),
    ('L6 d256', dict(depth=6, width=256, heads=4, patch=16)),
    ('L8 d256', dict(depth=8, width=256, heads=4, patch=16)),
    ('L4 d384', dict(depth=4, width=384, heads=6, patch=16)),
    ('L6 d384', dict(depth=6, width=384, heads=6, patch=16)),
    ('L8 d384', dict(depth=8, width=384, heads=6, patch=16)),
    ('p8 L6 d384', dict(depth=6, width=384, heads=6, patch=8)),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--shape', default='96,96,64')
    ap.add_argument('--max-volumes', type=int, default=7)
    ap.add_argument('--layout', default='both', choices=('both',) + ATTENTION_LAYOUTS)
    args = ap.parse_args(argv)
    shape = tuple(int(s) for s in args.shape.split(','))
    layouts = ATTENTION_LAYOUTS if args.layout == 'both' else (args.layout,)

    print(f'volume {shape}, up to {args.max_volumes} volumes in the sequence')
    print(f'CRONOS U-Net baseline = {CRONOS_PARAMS:,} params\n')
    hdr = (f'{"config":<22}{"layout":>10}{"patch":>6}{"L":>4}{"d":>6}'
           f'{"tok/vol":>9}{"tokens":>8}{"attn pairs":>12}{"params":>12}'
           f'{"vs CRONOS":>11}')
    print(hdr)
    print('-' * len(hdr))

    for name, kw in BASE_CFGS:
        for layout in layouts:
            enc = (32, 64, 128, 256) if kw['patch'] == 16 else (32, 64, 128)
            dec = (128, 64, 32, 16) if kw['patch'] == 16 else (128, 64, 32)
            m = ICC3DDiT(in_shape=shape, enc_channels=enc, dec_channels=dec,
                         attn_layout=layout, **kw)
            p = m.num_parameters()
            v = args.max_volumes
            n = m.n_tokens
            tok = n * v
            if layout == 'full':
                pairs = tok * tok
            else:
                pairs = n * v * v + v * n * n
            print(f'{name:<22}{layout:>10}{kw["patch"]:>6}{kw["depth"]:>4}'
                  f'{kw["width"]:>6}{n:>9}{tok:>8}{pairs:>12,}{p:>12,}'
                  f'{p / CRONOS_PARAMS:>10.1f}x')
    print()
    print('attn pairs 说明：full 是 (V+1)²N²，factored 是 N(V+1)² + (V+1)N²。')
    print('  V=6, N=144 时：full = 1,016,064；factored = 152,208（6.7x 少）')
    print('factored 的代价是每块多一套 qkv/proj 且 adaLN 从 6d 变 9d：')
    print('  每块 18d² -> 25d²（+38.9%），L6/d384 总量 22.67M -> 28.88M（+27%）')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
