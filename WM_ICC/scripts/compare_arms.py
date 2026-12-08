# -*- coding: utf-8 -*-
"""把多个 ``eval/<arm>/summary.json`` 拼成一张对照表。

用法::

    python scripts/compare_arms.py --evals eval/scratch_d384 eval/scratch_d256
    python scripts/compare_arms.py --evals eval/* --metric change_corr_roi

为什么单独写一个：``eval.py`` 每次只报一个模型的四行，实验之间没法直接比。
判据是 ``change_corr_roi``（恒等预测器恰为 0），但**必须同时看 mean 基线**
—— 我们自己的 audit 测到"历史均值"的 Δ-Pearson 已经有 0.37，
所以模型行单独看没有意义。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

METHODS = ('model', 'lci', 'mean', 'linear')
SCOPES = ('full', 'roi')


def load(path: Path) -> dict:
    f = path / 'summary.json'
    if not f.is_file():
        raise SystemExit(f'{f} 不存在；先跑 src/eval.py --out {path}')
    j = json.loads(f.read_text(encoding='utf-8'))
    return j


def get(summary: dict, metric: str, method: str, scope: str) -> float:
    return float(summary.get(f'{metric}_{method}_{scope}', float('nan')))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='compare eval/summary.json across arms')
    ap.add_argument('--evals', nargs='+', required=True,
                    help='一个或多个 eval 输出目录（含 summary.json）')
    ap.add_argument('--metric', default='change_corr',
                    choices=('change_corr', 'nrmse', 'mse', 'win_rate'),
                    help='主指标（默认 change_corr）')
    ap.add_argument('--scope', default='roi', choices=SCOPES)
    ap.add_argument('--json', default=None, help='把对照表另存为 json')
    args = ap.parse_args(argv)

    rows = []
    for d in args.evals:
        p = Path(d)
        j = load(p)
        s = j.get('summary', j)
        arm = p.name
        row = {'arm': arm,
               'params': s.get('params'),
               'layout': s.get('attn_layout', '?'),
               'nrmse_anchor_roi': get(s, 'nrmse', 'lci', 'roi'),
               'n_cases': s.get('n_cases'),
               'empty_roi': s.get('n_empty_roi')}
        for m in METHODS:
            row[m] = get(s, args.metric, m, args.scope)
            row[f'nrmse_{m}'] = get(s, 'nrmse', m, args.scope)
        rows.append(row)

    # ---------------------------------------------------------------- 主表
    print(f'主指标 = {args.metric} ({args.scope})    '
          f'恒等预测器(lci) 的 change_corr 恰为 0')
    print('-' * 110)
    hdr = (f'{"arm":<24}{"layout":>10}{"params":>13}{"nrmse_lci":>11}'
           + ''.join(f'{m:>11}' for m in METHODS))
    print(hdr)
    print('-' * 110)
    for r in rows:
        params = r.get('params')
        pstr = f'{params:,}' if isinstance(params, int) else '-'
        line = (f'{r["arm"]:<24}{str(r.get("layout", "?")):>10}{pstr:>13}'
                f'{r["nrmse_anchor_roi"]:>11.4f}')
        for m in METHODS:
            v = r[m]
            line += f'{v:>11.4f}' if v == v else f'{"n/a":>11}'
        print(line)
    print('-' * 110)

    # ---------------------------------------------------------------- 判读
    print('\n判读（相对 LCI 地板）:')
    for r in rows:
        model = r['model']
        lci = r['lci']
        mean = r['mean']
        if model != model:            # NaN
            print(f'  {r["arm"]}: model 指标是 n/a（空 ROI？）')
            continue
        d_lci = model - lci
        d_mean = model - mean
        beat = '✅' if d_lci > 0 else '❌'
        beat_mean = '✅' if d_mean > 0 else '❌'
        print(f'  {r["arm"]:<24} model={model:+.4f}  '
              f'vs lci {beat} {d_lci:+.4f}   vs mean {beat_mean} {d_mean:+.4f}')

    print('\n注意：`mean` 基线在 LUMIERE 上的 Δ-Pearson 本来就有约 0.37；'
          '\n      模型只有明显超过 mean 才算学到"患者特异进展"，而不只是"平均变化"。')

    # ---------------------------------------------------------------- 警告
    warned = False
    for r in rows:
        if r.get('empty_roi') and r.get('n_cases') and \
                r['empty_roi'] / r['n_cases'] > 0.5:
            print(f'\n[WARN] {r["arm"]}: {r["empty_roi"]:.0f}/{r["n_cases"]:.0f} '
                  'case 的 ROI 为空 —— ROI 指标不可信，检查 seg 与 target 的对齐。')
            warned = True
    if not warned:
        pass

    if args.json:
        Path(args.json).write_text(
            json.dumps({'metric': args.metric, 'scope': args.scope, 'rows': rows},
                       ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'\n-> {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
