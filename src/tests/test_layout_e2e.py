# -*- coding: utf-8 -*-
"""端到端：两种注意力布局都能真实训练 + 评估 + 出对照表。

`test_factored.py` 测的是模块级正确性（等价性、掩码、reshape）；
这个测试补的是**接线正确性**：`train.py` 与 `eval.py` 两条独立路径
都要支持 `attn_layout=factored`。

为什么必须单独测：`eval.py` 曾经硬取 `blocks[0].attn`，
而 `FactoredDiTBlock` 只有 `attn_s` —— 训练能跑完、评估直接崩。
这类 bug 模块级测试抓不到。

约 4~6 分钟（两次 train + 两次 eval，CPU）。
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


import numpy as np  # noqa: E402

D, H, W = 32, 32, 16
rng = np.random.default_rng(0)


def pat(n):
    base = rng.normal(0, .1, (D, H, W)).astype(np.float32)
    d = {}
    for j, wk in enumerate(sorted(rng.integers(1, 60, n).tolist())):
        img = np.clip(base + .03 * j + rng.normal(0, .01, (D, H, W)), 0, 1).astype(np.float32)
        seg = np.zeros((D, H, W), np.float32)
        seg[D // 2 - 2:D // 2 + 2, H // 2 - 2:H // 2 + 2, W // 2 - 1:W // 2 + 1] = 2.
        d[j] = (img, seg, int(wk))
    return d


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix='icc_layout_e2e_'))
    data = tmp / 'data'
    data.mkdir()
    np.save(data / 'trn_lumiere.npy', [pat(3) for _ in range(5)], allow_pickle=True)
    np.save(data / 'val_lumiere.npy', [pat(3) for _ in range(2)], allow_pickle=True)
    np.save(data / 'tst_lumiere.npy', [pat(3) for _ in range(2)], allow_pickle=True)
    env = dict(os.environ, DATASET_LOCATION=str(data), PYTHONIOENCODING='utf-8')

    OV = ('in_shape=[32;32;16],patch=16,depth=2,width=256,heads=4,'
          'enc_channels=[16;32;64;128],dec_channels=[64;32;16;8],'
          'num_epochs=3,log_interval=5,val_batches=0,patience=999,eval_every=1')

    for layout in ('full', 'factored'):
        run = tmp / f'run_{layout}'
        r = subprocess.run([PY, 'src/train.py', '--config', 'configs/lumiere.yaml',
                            '--out', str(run), '--max-steps', '3',
                            '--override', f'{OV},attn_layout={layout}'],
                           cwd=str(REPO), env=env, capture_output=True, text=True,
                           encoding='utf-8', timeout=1800)
        check(f'train [{layout}] exit 0', r.returncode == 0,
              (r.stderr or '')[-400:] if r.returncode else '')
        if r.returncode:
            print(r.stdout[-1200:])
            continue
        ck = run / 'best.pt'
        check(f'train [{layout}] 写出 best.pt', ck.exists())

        ev = tmp / f'eval_{layout}'
        r2 = subprocess.run([PY, 'src/eval.py', '--config', 'configs/lumiere.yaml',
                             '--ckpt', str(ck), '--split', 'tst', '--out', str(ev),
                             '--n-steps', '3'],
                            cwd=str(REPO), env=env, capture_output=True, text=True,
                            encoding='utf-8', timeout=1800)
        check(f'eval [{layout}] exit 0', r2.returncode == 0,
              (r2.stderr or '')[-600:] if r2.returncode else '')
        if r2.returncode:
            print(r2.stdout[-1200:])
            continue

        s = json.loads((ev / 'summary.json').read_text(encoding='utf-8'))
        summ = s.get('summary', s)
        check(f'eval [{layout}] 含 4 个方法',
              all(f'change_corr_{m}_roi' in summ
                  for m in ('model', 'lci', 'mean', 'linear')))
        check(f'eval [{layout}] summary 记录 attn_layout',
              summ.get('attn_layout') == layout, f"{summ.get('attn_layout')!r}")
        check(f'eval [{layout}] summary 记录 heads',
              summ.get('heads') == 4, f"{summ.get('heads')}")
        check(f'eval [{layout}] LCI 的 change_corr 恰为 0',
              abs(float(summ['change_corr_lci_roi'])) < 1e-6,
              f"{float(summ['change_corr_lci_roi']):.2e}")
        check(f'eval [{layout}] per_case.csv 非空',
              (ev / 'per_case.csv').exists()
              and (ev / 'per_case.csv').stat().st_size > 50)
        dt = s.get('dtime', {})
        check(f'eval [{layout}] 含 Δτ 三条曲线',
              all(k in dt for k in ('displacement_from_source',
                                    'displacement_from_anchor', 'source_drift'))
              and len(dt['displacement_from_source']) == 5)

    print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
    print(f'临时目录 {tmp}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
