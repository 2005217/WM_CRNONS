# -*- coding: utf-8 -*-
"""端到端管线测试：合成数据集 → 训练 → 评估 → 基线对比。

这是唯一一个把**所有组件**串起来跑的测试：
  load_split(np.save 格式) → LongitudinalPairs → collate → ICCFlow
  → training_step → EMA → evaluate → predict → metrics → baselines
  → eval.py 的 summary.json / per_case.csv

之前 `load_split` 读不了 `np.save` 就是这个层面没测出来。
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

# 可移植：从 __file__ 推仓库根，Python 用当前解释器。
# （之前这两行写死了 Windows 路径 `D:\WM_NESDE\WM_ICC` / `D:\ANACONDA\...`，
#   在 Linux 上直接 ModuleNotFoundError。别再写绝对路径。）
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


D, H, W = 32, 32, 16


def make_patient(pid: int, n_visits: int, rng: np.random.Generator):
    """一个患者的 dict：{idx: (img(D,H,W), seg(D,H,W), week)}。"""
    base = rng.normal(0, 0.1, (D, H, W)).astype(np.float32)
    weeks = sorted(rng.integers(1, 60, size=n_visits).tolist())
    pat = {}
    for j, wk in enumerate(weeks):
        drift = 0.03 * j
        img = np.clip(base + drift + rng.normal(0, 0.01, (D, H, W)), 0, 1).astype(np.float32)
        seg = np.zeros((D, H, W), np.float32)
        seg[D // 2 - 2:D // 2 + 2, H // 2 - 2:H // 2 + 2, W // 2 - 1:W // 2 + 1] = 2.0
        pat[j] = (img, seg, int(wk))
    return pat


def main() -> int:
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix='icc_e2e_'))
    data = tmp / 'data'
    data.mkdir()

    # ---- 三个 split，全部用 np.save(allow_pickle=True) —— 上游的真实格式
    splits = {
        'trn': [make_patient(i, 3 + i % 2, rng) for i in range(8)],
        'val': [make_patient(100 + i, 3, rng) for i in range(3)],
        'tst': [make_patient(200 + i, 3, rng) for i in range(3)],
    }
    for name, pats in splits.items():
        np.save(data / f'{name}_lumiere.npy', pats, allow_pickle=True)
    check('合成数据用 np.save 写出（模拟上游格式）',
          (data / 'trn_lumiere.npy').read_bytes()[:6] == b'\x93NUMPY')

    # ---- load_split 必须能读
    from data_loaders.lumiere_pairs import load_split
    got = load_split(data / 'trn_lumiere.npy')
    check('load_split 能读 np.save 格式', isinstance(got, list) and len(got) == 8,
          f'len={len(got) if isinstance(got, list) else "?"}')

    # ---- 数据管线
    from data_loaders.lumiere_pairs import (LongitudinalPairs, build_e_table, collate)
    from torch.utils.data import DataLoader
    e_table = build_e_table(got, bucket_weeks=8, max_k=6)
    ds = LongitudinalPairs(got, protocol='all', max_k=6, e_table=e_table, bucket_weeks=8)
    check('数据集非空', len(ds) > 0, f'{len(ds)} pairs')
    dl = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate)
    batch = next(iter(dl))
    v = batch['history'].shape[1]
    check('collate 状态槽为真', bool(batch['vol_mask'][:, v].all()))
    check('collate pad 槽为假', not bool(batch['vol_mask'][:, :v].sum(1).gt(v).any()))

    # ---- 模型 + 一步训练
    from methods.icc_flow import ICCFlow
    model = ICCFlow(in_shape=(D, H, W), patch=16,
                    enc_channels=(16, 32, 64, 128), dec_channels=(64, 32, 16, 8),
                    depth=2, width=64, heads=4, drop_path=0.1)
    resp = model.training_step(batch)
    check('training_step 产出有限损失', bool(torch.isfinite(resp['loss'].detach())),
          f"{float(resp['loss'].detach()):.4f}")
    resp['loss'].backward()
    check('梯度非零', any(p.grad is not None and p.grad.abs().sum() > 0
                          for p in model.parameters()))

    # ---- 基线
    from utils.baselines import BASELINES, last_valid_index
    from utils import metrics as M
    hist, times, mask = batch['history'], batch['times'], batch['vol_mask']
    anchor = hist[torch.arange(hist.shape[0]), last_valid_index(mask[:, :v])]
    for name, fn in BASELINES.items():
        pred = fn(hist, times, mask)
        check(f'baseline[{name}] 形状', tuple(pred.shape) == tuple(batch['target'].shape))
        # 只有 lci / mean 保证落在输入强度范围内；linear 是外推，默认不裁剪
        # （LUMIERE 真实强度约 [-0.38, 1.37]，不是 [0,1]），只需有限。
        if name == 'linear':
            check(f'baseline[{name}] 有限', bool(torch.isfinite(pred).all()),
                  f'[{float(pred.min()):.3f},{float(pred.max()):.3f}]')
        else:
            check(f'baseline[{name}] 有界',
                  float(pred.min()) >= -1e-6 and float(pred.max()) <= 1 + 1e-6,
                  f'[{float(pred.min()):.3f},{float(pred.max()):.3f}]')
    # LCI 必须逐 bit 等于 anchor
    lci = BASELINES['lci'](hist, times, mask)
    check('baseline lci == anchor（恒等基线定义正确）', bool(torch.equal(lci, anchor)))
    # 恒等预测器的 change_corr 必须是 0
    cc = M.change_correlation(anchor, batch['target'], anchor)
    check('恒等预测器 change_corr = 0', float(cc.abs().max()) == 0.0)
    # linear 在只有 1 次历史时必须退化成 LCI
    h1 = hist[:, :1]
    m1 = torch.ones(1, 2, dtype=torch.bool) if hist.shape[0] > 1 else torch.ones(hist.shape[0], 2,
                                                                               dtype=torch.bool)
    pred_lin1 = BASELINES['linear'](h1, times[:, :2], torch.ones(h1.shape[0], 2, dtype=torch.bool))
    check('只有 1 次历史时 linear 退化为 LCI', bool(torch.equal(
        pred_lin1, h1[:, 0])))

    # ---- 真跑训练（几 epoch）
    run = tmp / 'run'
    env = dict(os.environ, DATASET_LOCATION=str(data), PYTHONIOENCODING='utf-8')
    tr = subprocess.run(
        [PY, 'src/train.py', '--config', 'configs/lumiere.yaml',
         '--out', str(run), '--max-steps', '4',
         '--override',
         'in_shape=[32;32;16],patch=16,depth=2,width=64,heads=4,'
         'enc_channels=[16;32;64;128],dec_channels=[64;32;16;8],'
         'num_epochs=4,log_interval=1,val_batches=0,patience=999'],
        cwd=str(REPO), env=env, capture_output=True, text=True, encoding='utf-8', timeout=900)
    check('train.py 退出码 0', tr.returncode == 0,
          (tr.stderr or '')[-400:] if tr.returncode else '')
    check('写出 best.pt', (run / 'best.pt').exists())
    check('写出 last.pt', (run / 'last.pt').exists())
    if tr.returncode != 0:
        print(tr.stdout[-2000:])
        print(tr.stderr[-2000:])

    # ---- 评估（含基线与 dtime）
    ev = tmp / 'eval'
    er = subprocess.run(
        [PY, 'src/eval.py', '--config', 'configs/lumiere.yaml',
         '--ckpt', str(run / 'best.pt'), '--split', 'tst', '--out', str(ev),
         '--n-steps', '3'],
        cwd=str(REPO), env=env, capture_output=True, text=True, encoding='utf-8', timeout=900)
    check('eval.py 退出码 0', er.returncode == 0,
          (er.stderr or '')[-600:] if er.returncode else '')
    if er.returncode != 0:
        print(er.stdout[-2000:])
        print(er.stderr[-2000:])
    else:
        s = json.loads((ev / 'summary.json').read_text(encoding='utf-8'))
        names = set(s['summary']) if isinstance(s.get('summary'), dict) else set()
        keys = [k for k in names if k.endswith('_full')]
        import re
        methods = sorted({re.sub(r'^.*?_(lci|mean|linear|model)_full$', r'\1', k)
                          for k in keys})
        check('summary 含 model 与三个基线', {'model', 'lci', 'mean', 'linear'} <= set(methods),
              f'{methods}')
        check('summary 含 Δτ 扫描', 'dtime' in s
              and len(s['dtime']['displacement_from_source']) == 5,
              f"{s.get('dtime', {}).get('displacement_from_source')}")
        check('Δτ 扫描同时报告 source drift（区分模型运动与源漂移）',
              'source_drift' in s['dtime'] and 'displacement_from_anchor' in s['dtime'])
        check('per_case.csv 存在且非空', (ev / 'per_case.csv').exists()
              and (ev / 'per_case.csv').stat().st_size > 100)
        # 恒等基线在 change_corr 上必须 ≈ 0
        lci_key = [k for k in s['summary'] if k.startswith('change_corr_lci_')]
        for k in lci_key:
            val = s['summary'][k]
            check(f'{k} ≈ 0（LCI 是无变化预测）', abs(val) < 1e-5, f'{val:.2e}')
        print('\n--- eval.py 输出 ---')
        print('\n'.join(er.stdout.splitlines()[-14:]))

    print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
    print(f'临时目录: {tmp}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
