"""Train ICC-WM: in-context conditional flow matching over longitudinal 3D visits.

Usage
-----
    python src/train.py --config configs/lumiere.yaml
    python src/train.py --config configs/lumiere.yaml --smoke     # synthetic, 20 steps

Environment
-----------
``DATASET_LOCATION`` must contain ``trn_lumiere.npy`` / ``val_lumiere.npy`` /
``tst_lumiere.npy`` (pickled lists of patients, see
``src/data_loaders/lumiere_pairs.py``).

Selection metric
----------------
Checkpoints are ranked by **validation change-correlation**, not by validation
MSE: low reconstruction error is exactly what a collapsed (copy-the-baseline)
model achieves, so selecting on it optimises for the failure mode we are trying
to remove.  NRMSE is still logged, against the identity floor, so the comparison
stays interpretable.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loaders.lumiere_pairs import (LongitudinalPairs, build_e_table, collate,
                                        load_split)
from methods.icc_flow import ICCFlow
from utils.ema import EMA
from utils import metrics as M


# ---------------------------------------------------------------------- config
def load_config(path: str) -> dict:
    import yaml
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_model(cfg: dict) -> ICCFlow:
    keys = dict(
        in_shape=tuple(cfg.get('in_shape', (96, 96, 64))),
        in_ch=int(cfg.get('in_ch', 1)),
        patch=int(cfg.get('patch', 16)),
        enc_channels=tuple(cfg.get('enc_channels', (32, 64, 128, 256))),
        dec_channels=tuple(cfg.get('dec_channels', (128, 64, 32, 16))),
        depth=int(cfg.get('depth', 6)),
        width=int(cfg.get('width', 384)),
        heads=int(cfg.get('heads', 6)),
        mlp_ratio=float(cfg.get('mlp_ratio', 4.0)),
        dropout=float(cfg.get('dropout', 0.0)),
        drop_path=float(cfg.get('drop_path', 0.0)),
        dt0=float(cfg.get('dt0_weeks', 4.0)),
        sigma_max=float(cfg.get('sigma_max', 0.0)),
        sigma_schedule=str(cfg.get('sigma_schedule', 'i2sb')),
        source_mode=str(cfg.get('source_mode', 'weighted')),
        source_sigma_b=float(cfg.get('source_sigma_b', 0.5)),
        train_source_noise=float(cfg.get('source_noise', 0.0)),
        source_aug_prob=float(cfg.get('source_aug_prob', 0.0)),
        hinge_w=float(cfg.get('identity_hinge_w', 0.0)),
        seg_w=float(cfg.get('seg_aux_w', 0.0)),
        n_infer_steps=int(cfg.get('n_infer_steps', 50)),
    )
    return ICCFlow(**keys)


# ------------------------------------------------------------------ smoke data
def synthetic_patients(n_patients: int = 8, shape=(96, 96, 64), max_visits: int = 5,
                       seed: int = 0):
    """Tiny stand-in dataset so the whole pipeline can be exercised without I/O."""
    g = torch.Generator().manual_seed(seed)
    d, h, w = shape
    out = []
    for i in range(n_patients):
        nv = 2 + int(torch.randint(0, max_visits - 1, (1,), generator=g))
        base = torch.randn(1, d, h, w, generator=g) * 0.1
        weeks = sorted(torch.randint(1, 120, (nv,), generator=g).tolist())
        pat = {}
        for j, wk in enumerate(weeks):
            drift = 0.02 * j
            img = (base + drift + torch.randn(1, d, h, w, generator=g) * 0.01).clamp(0, 1)
            seg = torch.zeros(1, d, h, w)
            seg[:, d // 2 - 4:d // 2 + 4, h // 2 - 4:h // 2 + 4, w // 2 - 4:w // 2 + 4] = 2.0
            pat[j] = (img[0].numpy(), seg[0].numpy(), int(wk))
        out.append(pat)
    return out


# ------------------------------------------------------------------- train loop
def parse_overrides(cfg: dict, spec: str | None) -> dict:
    """Apply ``--override k=v,k=v`` using the type already present in the config."""
    if not spec:
        return cfg
    for item in spec.split(','):
        item = item.strip()
        if not item:
            continue
        if '=' not in item:
            raise ValueError(f'override must be key=value, got {item!r}')
        k, v = (s.strip() for s in item.split('=', 1))
        if k not in cfg:
            raise KeyError(f'override key {k!r} not in config '
                           f'(known keys: {sorted(cfg)})')
        ref = cfg[k]
        if isinstance(ref, bool):
            cfg[k] = v.lower() in ('1', 'true', 'yes', 'on')
        elif isinstance(ref, int):
            cfg[k] = int(float(v))
        elif isinstance(ref, float):
            cfg[k] = float(v)
        elif isinstance(ref, (list, tuple)):
            cfg[k] = [type(ref[0])(x) if ref else x for x in v.strip('[]').split(';')]
        else:
            cfg[k] = v
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--smoke', action='store_true', help='synthetic data, few steps')
    ap.add_argument('--out', default=None)
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--override', default=None,
                    help='comma separated key=value overrides, e.g. depth=6,width=384')
    args = ap.parse_args(argv)

    cfg = parse_overrides(load_config(args.config), args.override)
    torch.manual_seed(int(cfg.get('seed', 0)))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out or cfg.get('save_dir', 'checkpoints/lumiere_icc'))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({k: v for k, v in cfg.items() if not isinstance(v, (list, tuple))},
                     ensure_ascii=False, indent=2)[:1200])

    # ---------------------------------------------------------------- data
    if args.smoke:
        pats = synthetic_patients()
        trn, val = pats[:6], pats[6:]
        protocol = 'all'
    else:
        root = Path(os.environ.get('DATASET_LOCATION', cfg.get('dataset_location', 'data')))
        trn = load_split(root / 'trn_lumiere.npy')
        val = load_split(root / 'val_lumiere.npy')
        protocol = str(cfg.get('protocol', 'all'))

    e_table = build_e_table(trn, bucket_weeks=float(cfg.get('bucket_weeks', 8.0)),
                            max_k=cfg.get('max_k', 6))
    common = dict(protocol=protocol, max_k=cfg.get('max_k', 6),
                  e_table=e_table, bucket_weeks=float(cfg.get('bucket_weeks', 8.0)))
    ds_trn = LongitudinalPairs(trn, hflip=True, **common)
    ds_val = LongitudinalPairs(val, **common)
    print(f'pairs: train={len(ds_trn)}  val={len(ds_val)}  e_table={dict(list(e_table.items())[:6])}')

    bs = int(cfg.get('batch_size', 2))
    dl_trn = DataLoader(ds_trn, batch_size=bs, shuffle=True, collate_fn=collate,
                        num_workers=int(cfg.get('num_workers', 0)), drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False, collate_fn=collate,
                        num_workers=0)

    # --------------------------------------------------------------- model
    model = build_model(cfg).to(device)
    n_par = model.num_parameters()
    print(f'params = {n_par:,}')
    ema = EMA(model, decay=float(cfg.get('ema_decay', 0.999)))

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr', 1e-4)),
                            weight_decay=float(cfg.get('weight_decay', 0.01)))
    epochs = int(cfg.get('num_epochs', 100))
    steps_per_epoch = max(1, len(dl_trn))
    total = steps_per_epoch * epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = int(float(cfg.get('warmup_ratio', 0.1)) * total)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    # --------------------------------------------------------------- helpers
    @torch.no_grad()
    def evaluate(n_batches: int | None = None, do_dtime: bool = False) -> dict:
        ema.shadow.eval()
        acc = {'full': [], 'roi': []}
        win = []
        for bi, batch in enumerate(dl_val):
            if n_batches and bi >= n_batches:
                break
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            pred = ema.shadow.predict(batch, n_steps=int(cfg.get('n_eval_steps', 20)))
            hist = batch['history']
            v = hist.shape[1]
            last_idx = (batch['vol_mask'][:, :v].sum(1) - 1).clamp_min(0)
            anchor = hist[torch.arange(hist.shape[0], device=device), last_idx]
            gt = batch['target']
            seg = batch['seg']
            roi = seg > 0
            acc['full'].append(M.summarise(pred, gt, anchor))
            acc['roi'].append(M.summarise(pred, gt, anchor, mask=roi))
            win.append(M.win_rate(pred, gt, anchor).item())
        if not acc['full']:
            return {}
        out = {}
        for k in ('full', 'roi'):
            for key in acc[k][0]:
                out[f'{key}_{k}'] = sum(d[key] for d in acc[k]) / len(acc[k])
        out['win_rate'] = sum(win) / max(1, len(win))
        if do_dtime:
            batch = next(iter(dl_val))
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            # ICCFlow.predict(batch) integrates using batch['times'], so the
            # sweep only has to rewrite the last column.
            out['dtime'] = M.delta_t_response(
                lambda b: ema.shadow.predict(b, n_steps=20), batch)
        return out

    # ------------------------------------------------------------------ train
    step = 0
    best = -1e9
    t0 = time.time()
    stop = False
    for ep in range(epochs):
        model.train()
        for batch in dl_trn:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            resp = model.training_step(batch)
            loss = resp['loss']
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get('grad_clip', 1.0)))
            opt.step()
            sched.step()
            ema.update(model)
            step += 1
            if step % int(cfg.get('log_interval', 10)) == 0:
                logs = {k: round(float(v), 6) for k, v in resp['logs'].items()}
                print(f'ep {ep:3d} step {step:5d} lr {sched.get_last_lr()[0]:.2e} {logs}')
            if step >= total:
                stop = True
                break

        val = evaluate(n_batches=int(cfg.get('val_batches', 8)))
        if val:
            print(f'  [val ep {ep}] ' + ' '.join(
                f'{k}={v:.4f}' for k, v in val.items() if isinstance(v, float)))
            score = val.get('change_corr_roi', val.get('change_corr_full', 0.0))
            if score > best:
                best = score
                torch.save({'model': model.state_dict(), 'ema': ema.state_dict(),
                            'cfg': cfg, 'val': val, 'step': step},
                           out_dir / 'best.pt')
                print(f'  * new best change_corr={score:.4f} -> {out_dir / "best.pt"}')
        if stop:
            break

    torch.save({'model': model.state_dict(), 'ema': ema.state_dict(), 'cfg': cfg,
                'step': step}, out_dir / 'last.pt')
    print(f'done in {(time.time() - t0) / 60:.1f} min, best val change_corr={best:.4f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
