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
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loaders.lumiere_pairs import (LongitudinalPairs, build_e_table, collate,
                                        load_split)
from methods.icc_flow import ICCFlow, last_valid_index
from utils.ema import EMA
from utils import metrics as M


# ---------------------------------------------------------------------- config
def load_config(path: str) -> dict:
    import yaml
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_model_empty_keys() -> set:
    """Config keys that ``build_model`` + the training loop actually consume."""
    return {
        'model_type', 'in_shape', 'in_ch', 'patch', 'enc_channels', 'dec_channels',
        'depth', 'width', 'heads', 'mlp_ratio', 'dropout', 'drop_path',
        'dt0_weeks', 'sigma_max', 'sigma_schedule', 'source_mode',
        'source_sigma_b', 'source_noise', 'source_aug_prob',
        'identity_hinge_w', 'seg_aux_w', 'n_infer_steps', 'n_eval_steps',
        'protocol', 'max_k', 'bucket_weeks', 'batch_size', 'num_workers',
        'lr', 'weight_decay', 'num_epochs', 'warmup_ratio', 'grad_clip',
        'ema_decay', 'log_interval', 'val_batches', 'seed', 'save_dir',
        'dataset_location', 'amp', 'grad_accum', 'patience', 'min_epochs',
        'dtime_every', 'dtime_batch', 'eval_every', 'amp_dtype', 'save_every',
        'init_from', 'attn_layout', 'same_pos_bias',
        # eval-only keys: read by src/eval.py, not by training. Listing them here
        # keeps the "unconsumed key" warning meaningful.
        'value_range', 'baselines',
    }


def _amp_dtype(cfg: dict, device: torch.device):
    """Return the autocast dtype, or None to stay in fp32.

    bf16 is preferred over fp16 on Ampere+ because it needs no GradScaler and
    the ConvStem activations are the memory hog; on CPU we keep fp32 (bf16 CPU
    conv is slow and the smoke path does not need it).
    """
    if not cfg.get('amp', True) or device.type != 'cuda':
        return None
    want = str(cfg.get('amp_dtype', 'bf16')).lower()
    if want == 'fp16':
        return torch.float16
    if not torch.cuda.is_bf16_supported():
        print('[WARN] bf16 not supported on this GPU, falling back to fp16')
        return torch.float16
    return torch.bfloat16


def _np_rng_state_python() -> tuple:
    """numpy RNG state as **plain Python** so checkpoints stay weights_only-safe.

    ``np.random.get_state()`` returns a tuple whose second element is an
    ``ndarray``; pickling that makes ``torch.load(..., weights_only=True)``
    refuse the file (``numpy._core.multiarray._reconstruct`` is not an allowed
    global).  Storing a list instead keeps the checkpoint a plain data structure.
    """
    st = np.random.get_state()
    return (str(st[0]), [int(x) for x in st[1]], int(st[2]), int(st[3]), float(st[4]))


def _set_np_rng_state_python(st: tuple) -> None:
    np.random.set_state((st[0], np.array(st[1], dtype=np.uint32), st[2], st[3], st[4]))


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
        attn_layout=str(cfg.get('attn_layout', 'full')),
        same_pos_bias=str(cfg.get('same_pos_bias', 'none')),
    )
    return ICCFlow(**keys)


def _fmt_hms(sec: float) -> str:
    """秒 -> 人类可读的时长（x.x s / x.x min / x.x h）。"""
    if not math.isfinite(sec) or sec < 0:
        return '?'
    if sec < 60:
        return f'{sec:.1f}s'
    if sec < 3600:
        return f'{sec / 60:.1f}min'
    return f'{sec / 3600:.2f}h'


class _Progress:
    """极简进度条 + ETA，**不依赖 tqdm**。

    在 tty 上用 ``\\r`` 原地刷新；重定向到文件（``tee`` / ``nohup``）时改成
    每 ``log_interval`` 步打一行，避免日志里塞满回车符。

    用法::

        bar = _Progress(len(dl_trn), desc='ep 0/150')
        for batch in dl_trn:
            ...
            bar.update(loss=float(loss))
        bar.close()
    """

    def __init__(self, total: int, desc: str = '', log_interval: int = 10,
                 width: int = 24):
        self.total = max(1, int(total))
        self.desc = desc
        self.n = 0
        self.log_interval = max(1, int(log_interval))
        self.width = width
        self.t_start = time.time()
        self.tty = bool(getattr(sys.stdout, 'isatty', lambda: False)())
        self._last_print = 0

    def _render(self, extra: str = '') -> str:
        frac = self.n / self.total
        filled = int(self.width * frac)
        bar = '#' * filled + '-' * (self.width - filled)
        elapsed = time.time() - self.t_start
        per = elapsed / self.n if self.n else 0.0
        eta = per * (self.total - self.n)
        return (f'{self.desc} [{bar}] {self.n}/{self.total} steps  '
                f'{per:.2f}s/step  eta {_fmt_hms(eta)}  {extra}').rstrip()

    def update(self, n: int = 1, **extra):
        self.n += n
        extra_s = ' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}'
                           for k, v in extra.items())
        if self.tty:
            sys.stdout.write('\r' + self._render(extra_s)[:200])
            sys.stdout.flush()
        elif self.n - self._last_print >= self.log_interval:
            self._last_print = self.n
            print(self._render(extra_s), flush=True)

    def close(self, extra: str = ''):
        if self.tty:
            sys.stdout.write('\r' + self._render(extra).ljust(200)[:200] + '\n')
            sys.stdout.flush()
        elif extra and self.n != self._last_print:
            # 只有自上次打印后又前进过才补一行，避免和最后一次 update 重复
            print(self._render(extra), flush=True)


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
    """Apply ``--override k=v,k=v`` using the type already present in the config.

    Bracket-aware: ``enc_channels=[32;64]`` (note ``;`` inside a list) and a
    plain ``depth=6,width=384`` both work.  Commas inside ``[...]`` do **not**
    split the override, which the previous naive ``spec.split(',')`` got wrong.
    """
    if not spec:
        return cfg

    items, depth, cur = [], 0, []
    for ch in spec:
        if ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
        if ch == ',' and depth == 0:
            items.append(''.join(cur))
            cur = []
        else:
            cur.append(ch)
    items.append(''.join(cur))

    for item in items:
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
            cfg[k] = int(round(float(v)))
        elif isinstance(ref, float):
            cfg[k] = float(v)
        elif isinstance(ref, (list, tuple)):
            body = v.strip().strip('[]()')
            parts = [p for p in body.replace(',', ';').split(';') if p.strip()]
            if not parts:
                raise ValueError(f'override {k!r}: empty list')
            elem = type(ref[0]) if ref else float
            cfg[k] = [elem(p) for p in parts]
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
    ap.add_argument('--resume', default=None,
                    help='resume from a last.pt written by this script')
    args = ap.parse_args(argv)

    cfg = parse_overrides(load_config(args.config), args.override)
    # Reject silently-ignored config keys instead of running with defaults that
    # the YAML does not actually control.
    model_type = str(cfg.get('model_type', 'icc_flow'))
    if model_type != 'icc_flow':
        raise SystemExit(f"model_type must be 'icc_flow' (this repo only has that "
                         f"method), got {model_type!r}")
    known = set(build_model_empty_keys())
    unknown = [k for k in cfg if k not in known]
    if unknown:
        print(f'[WARN] config keys not consumed by train.py: {unknown}')
    seed = int(cfg.get('seed', 0))
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = _amp_dtype(cfg, device)
    grad_accum = max(1, int(cfg.get('grad_accum', 1)))
    out_dir = Path(args.out or cfg.get('save_dir', 'checkpoints/lumiere_icc'))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'device={device}  amp={amp_dtype}  grad_accum={grad_accum}  seed={seed}')
    print(json.dumps({k: v for k, v in cfg.items() if not isinstance(v, (list, tuple))},
                     ensure_ascii=False, indent=2)[:1200])

    # ---------------------------------------------------------------- data
    if args.smoke:
        pats = synthetic_patients(shape=tuple(cfg.get('in_shape', (96, 96, 64))))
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
    if len(ds_trn) == 0:
        raise SystemExit(
            'no training pairs: check protocol / max_k / min_history and that '
            f'{root} contains at least one patient with >= 2 visits'
        )
    if len(ds_val) == 0:
        print('[WARN] no validation pairs -- model selection is disabled')
    if not e_table:
        print('[WARN] e(dt) table is empty -- identity hinge will be inert')

    bs = int(cfg.get('batch_size', 2))
    nw = int(cfg.get('num_workers', 0))
    dl_trn = DataLoader(ds_trn, batch_size=bs, shuffle=True, collate_fn=collate,
                        num_workers=nw, drop_last=False, persistent_workers=nw > 0)
    dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False, collate_fn=collate,
                        num_workers=0)

    # --------------------------------------------------------------- model
    model = build_model(cfg).to(device)
    n_par = model.num_parameters()
    print(f'params = {n_par:,}')
    # Optional pretrained block init (VolDiT-XS). Happens BEFORE the EMA is
    # constructed so the shadow copy starts from the pretrained weights too.
    init_from = str(cfg.get('init_from') or '').strip()
    init_report = None
    if init_from:
        from utils.pretrained import load_voldit_blocks
        init_report = load_voldit_blocks(model, init_from)
        print(f'[init] pretrained blocks: {init_report["loaded"]} tensors '
              f'from {Path(init_from).name}')
    else:
        print('[init] training from scratch (init_from is empty)')
    ema = EMA(model, decay=float(cfg.get('ema_decay', 0.999)))

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr', 1e-4)),
                            weight_decay=float(cfg.get('weight_decay', 0.01)))
    epochs = int(cfg.get('num_epochs', 150))
    if grad_accum > 1 and len(dl_trn) < grad_accum:
        raise SystemExit(
            f'only {len(dl_trn)} training batches per epoch but grad_accum={grad_accum}: '
            'not even one optimizer step would be taken, yet the run would still '
            'write a "trained" checkpoint. Lower grad_accum or raise batch_size.'
        )
    steps_per_epoch = max(1, math.ceil(len(dl_trn) / grad_accum))
    total = steps_per_epoch * epochs
    # ``is not None`` rather than truthiness: ``--max-steps 0`` used to be falsy
    # and silently ran the full schedule.
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise SystemExit(f'--max-steps must be >= 1, got {args.max_steps}')
        total = min(total, args.max_steps)
    warmup = int(float(cfg.get('warmup_ratio', 0.05)) * total)
    print(f'steps/epoch = {steps_per_epoch}  total = {total}  warmup = {warmup}')

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype is torch.float16))

    # ------------------------------------------------------------- resume
    start_epoch = 0
    step = 0
    best = -1e9
    ep = -1
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['model'])
        if 'ema' in ck:
            ema.shadow.load_state_dict(ck['ema'])
            ema.n_updates = int(ck.get('ema_n_updates', 0))
        if 'optimizer' in ck:
            opt.load_state_dict(ck['optimizer'])
        else:
            print('[WARN] checkpoint has no optimizer state: resuming from a '
                  'best.pt-style file restarts AdamW momentum and the LR schedule')
        if 'scheduler' in ck:
            sched.load_state_dict(ck['scheduler'])
        if ck.get('scaler') is not None:
            scaler.load_state_dict(ck['scaler'])
        if ck.get('rng') is not None:
            torch.set_rng_state(ck['rng'])
        if ck.get('cuda_rng') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        if ck.get('numpy_rng') is not None:
            _set_np_rng_state_python(ck['numpy_rng'])
        if ck.get('python_rng') is not None:
            random.setstate(ck['python_rng'])
        start_epoch = int(ck.get('epoch', 0)) + 1
        ep = start_epoch - 1
        step = int(ck.get('step', 0))
        best = float(ck.get('best', -1e9))
        print(f'resumed from {args.resume} at epoch {start_epoch} step {step} '
              f'(best={best:.4f})')
    if start_epoch >= epochs:
        # Resuming a run that already finished used to fall through the loop with
        # `ep` unbound and crash on the final save.
        print(f'nothing to do: checkpoint is at epoch {start_epoch} but '
              f'num_epochs={epochs}. Nothing was trained.')
        return 0

    # --------------------------------------------------------------- helpers
    def save(payload: dict, path: Path, keep_optim: bool = False) -> None:
        """Atomic checkpoint write (never leave a truncated .pt behind)."""
        if keep_optim:
            payload = dict(payload, optimizer=opt.state_dict(),
                           scheduler=sched.state_dict(),
                           ema_n_updates=ema.n_updates,
                           scaler=scaler.state_dict() if scaler.is_enabled() else None,
                           rng=torch.get_rng_state(),
                           numpy_rng=_np_rng_state_python(),
                           python_rng=random.getstate(),
                           cuda_rng=(torch.cuda.get_rng_state_all()
                                     if torch.cuda.is_available() else None),
                           total=total, warmup=warmup)
        tmp = path.with_suffix(path.suffix + '.tmp')
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def _nanavg(pairs):
        """Average of (value, count) pairs, skipping NaN/inf, weighted by count."""
        num, den = 0.0, 0
        for v, c in pairs:
            if isinstance(v, float) and math.isfinite(v) and c > 0:
                num += v * c
                den += c
        return num / den if den else float('nan')

    @torch.no_grad()
    def evaluate(n_batches: int | None = None, do_dtime: bool = False) -> dict:
        """Validation over ``dl_val``.

        Aggregation is **NaN-aware and sample-count weighted**: an empty-ROI
        case yields NaN (see ``utils.metrics``) and must be skipped rather than
        poisoning the average, and a short trailing batch must not get the same
        weight as a full one.
        """
        ema.shadow.eval()
        keys = None
        acc = {}
        # 「source 参考线」：模型自己 v≡0 时的输出（interval-weighted 平均）。
        # 诊断上很重要 —— ConvHead 末层零初始化让训练第 0 步的 pred 就等于
        # source，所以 epoch 0 的 change_corr 全是 source 贡献的。只有
        # change_corr_model 明显高于 change_corr_source，才说明网络学到了东西。
        acc_src = {}
        empty_roi = 0
        n_cases = 0
        for bi, batch in enumerate(dl_val):
            if n_batches and bi >= n_batches:
                break
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            pred = ema.shadow.predict(batch, n_steps=int(cfg.get('n_eval_steps', 20)))
            gt = batch['target']
            anchor = _anchor(batch)
            n = gt.shape[0]
            roi = batch['seg'] > 0
            has_roi = roi.reshape(n, -1).any(1)
            empty_roi += int((~has_roi).sum().item())
            n_cases += n

            full = M.summarise(pred, gt, anchor)
            roi_masked = M.summarise(pred, gt, anchor, mask=roi)
            if keys is None:
                keys = [k for k in full if not k.endswith('_n') and k != 'n_cases']
                for kk in keys:
                    acc[f'{kk}_full'] = []
                    acc[f'{kk}_roi'] = []
                    acc_src[f'{kk}_roi'] = []
            for kk in keys:
                # weight by the number of cases that actually contributed, not by
                # the batch size (a batch can contain NaN/empty-ROI cases)
                acc[f'{kk}_full'].append(
                    (full[kk], full.get(f'{kk}_n', n)))
                acc[f'{kk}_roi'].append(
                    (roi_masked[kk], roi_masked.get(f'{kk}_n', int(has_roi.sum()))))

            src = ema.shadow._source(batch['history'], batch['times'],
                                     batch['vol_mask'])
            src_roi = M.summarise(src, gt, anchor, mask=roi)
            for kk in keys:
                acc_src[f'{kk}_roi'].append(
                    (src_roi[kk], src_roi.get(f'{kk}_n', int(has_roi.sum()))))

        if keys is None:
            return {}
        out = {k: _nanavg(v) for k, v in acc.items()}
        # 只挑两个最关键的 source 指标进日志，避免刷屏
        for kk in ('change_corr', 'nrmse'):
            out[f'{kk}_source_roi'] = _nanavg(acc_src[f'{kk}_roi'])
        out['n_val_cases'] = float(n_cases)
        out['empty_roi_cases'] = float(empty_roi)
        if do_dtime:
            batch = next(iter(dl_val))
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            # Same implementation as src/eval.py: report both |pred-source| (the
            # motion the network adds, ~0 for a v=0 model) and |pred-anchor|
            # (which also contains the query-dependent source drift).
            out['dtime'] = M.delta_t_response(
                lambda b: ema.shadow.predict(b, n_steps=20), batch,
                source_fn=lambda b: ema.shadow._source(b['history'], b['times'],
                                                       b['vol_mask']),
            )
        return out

    def _anchor(batch):
        """Last real history scan per sample -- the identity floor / hinge anchor."""
        hist = batch['history']
        v = hist.shape[1]
        if torch.is_tensor(batch.get('vol_mask')):
            idx = last_valid_index(batch['vol_mask'][:, :v])
        else:
            idx = torch.full((hist.shape[0],), v - 1, dtype=torch.long, device=hist.device)
        return hist[torch.arange(hist.shape[0], device=hist.device), idx]

    # ------------------------------------------------------------------ train
    t0 = time.time()
    stop = False
    n_skipped = 0
    bad_epochs = 0
    patience = int(cfg.get('patience', 30))
    min_epochs = int(cfg.get('min_epochs', 20))
    dtime_every = int(cfg.get('dtime_every', 0))
    eval_every = max(1, int(cfg.get('eval_every', 1)))
    save_every = int(cfg.get('save_every', 10))

    for ep in range(start_epoch, epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        micro = 0
        n_batches = len(dl_trn)
        ep_t0 = time.time()
        log_int = int(cfg.get('log_interval', 10))
        # 进度条计的是**优化步**，不是 micro-batch；每 epoch 的优化步数是
        # ceil(n_batches / grad_accum)（末尾不足一个窗口也会 flush）。
        steps_target = max(1, math.ceil(n_batches / grad_accum))
        bar = _Progress(steps_target, desc=f'ep {ep:3d}/{epochs}',
                        log_interval=log_int)
        last_loss = float('nan')
        for bi, batch in enumerate(dl_trn):
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                resp = model.training_step(batch)
                loss = resp['loss'] / grad_accum
            last_loss = float(loss.detach())
            # A single non-finite loss poisons every weight (and the EMA) while
            # the loop happily runs to completion and writes only last.pt.
            if not torch.isfinite(loss):
                n_skipped += 1
                print(f'  [WARN] non-finite loss at epoch {ep} batch {bi}, '
                      f'skipping ({n_skipped} total)')
                # Any gradient accumulated for the current window is unusable.
                # GradScaler has NOT been unscale_()d yet, so no update() needed.
                opt.zero_grad(set_to_none=True)
                micro = 0
                bar.update(n=0, loss=last_loss)
                continue

            scaler.scale(loss).backward()
            micro += 1
            # Flush a partial window on the last batch so the remainder is not
            # silently dropped (10 batches with grad_accum=3 used to train on 9).
            if micro < grad_accum and bi != n_batches - 1:
                bar.update(n=0, loss=last_loss)
                continue
            micro = 0

            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                float(cfg.get('grad_clip', 1.0)))
            if not torch.isfinite(gn):
                n_skipped += 1
                print(f'  [WARN] non-finite grad norm at epoch {ep} batch {bi}, '
                      f'skipping ({n_skipped} total)')
                # GradScaler's per-optimizer state is UNSCALED after unscale_();
                # it MUST see update() before the next unscale_() or the next
                # window raises "unscale_() has already been called".
                scaler.update()
                opt.zero_grad(set_to_none=True)
                bar.update(n=1, loss=last_loss)
                continue
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            ema.update(model)
            step += 1
            bar.update(n=1, loss=last_loss)
            if step % log_int == 0:
                logs = {k: round(float(v), 6) for k, v in resp['logs'].items()}
                print(f'ep {ep:3d} step {step:5d} '
                      f'lr {sched.get_last_lr()[0]:.2e} {logs}', flush=True)
            if step >= total:
                stop = True
                break

        ep_dt = time.time() - ep_t0
        steps_this_ep = max(1, bar.n)
        bar.close(extra=f'loss={last_loss:.4f}')
        elapsed = time.time() - t0
        epochs_left = max(0, epochs - (ep + 1))
        eta = ep_dt * epochs_left
        print(f'  [ep {ep:3d}] {steps_this_ep} steps in {_fmt_hms(ep_dt)} '
              f'({ep_dt / steps_this_ep * 1000:.0f} ms/step)  '
              f'loss={last_loss:.4f}  elapsed {_fmt_hms(elapsed)}  '
              f'eta {_fmt_hms(eta)}', flush=True)

        if step == 0:
            raise SystemExit(
                'no optimizer step was taken in the first epoch -- the run '
                'produced no learning at all. Check grad_accum / batch count / '
                'non-finite losses.'
            )
        do_dtime = dtime_every > 0 and (ep % dtime_every == 0 or ep == epochs - 1)
        do_eval = (eval_every <= 1 or ep % eval_every == 0
                   or ep == epochs - 1 or stop)
        val = evaluate(n_batches=int(cfg.get('val_batches', 0)),
                       do_dtime=do_dtime) if do_eval else None
        if val:
            print(f'  [val ep {ep}] ' + ' '.join(
                f'{k}={v:.4f}' for k, v in val.items()
                if isinstance(v, float) and math.isfinite(v)))
            if 'dtime' in val:
                dd = val['dtime']
                print('    dtime |pred-source|: '
                      + ' '.join(f'{x:.4f}' for x in dd['displacement_from_source'])
                      + f"  monotone={dd['monotone']:.2f}"
                      + '   |pred-anchor|: '
                      + ' '.join(f'{x:.4f}' for x in dd['displacement_from_anchor']))
            score = val.get('change_corr_roi')
            if score is None or not math.isfinite(score):
                score = val.get('change_corr_full')
            if score is not None and math.isfinite(score) and score > best:
                best = score
                bad_epochs = 0
                save(dict(model=model.state_dict(), ema=ema.state_dict(),
                          cfg=cfg, val=val, step=step, epoch=ep,
                          val_on='ema', score=score), out_dir / 'best.pt')
                print(f'  * new best change_corr={score:.4f} -> {out_dir / "best.pt"}')
            else:
                bad_epochs += 1
                if patience > 0 and ep >= min_epochs and bad_epochs >= patience:
                    print(f'  [early stop] no val improvement for {bad_epochs} epochs '
                          f'(best={best:.4f})')
                    stop = True
        # Periodic resume checkpoint: a crash or a preemption otherwise loses
        # the whole run, and `last.pt` used to be written only at the very end.
        if save_every > 0 and (ep + 1) % save_every == 0 and not stop:
            save(dict(model=model.state_dict(), ema=ema.state_dict(), cfg=cfg,
                      step=step, epoch=ep, best=best, n_skipped=n_skipped),
                 out_dir / 'last.pt', keep_optim=True)
        if stop:
            break

    # last.pt is the *resume* checkpoint, so it must carry optimizer/scheduler/
    # EMA counter/RNG. Without them --resume silently restarted the LR schedule
    # and reset the EMA warmup.
    save(dict(model=model.state_dict(), ema=ema.state_dict(), cfg=cfg,
              step=step, epoch=ep, best=best, n_skipped=n_skipped),
         out_dir / 'last.pt', keep_optim=True)
    if not math.isfinite(best):
        print('[ERROR] never produced a finite validation score -- no best.pt written. '
              'Check the data / loss before trusting anything from this run.')
        return 1
    print(f'done in {(time.time() - t0) / 60:.1f} min, best val change_corr={best:.4f}'
          f' (skipped {n_skipped} non-finite steps)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

