"""Evaluate a trained ICC-WM checkpoint against the identity floor and baselines.

Reports, for the model and for every baseline:

* per-ROI and whole-volume ``nrmse`` (and the anchor's own ``nrmse``),
* ``change_correlation`` -- the primary metric; an identity predictor scores 0,
* ``win_rate`` -- fraction of cases strictly beating LCI,
* ``Delta-tau response`` for the model (fixed history, query time swept forward;
  the identity predictor is perfectly flat).

Usage
-----
    export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
    python src/eval.py --config configs/lumiere.yaml --ckpt checkpoints/run/best.pt \\
        --split tst --out eval/tst

Outputs ``summary.json``, ``per_case.csv`` and a printed markdown table.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loaders.lumiere_pairs import (LongitudinalPairs, build_e_table, collate,
                                        load_split)
from methods.icc_flow import ICCFlow
from utils import metrics as M
from utils.baselines import BASELINES, build_baseline, last_valid_index


# --------------------------------------------------------------------- model
def load_checkpoint(path: str, cfg: dict, device: torch.device, which: str = 'ema'):
    """Instantiate ``ICCFlow`` from the checkpoint config and load weights.

    ``which='ema'`` restores the EMA shadow (what validation selected on);
    ``which='model'`` restores the raw training weights.
    """
    ck = torch.load(path, map_location='cpu', weights_only=True)
    ck_cfg = ck.get('cfg', cfg)
    model = build_model(ck_cfg).to(device)
    state = ck.get(which) or ck.get('model')
    if state is None:
        raise KeyError(f'{path}: no {which!r} and no "model" weights')
    model.load_state_dict(state)
    model.eval()
    return model, ck


def build_model(cfg: dict) -> ICCFlow:
    return ICCFlow(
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


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model: ICCFlow, loader: DataLoader, device: torch.device,
             n_steps: int, baselines: tuple[str, ...] = tuple(BASELINES),
             value_range: tuple[float, float] | None = None,
             image_dir=None, max_save: int = 8):
    """Return ``(summary, per_case_rows)``.

    ``value_range`` is forwarded to the ``linear`` baseline only (see
    ``utils.baselines.baseline_linear``).  ``None`` = no clamp, which is right
    for LUMIERE: its normalised intensities span about ``[-0.38, 1.37]``, not
    ``[0, 1]`` -- a hardcoded clamp there would silently handicap the baseline.

    ``image_dir`` (a Path) turns on the per-case PNG montage dump (see
    ``save_case_montage``); ``max_save`` caps how many cases are written.
    """
    keys = None
    acc: dict[str, list] = {}
    rows: list[dict] = []
    n_cases = 0
    n_empty_roi = 0
    n_saved = 0
    if image_dir is not None:
        from pathlib import Path as _P
        _P(image_dir).mkdir(parents=True, exist_ok=True)

    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        hist = batch['history']
        times = batch['times']
        mask = batch['vol_mask']
        gt = batch['target']
        seg = batch['seg']
        b, v = hist.shape[:2]

        ar = torch.arange(b, device=device)
        anchor = hist[ar, last_valid_index(mask[:, :v])]
        t_last = times[ar, last_valid_index(mask[:, :v])]
        dt = (times[:, -1] - t_last)

        preds = {'model': model.predict(batch, n_steps=n_steps)}
        for name in baselines:
            if name == 'linear':
                preds[name] = build_baseline('linear', hist, times, mask,
                                             value_range=value_range)
            else:
                preds[name] = BASELINES[name](hist, times, mask)
        # ``source`` = 模型自己的起点（v≡0，即只做 interval-weighted 平均）。
        # 这是**必须报的参考线**：整数编码器的末层零初始化让 v≡0，所以
        # 训练第 0 步的模型输出就等于 source。如果模型的 change_corr 与它
        # 相同，说明"涨的那点分"全来自 source，不是学出来的。
        preds['source'] = model._source(hist, times, mask)

        roi = seg > 0
        has_roi = roi.reshape(b, -1).any(1)
        n_cases += b
        n_empty_roi += int((~has_roi).sum().item())
        n_roi = int(has_roi.sum().item())

        for name, pred in preds.items():
            full = M.summarise(pred, gt, anchor)
            roi_m = M.summarise(pred, gt, anchor, mask=roi)
            if keys is None:
                keys = [k for k in full if not k.endswith('_n') and k != 'n_cases']
            # weight by valid cases, not by batch size (batches can mix NaN cases)
            for kk in keys:
                acc.setdefault(f'{kk}_{name}_full', []).append(
                    (full[kk], full.get(f'{kk}_n', b)))
                acc.setdefault(f'{kk}_{name}_roi', []).append(
                    (roi_m[kk], roi_m.get(f'{kk}_n', n_roi)))

        # per-case rows (model + each baseline)
        for i in range(b):
            row = {
                'patient': int(batch['patient'][i]),
                'target_week': int(batch['target_week'][i]),
                'last_week': int(t_last[i].item()),
                'dt': float(dt[i].item()),
                'has_roi': int(has_roi[i].item()),
            }
            for name, pred in preds.items():
                mse_full = float(M.mse(pred[i:i + 1], gt[i:i + 1]).item())
                mse_anc = float(M.mse(anchor[i:i + 1], gt[i:i + 1]).item())
                cc_full = float(M.change_correlation(pred[i:i + 1], gt[i:i + 1],
                                                     anchor[i:i + 1]).item())
                row[f'{name}_nrmse'] = math.sqrt(max(mse_full, 0.0))
                row[f'{name}_nrmse_anchor'] = math.sqrt(max(mse_anc, 0.0))
                row[f'{name}_change_corr'] = cc_full if math.isfinite(cc_full) else float('nan')
                if has_roi[i]:
                    mse_roi = float(M.mse(pred[i:i + 1], gt[i:i + 1],
                                          mask=roi[i:i + 1]).item())
                    cc_roi = float(M.change_correlation(pred[i:i + 1], gt[i:i + 1],
                                                        anchor[i:i + 1],
                                                        mask=roi[i:i + 1]).item())
                    row[f'{name}_nrmse_roi'] = math.sqrt(max(mse_roi, 0.0))
                    row[f'{name}_change_corr_roi'] = (cc_roi if math.isfinite(cc_roi)
                                                      else float('nan'))
                else:
                    row[f'{name}_nrmse_roi'] = float('nan')
                    row[f'{name}_change_corr_roi'] = float('nan')
            rows.append(row)

        # ---- optional image dump: one montage PNG per case
        if image_dir is not None and n_saved < max_save:
            for i in range(b):
                if n_saved >= max_save:
                    break
                tag = (f'p{int(batch["patient"][i]):03d}'
                       f'_w{int(batch["target_week"][i]):03d}'
                       f'_dt{int(dt[i].item()):03d}')
                try:
                    save_case_montage(image_dir, tag,
                                      preds['model'][i:i + 1], gt[i:i + 1],
                                      preds['source'][i:i + 1],
                                      anchor[i:i + 1], roi[i:i + 1])
                    n_saved += 1
                except Exception as exc:  # noqa: BLE001 - 不要因为存图失败毁掉评估
                    if n_saved == 0:
                        print(f'[WARN] 存 PNG 失败: {type(exc).__name__}: {exc}')
                    n_saved += 1

    def nanavg(pairs):
        num, den = 0.0, 0
        for val, cnt in pairs:
            if isinstance(val, float) and math.isfinite(val) and cnt > 0:
                num += val * cnt
                den += cnt
        return num / den if den else float('nan')

    summary = {k: nanavg(vv) for k, vv in acc.items()}
    summary['n_cases'] = float(n_cases)
    summary['n_empty_roi'] = float(n_empty_roi)
    # params / model shape: lets scripts/compare_arms.py print the size column
    net = getattr(model, 'net', model)
    summary['params'] = int(model.num_parameters(trainable_only=False))
    summary['width'] = int(getattr(net, 'dim', 0))
    summary['patch'] = int(getattr(net, 'patch', 0))
    summary['tokens_per_vol'] = int(getattr(net, 'n_tokens', 0))
    blocks = list(getattr(net, 'blocks', []))
    summary['depth'] = len(blocks)
    layout = str(getattr(net, 'attn_layout', 'full'))
    summary['attn_layout'] = layout
    summary['same_pos_bias'] = str(getattr(net, 'same_pos_bias_mode', 'none'))
    if getattr(net, 'same_pos_bias', None) is not None:
        summary['same_pos_bias_params'] = int(net.same_pos_bias.numel())
    if blocks:
        # 'full' -> DiTBlock.attn ; 'factored' (design B) -> attn_s / attn_t
        attn = getattr(blocks[0], 'attn', None) or getattr(blocks[0], 'attn_s', None)
        summary['heads'] = int(getattr(attn, 'heads', 0)) if attn is not None else 0
    return summary, rows


def delta_t_sweep(model: ICCFlow, loader: DataLoader, device: torch.device,
                  n_steps: int, horizons: tuple[float, ...] = (4, 13, 26, 52, 104),
                  max_batches: int = 0) -> dict:
    """Fixed history, swept query time -- delegates to ``metrics.delta_t_response``.

    Kept as a thin wrapper so train.py and eval.py report the *same* two curves
    (``displacement_from_source`` / ``displacement_from_anchor``) instead of two
    different metrics under the same name.
    """
    if max_batches and max_batches > 0:
        batches = [b for i, b in enumerate(loader) if i < max_batches]
    else:
        batches = list(loader)
    merged = {'horizons': list(horizons),
              'displacement_from_source': [], 'displacement_from_anchor': [],
              'source_drift': [], 'monotone': None, 'n_batches': len(batches)}
    monos = []
    for batch in batches:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        r = M.delta_t_response(
            lambda b: model.predict(b, n_steps=n_steps), batch, horizons,
            source_fn=lambda b: model._source(b['history'], b['times'], b['vol_mask']),
        )
        for key in ('displacement_from_source', 'displacement_from_anchor',
                    'source_drift'):
            merged[key].append(r[key])
        monos.append(r['monotone'])
    if not batches:
        return merged
    for key in ('displacement_from_source', 'displacement_from_anchor', 'source_drift'):
        arr = torch.tensor(merged[key], dtype=torch.float64).mean(0).tolist()
        merged[key] = arr
    merged['monotone'] = sum(monos) / len(monos)
    return merged


def markdown_table(summary: dict, names: tuple[str, ...]) -> str:
    head = ('| method | nrmse(full) | nrmse(ROI) | psnr(full) | ssim(full) | '
            'change_corr(full) | change_corr(ROI) | win_rate |')
    sep = '|---|---|---|---|---|---|---|---|'
    lines = [head, sep]
    for name in names:
        def g(k):
            val = summary.get(f'{k}_{name}_full', float('nan'))
            return 'n/a' if not (isinstance(val, float) and math.isfinite(val)) else f'{val:.4f}'
        def gr(k):
            val = summary.get(f'{k}_{name}_roi', float('nan'))
            return 'n/a' if not (isinstance(val, float) and math.isfinite(val)) else f'{val:.4f}'
        wr = summary.get(f'win_rate_{name}_full', float('nan'))
        wr_s = 'n/a' if not (isinstance(wr, float) and math.isfinite(wr)) else f'{wr:.3f}'
        lines.append(f'| {name} | {g("nrmse")} | {gr("nrmse")} | {g("psnr")} | '
                     f'{g("ssim")} | {g("change_corr")} | {gr("change_corr")} | {wr_s} |')
    return '\n'.join(lines)


# ------------------------------------------------------------------ image dump
def _png_gray(path, arr) -> None:
    """Write an 8-bit grayscale PNG with no third-party dependency.

    ``arr`` is a uint8 (H, W) array. PNG needs zlib (stdlib) and a CRC per
    chunk; both are trivial, and this avoids requiring matplotlib/PIL on the
    server just to look at a prediction.
    """
    import struct
    import zlib
    h, w = arr.shape
    raw = b''.join(b'\x00' + arr[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack('>I', len(data)) + tag + data
                + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b'\x89PNG\r\n\x1a\n'
           + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(raw, 6))
           + chunk(b'IEND', b''))
    with open(path, 'wb') as f:
        f.write(png)


def _u8(x, lo: float, hi: float):
    """Normalise to 0..255 uint8 using a fixed (lo, hi) window."""
    import numpy as np
    y = (np.asarray(x, dtype=np.float32) - lo) / max(float(hi - lo), 1e-6)
    return (np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)


def _upsample2(a):
    """Nearest 2x upsample so a 96x64 slice is legible without matplotlib."""
    import numpy as np
    return np.repeat(np.repeat(np.asarray(a), 2, axis=0), 2, axis=1)


# 5x7 bitmap font, only the glyphs needed for the montage labels. Kept inline so
# the image dump never depends on matplotlib/PIL being installed on the server.
_FONT = {
    'A': ('.###.', '#...#', '#...#', '#####', '#...#', '#...#', '#...#'),
    'C': ('.###.', '#...#', '#....', '#....', '#....', '#...#', '.###.'),
    'D': ('####.', '#...#', '#...#', '#...#', '#...#', '#...#', '####.'),
    'E': ('#####', '#....', '#....', '####.', '#....', '#....', '#####'),
    'F': ('#####', '#....', '#....', '####.', '#....', '#....', '#....'),
    'G': ('.###.', '#...#', '#....', '#.###', '#...#', '#...#', '.###.'),
    'I': ('#####', '..#..', '..#..', '..#..', '..#..', '..#..', '#####'),
    'O': ('.###.', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'),
    'P': ('####.', '#...#', '#...#', '####.', '#....', '#....', '#....'),
    'R': ('####.', '#...#', '#...#', '####.', '#.#..', '#..#.', '#...#'),
    'S': ('.####', '#....', '#....', '.###.', '....#', '....#', '####.'),
    'T': ('#####', '..#..', '..#..', '..#..', '..#..', '..#..', '..#..'),
    'U': ('#...#', '#...#', '#...#', '#...#', '#...#', '#...#', '.###.'),
    ' ': ('.....', '.....', '.....', '.....', '.....', '.....', '.....'),
}


def _stamp_text(img, text: str, x: int, y: int, scale: int = 2) -> None:
    """Draw ``text`` into a uint8 (H,W) array in place, black box + white glyphs."""
    import numpy as np
    w = len(text) * 6 * scale
    h = 7 * scale
    img[y:y + h + 2 * scale, x:x + w + 2 * scale] = 0
    for ci, ch in enumerate(text.upper()):
        glyph = _FONT.get(ch, _FONT[' '])
        gx = x + scale + ci * 6 * scale
        for ry, rowstr in enumerate(glyph):
            for rx, bit in enumerate(rowstr):
                if bit == '#':
                    img[y + scale + ry * scale: y + scale + (ry + 1) * scale,
                        gx + rx * scale: gx + (rx + 1) * scale] = 255


def save_case_montage(out_dir, tag: str, pred, gt, src, anchor, roi, n_slices: int = 5):
    """One PNG per case: rows = [target, source, prediction, |pred-target|],
    columns = ``n_slices`` axial slices through the tumour (or evenly spaced).

    Intensity window is fixed from the **target** percentiles and reused for
    every panel, so panels are directly comparable. Each row is labelled with a
    built-in bitmap font (no matplotlib/PIL needed).
    """
    import numpy as np

    def v(t):
        a = t.detach().float().cpu().numpy()
        return a[0, 0] if a.ndim == 5 else a

    g, p, s, an = v(gt), v(pred), v(src), v(anchor)
    r = v(roi) > 0 if roi is not None else None
    lo, hi = float(np.percentile(g, 1)), float(np.percentile(g, 99))
    diff = np.abs(p - g)
    dhi = float(np.percentile(diff, 99.5)) or 1e-6

    d = g.shape[0]
    if r is not None and r.any():
        idx = np.where(r.any(axis=(1, 2)))[0]
        sl = np.linspace(int(idx.min()), int(idx.max()), n_slices).round().astype(int)
    else:
        sl = np.linspace(d * 0.2, d * 0.8, n_slices).round().astype(int)

    panels = (('TARGET', g, (lo, hi)), ('SOURCE', s, (lo, hi)),
              ('PRED', p, (lo, hi)), ('DIFF', diff, (0.0, dhi)))
    rows = []
    for name, vol, win in panels:
        row = np.concatenate([_upsample2(_u8(vol[i], *win)) for i in sl], axis=1)
        _stamp_text(row, name, 4, 4, scale=2)
        rows.append(row)
    montage = np.concatenate(rows, axis=0)
    _png_gray(out_dir / f'{tag}.png', montage)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--ckpt', default=None,
                    help='checkpoint .pt; default = <save_dir>/best.pt')
    ap.add_argument('--split', default='tst', choices=['trn', 'val', 'tst'])
    ap.add_argument('--which', default='ema', choices=['ema', 'model'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--n-steps', type=int, default=None)
    ap.add_argument('--limit-batches', type=int, default=0,
                    help='0 = all (default). Useful for a quick sanity run.')
    ap.add_argument('--dtime-batches', type=int, default=0,
                    help='batches used by the Delta-tau sweep; 0 = all')
    ap.add_argument('--value-range', type=float, nargs=2, default=None,
                    metavar=('LO', 'HI'),
                    help='clamp the LINEAR baseline to [LO,HI]. Default: no '
                         'clamp, which is right for LUMIERE (its intensities '
                         'are not in [0,1]).')
    ap.add_argument('--save-images', default=None, metavar='DIR',
                    help='dump one PNG montage per case into DIR '
                         '(rows: target / source / prediction / |pred-target|). '
                         'No extra dependency needed.')
    ap.add_argument('--max-save', type=int, default=8,
                    help='how many cases to dump when --save-images is on')
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing --out directory')
    args = ap.parse_args(argv)

    import yaml
    cfg = yaml.safe_load(open(args.config, encoding='utf-8'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = args.ckpt or str(Path(cfg.get('save_dir', 'checkpoints/lumiere_icc')) / 'best.pt')
    model, ck = load_checkpoint(ckpt, cfg, device, which=args.which)
    print(f'checkpoint : {ckpt}  (step={ck.get("step")}, '
          f'val={ck.get("val", {}).get("change_corr_roi")})')
    print(f'weights    : {args.which}   device: {device}')

    root = Path(os.environ.get('DATASET_LOCATION', cfg.get('dataset_location', 'data')))
    pats = load_split(root / f'{args.split}_lumiere.npy')
    e_table = build_e_table(pats, bucket_weeks=float(cfg.get('bucket_weeks', 8.0)),
                            max_k=cfg.get('max_k', 6))
    ds = LongitudinalPairs(pats, protocol=str(cfg.get('protocol', 'all')),
                           max_k=cfg.get('max_k', 6), e_table=e_table,
                           bucket_weeks=float(cfg.get('bucket_weeks', 8.0)))
    if len(ds) == 0:
        raise SystemExit(f'{args.split} split produced no pairs')
    bs = int(args.batch_size or cfg.get('batch_size', 2))
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate, num_workers=0)
    print(f'split      : {args.split}  patients={len(pats)}  pairs={len(ds)}  bs={bs}')

    n_steps = int(args.n_steps or cfg.get('n_infer_steps', 50))
    # 基线集合可由 config 裁剪。三个的角色不同，别只看一个：
    #   lci    = 恒等地板（change_corr 恒为 0），必须超越
    #   mean   = 历史均值；LUMIERE 上 Δ-Pearson 已有 ~0.37，是真正的竞争对手
    #   linear = 最后两次外推；Δ-Pearson ~-0.23，**负对照**（排除"任务只是
    #            外推"这个质疑）
    want = cfg.get('baselines')
    if want is None:
        baselines = tuple(BASELINES)
    else:
        baselines = tuple(str(b) for b in want)
        unknown = [b for b in baselines if b not in BASELINES]
        if unknown:
            raise SystemExit(f'config baselines: unknown {unknown}; '
                             f'choose from {sorted(BASELINES)}')
        if not baselines:
            raise SystemExit('config baselines: 至少保留一个基线（建议 lci）')
    # Optional clamp for the ``linear`` baseline only.  ``null`` in the config
    # means "no clamp", which is correct here: LUMIERE intensities are not in
    # [0, 1] (measured about [-0.38, 1.37]).
    vr = args.value_range if args.value_range else cfg.get('value_range')
    if vr is not None:
        vr = (float(vr[0]), float(vr[1]))
    print(f'value_range: {vr if vr is not None else "(no clamp on linear)"}')
    if args.limit_batches:
        # cheap smoke path: wrap the loader
        def _iter():
            for i, batch in enumerate(dl):
                if i >= args.limit_batches:
                    break
                yield batch
        dl_eval = _iter()
    else:
        dl_eval = dl

    summary, rows = evaluate(model, dl_eval, device, n_steps, baselines,
                             value_range=vr,
                             image_dir=(Path(args.save_images)
                                        if args.save_images else None),
                             max_save=int(args.max_save))
    dt = delta_t_sweep(model, dl, device, n_steps,
                       max_batches=int(args.dtime_batches))

    # 'source' 是模型自己的起点，和基线并列显示
    names = ('model',) + baselines + ('source',)
    # Default output goes *under* the checkpoint name so evaluating a second
    # model on the same split cannot silently overwrite the first one's results.
    if args.out:
        out_dir = Path(args.out)
    else:
        stem = Path(ckpt).parent.name or 'run'
        out_dir = Path('eval') / args.split / f'{stem}_step{ck.get("step", "?")}'
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        raise SystemExit(f'{out_dir} already exists; pass --out or --force to overwrite')
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump({'checkpoint': ckpt, 'which': args.which, 'split': args.split,
                   'n_steps': n_steps, 'summary': summary, 'dtime': dt},
                  f, ensure_ascii=False, indent=2)
    if rows:
        with open(out_dir / 'per_case.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print()
    print(markdown_table(summary, names))
    print()
    print(f'empty-ROI cases: {int(summary["n_empty_roi"])}/{int(summary["n_cases"])}')
    print('Delta-tau response (model, fixed history, query time swept):')
    print(f'  horizons            : {dt["horizons"]}')
    print('  |pred - source(h)|  : '
          + ' '.join(f'{d:.4f}' for d in dt['displacement_from_source'])
          + f"   monotone={dt['monotone']:.2f}")
    print('  |pred - last_obs|   : '
          + ' '.join(f'{d:.4f}' for d in dt['displacement_from_anchor']))
    print('  source drift        : '
          + ' '.join(f'{d:.4f}' for d in dt['source_drift'])
          + '   <- nonzero even for a v=0 model')
    print(f'\n-> {out_dir / "summary.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
