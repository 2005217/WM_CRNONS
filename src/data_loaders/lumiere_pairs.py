"""Longitudinal pair dataset over the LUMIERE ``*.npy`` split files.

The upstream layout (``src/data_loaders/lumiere_loader.py`` in WM_CRONOS) is a
pickled list of patients, each ``{acq_index: (image(96,96,64), seg(96,96,64), week)}``.

Two deliberate departures from CRONOS' loader:

1. **No padding at the data level.**  CRONOS pads the visit list to
   ``min_context`` slots and then *repeats the last frame* into every padded
   slot, so 7 of 8 input channels are usually the same scan.  Here a sample is
   a variable-length list; padding happens only inside a minibatch, is marked by
   ``vol_mask`` and is masked out of attention (``-inf``), never filled with a
   copy of a real scan.
2. **Real acquisition times are kept, in weeks.**  They are not normalised by a
   magic constant; the network receives ``week / dt0`` as a *fractional RoPE
   position*, so irregular sampling is representable instead of being rounded to
   a grid slot.

Pair protocol
-------------
``protocol='all'`` builds every causal (history -> later visit) pair, which is
what the I2SB longitudinal paper does (1,229 subjects -> 8,499 pairs) and what
lifts LUMIERE from ~48 samples/epoch to several hundred.
``protocol='last'`` reproduces the classic one-pair-per-patient setting and is
kept for apples-to-apples comparison with CRONOS.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


# --------------------------------------------------------------------- loading
def load_split(path: str | Path) -> list[dict]:
    with open(path, 'rb') as f:
        patients = pickle.load(f)
    if not isinstance(patients, list):
        raise TypeError(f'{path}: expected a pickled list, got {type(patients)}')
    return patients


def patient_visits(patient: dict) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Sorted ``[(week, image, seg), ...]``."""
    rows = []
    for _, (img, seg, week) in patient.items():
        rows.append((int(week), np.asarray(img, dtype=np.float32), np.asarray(seg, dtype=np.float32)))
    rows.sort(key=lambda r: r[0])
    return rows


# ------------------------------------------------------------------ e(dt) table
def build_e_table(
    patients: Iterable[dict],
    *,
    bucket_weeks: float = 8.0,
    max_k: int | None = None,
    quantile: float = 0.5,
    roi_only: bool = True,
) -> dict[int, float]:
    """Median observed displacement magnitude per time-horizon bucket.

    ``e(dt)`` is what the identity hinge of the I2SB longitudinal paper needs:
    a horizon-dependent lower bound on how much the follow-up *should* differ
    from the nearest observation.  It is estimated from the training split
    only, in the same normalised intensity space the network sees.
    """
    buckets: dict[int, list[float]] = {}
    for p in patients:
        visits = patient_visits(p)
        if len(visits) < 2:
            continue
        weeks = np.array([v[0] for v in visits])
        imgs = [v[1] for v in visits]
        segs = [v[2] for v in visits]
        n = len(visits)
        for k in range(1, n):
            src = max(0, k - (max_k or k))
            for j in range(src, k):
                dt = float(weeks[k] - weeks[j])
                if dt <= 0:
                    continue
                d = np.abs(imgs[k] - imgs[j])
                if roi_only and segs[j].sum() > 0:
                    m = segs[j] > 0
                    if m.sum() > 0:
                        d = d[m]
                b = int(dt // bucket_weeks)
                buckets.setdefault(b, []).append(float(d.mean()))
    return {b: float(np.quantile(v, quantile)) for b, v in sorted(buckets.items())}


def lookup_e(e_table: dict[int, float], dt_weeks: float, bucket_weeks: float = 8.0) -> float:
    if not e_table:
        return 0.0
    b = int(max(0.0, dt_weeks) // bucket_weeks)
    keys = sorted(e_table)
    nearest = min(keys, key=lambda k: abs(k - b))
    return float(e_table[nearest])


# --------------------------------------------------------------------- dataset
@dataclass
class PairSample:
    history: torch.Tensor      # (V,1,D,H,W)
    times: torch.Tensor        # (V+1,) weeks, history then query
    target: torch.Tensor       # (1,D,H,W)
    seg: torch.Tensor          # (1,D,H,W)
    e_dt: float
    patient: int = -1
    target_week: int = 0
    last_week: int = 0


class LongitudinalPairs(Dataset):
    def __init__(
        self,
        patients: Sequence[dict],
        *,
        protocol: str = 'all',
        max_k: int | None = 6,
        min_history: int = 1,
        e_table: dict[int, float] | None = None,
        bucket_weeks: float = 8.0,
        hflip: bool = False,
        crop: int | None = None,
    ):
        self.patients = list(patients)
        self.protocol = protocol
        self.max_k = max_k
        self.min_history = max(1, int(min_history))
        self.e_table = e_table or {}
        self.bucket_weeks = bucket_weeks
        self.hflip = hflip
        self.crop = crop
        self.index: list[tuple[int, int, list[int]]] = []
        for pi, p in enumerate(self.patients):
            visits = patient_visits(p)
            n = len(visits)
            if n < self.min_history + 1:
                continue
            if protocol == 'last':
                targets = [n - 1]
            elif protocol == 'all':
                targets = list(range(self.min_history, n))
            else:
                raise ValueError(f'unknown protocol {protocol!r}')
            for k in targets:
                lo = max(0, k - (max_k or k))
                hist = list(range(lo, k))
                if len(hist) < self.min_history:
                    continue
                self.index.append((pi, k, hist))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        pi, k, hist_idx = self.index[i]
        visits = patient_visits(self.patients[pi])
        weeks = [v[0] for v in visits]

        hs = [visits[j][1][None] for j in hist_idx]           # each (1,D,H,W)
        history = torch.from_numpy(np.stack(hs, 0))           # (V,1,D,H,W)
        target = torch.from_numpy(visits[k][1][None])
        seg = torch.from_numpy(visits[k][2][None])
        times = torch.tensor([float(weeks[j]) for j in hist_idx] + [float(weeks[k])],
                             dtype=torch.float32)

        if self.hflip and torch.rand(()) < 0.5:
            history = history.flip(-1)
            target = target.flip(-1)
            seg = seg.flip(-1)

        dt = float(times[-1] - times[-2])
        return {
            'history': history,
            'times': times,
            'target': target,
            'seg': seg,
            'e_dt': lookup_e(self.e_table, dt, self.bucket_weeks),
            'patient': pi,
            'target_week': weeks[k],
            'last_week': weeks[hist_idx[-1]],
        }


# --------------------------------------------------------------------- collate
def collate(batch: Sequence[dict]) -> dict:
    """Right-pad history to the batch maximum; ``vol_mask`` marks real volumes."""
    b = len(batch)
    v = max(int(s['history'].shape[0]) for s in batch)
    shape = batch[0]['history'].shape[1:]
    history = torch.zeros(b, v, *shape)
    times = torch.zeros(b, v + 1)
    vol_mask = torch.zeros(b, v + 1, dtype=torch.bool)
    for i, s in enumerate(batch):
        vi = int(s['history'].shape[0])
        history[i, :vi] = s['history']
        times[i, :vi] = s['times'][:vi]
        times[i, vi:] = s['times'][-1]        # placeholder for padded slots
        vol_mask[i, :vi] = True
        vol_mask[i, vi] = True                # the state slot is always real
    return {
        'history': history,
        'times': times,
        'vol_mask': vol_mask,
        'target': torch.stack([s['target'] for s in batch], 0),
        'seg': torch.stack([s['seg'] for s in batch], 0),
        'e_dt': torch.tensor([s['e_dt'] for s in batch], dtype=torch.float32),
        'patient': [s['patient'] for s in batch],
        'target_week': torch.tensor([s['target_week'] for s in batch]),
        'last_week': torch.tensor([s['last_week'] for s in batch]),
    }
