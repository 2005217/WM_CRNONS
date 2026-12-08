"""Non-generative baselines that every experiment must report.

Why these three
---------------
The whole point of ICC-WM is to beat the **identity floor**, i.e. copying the
last observed scan (LCI).  That floor is not a strawman: on LUMIERE the mean
absolute change between two visits is small compared with the anatomy, so LCI
scores well on any reconstruction metric.  A model that "beats" a weak baseline
proves nothing, so the evaluation always reports:

``lci``
    Copy the most recent observation.  The identity floor.  Any learned model
    must be compared against this and nothing else as the primary reference.
``mean``
    Average of all history visits.  On LUMIERE this one is surprisingly strong
    on change-correlation (measured 0.37 in our own audit), which is why it is
    reported next to the model: a 螖-Pearson of 0.39 like BioFlow's would be
    unremarkable without it.
``linear``
    Extrapolate the last inter-visit delta forward in time.  A deliberately
    naive "trend" baseline; on irregular sampling it is often *worse* than LCI
    (our audit measured negative change-correlation), which is a useful
    reminder that "more change" is not the same as "better change".

All three work in the same normalised intensity space as the model and return
``(B, C, D, H, W)`` tensors.
"""
from __future__ import annotations

import torch


def _valid(vol_mask: torch.Tensor) -> torch.Tensor:
    return vol_mask.bool()


def last_valid_index(vol_mask: torch.Tensor, n_hist: int | None = None) -> torch.Tensor:
    """Index (into the V axis) of the last real history slot, padding-agnostic.

    Returns ``-1`` for a row that has **no** valid slot.  Silently clamping to 0
    (the previous behaviour) would make ``baseline_lci`` / the evaluation anchor
    return a zero-filled padding volume and then report it as a real baseline.
    """
    valid = _valid(vol_mask)
    if n_hist is not None:
        valid = valid[:, :n_hist]
    b, v = valid.shape
    idx = torch.arange(v, device=valid.device).expand(b, v)
    return torch.where(valid, idx, torch.full_like(idx, -1)).max(dim=1).values


def _require_valid(last: torch.Tensor, vol_mask: torch.Tensor) -> None:
    if bool((last < 0).any()):
        bad = (last < 0).nonzero().flatten().tolist()
        raise ValueError(f'rows {bad} have no valid history slot; '
                         'vol_mask is all-False for them')


def _prev_valid_index(vol_mask: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """Index of the second-to-last real history slot (or ``last`` if none)."""
    valid = _valid(vol_mask)
    b, v = valid.shape[0], valid.shape[1]
    idx = torch.arange(v, device=valid.device).expand(b, v)
    below = idx < last.unsqueeze(1)
    cand = torch.where(valid & below, idx, torch.full_like(idx, -1)).max(dim=1).values
    return torch.where(cand >= 0, cand, last)


def baseline_lci(history: torch.Tensor, vol_mask: torch.Tensor) -> torch.Tensor:
    """Copy the last observed scan (the identity floor)."""
    v = history.shape[1]
    last = last_valid_index(vol_mask, v)
    _require_valid(last, vol_mask)
    return history[torch.arange(history.shape[0], device=history.device), last]


def baseline_mean(history: torch.Tensor, vol_mask: torch.Tensor) -> torch.Tensor:
    """Average of all observed history scans."""
    v = history.shape[1]
    valid = _valid(vol_mask)[:, :v]
    if bool((valid.sum(1) == 0).any()):
        bad = (valid.sum(1) == 0).nonzero().flatten().tolist()
        raise ValueError(f'rows {bad} have no valid history slot')
    w = valid.to(history.dtype)[:, :, None, None, None, None]
    return (history * w).sum(1) / w.sum(1).clamp_min(1.0)


def baseline_linear(history: torch.Tensor, times: torch.Tensor,
                    vol_mask: torch.Tensor, eps: float = 1e-6,
                    value_range: tuple[float, float] | None = None) -> torch.Tensor:
    """Extrapolate the last inter-visit delta to the query time.

        pred = I_last + (I_last - I_prev) * (t_target - t_last) / (t_last - t_prev)

    Falls back to LCI when only one visit is available (the coefficient is then
    undefined), so this baseline is never worse-defined than LCI.

    ``value_range``: optional ``(lo, hi)`` clamp.  **Default is no clamp** --
    the previous hardcoded ``clamp(0, 1)`` assumed intensities lived in [0,1],
    which is false for LUMIERE after ``filter_and_normalize`` (measured range
    is about ``[-0.38, 1.37]``).  Clipping there silently handicapped this
    baseline.  Pass an explicit range if you want the old behaviour.
    """
    b, v = history.shape[:2]
    ar = torch.arange(b, device=history.device)
    last = last_valid_index(vol_mask, v)
    prev = _prev_valid_index(vol_mask[:, :v], last)
    i_last = history[ar, last]
    i_prev = history[ar, prev]
    t_last = times[ar, last]
    t_prev = times[ar, prev]
    t_target = times[:, -1]

    dt = (t_last - t_prev)
    # Keep the sign: ``dt.clamp_min(eps)`` would turn a negative interval into
    # eps and blow the extrapolation factor up.  Guard on |dt| instead.
    usable = dt.abs() > eps
    safe_dt = torch.where(usable, dt, torch.full_like(dt, eps))
    coef = torch.where(usable, (t_target - t_last) / safe_dt, torch.zeros_like(dt))
    has_two = (prev != last).to(history.dtype)
    coef = (coef * has_two).view(b, 1, 1, 1, 1)
    out = i_last + (i_last - i_prev) * coef
    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
        if hi <= lo:
            raise ValueError(f'value_range must be (lo, hi) with hi > lo, got {value_range}')
        out = out.clamp(lo, hi)
    return out


BASELINES = {
    'lci': lambda hist, times, mask: baseline_lci(hist, mask),
    'mean': lambda hist, times, mask: baseline_mean(hist, mask),
    'linear': lambda hist, times, mask: baseline_linear(hist, times, mask),
}


def build_baseline(name: str, history: torch.Tensor, times: torch.Tensor,
                   vol_mask: torch.Tensor,
                   value_range: tuple[float, float] | None = None) -> torch.Tensor:
    if name not in BASELINES:
        raise ValueError(f'unknown baseline {name!r}; choose from {sorted(BASELINES)}')
    if name == 'linear':
        return baseline_linear(history, times, vol_mask, value_range=value_range)
    return BASELINES[name](history, times, vol_mask)

