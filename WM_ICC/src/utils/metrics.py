"""Evaluation metrics that survive the identity-collapse failure mode.

Why not plain NRMSE
-------------------
CRONOS' validation reports ``nrmse = sqrt(mse)`` (``validation_utils.py``), and
an identity predictor -- copy the last scan -- scores *well* on it, because the
mean change between two visits is small relative to the anatomy.  The I2SB
longitudinal paper states the same thing: image-quality metrics "rate such a
copy as excellent" and "low MSE correlates with identity collapse".

So selection and reporting use three measures that are **zero or trivial for
the identity predictor**:

``change_correlation``
    Pearson r between the predicted change ``pred - anchor`` and the true
    change ``gt - anchor``, computed **per case** inside a mask and then
    averaged.  The identity predictor gives exactly 0.
``win_rate``
    Fraction of cases where ``mse(pred, gt) < mse(anchor, gt)``.
``delta_t_response``
    Keep the history fixed and only move the query time forward; a model that
    learned progression must produce a monotonically growing displacement.
    The identity predictor is perfectly flat.
"""
from __future__ import annotations

from typing import Sequence

import torch


def mse(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Per-case MSE.  Cases with an empty mask return NaN, not 0.

    Returning 0 (the old behaviour of ``den.clamp_min(1)``) made an empty ROI
    look like a *perfect* prediction and silently pulled every masked average
    towards zero -- on LUMIERE that happens whenever a follow-up scan has no
    tumour/edema label left (complete response), so it was a live failure mode,
    not a corner case.
    """
    d = (pred - gt) ** 2
    if mask is None:
        return d.reshape(d.shape[0], -1).mean(1)
    m = mask.reshape(mask.shape[0], -1).bool()
    num = (d.reshape(d.shape[0], -1) * m).sum(1)
    den = m.sum(1)
    out = num / den.clamp_min(1)
    return torch.where(den > 0, out, torch.full_like(out, float('nan')))


def nrmse(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Same definition as WM_CRONOS: ``sqrt(mse)`` with no range normalisation."""
    return mse(pred, gt, mask).sqrt()


def change_correlation(
    pred: torch.Tensor,
    gt: torch.Tensor,
    anchor: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-case Pearson r between predicted and true *change*. Identity -> 0.

    Degenerate cases:
    * empty mask        -> NaN (excluded from averages; see ``nanmean``)
    * constant change   -> 0  (this is what makes the identity predictor score
                          exactly 0, which is the whole point of the metric)
    """
    p = (pred - anchor).reshape(pred.shape[0], -1)
    t = (gt - anchor).reshape(gt.shape[0], -1)
    nan = p.new_full((p.shape[0],), float('nan'))
    if mask is not None:
        m = mask.reshape(mask.shape[0], -1).bool()
        out = []
        for i in range(p.shape[0]):
            pi, ti = p[i][m[i]], t[i][m[i]]
            if pi.numel() < 2:
                out.append(nan[i])
                continue
            pc = pi - pi.mean()
            tc = ti - ti.mean()
            out.append((pc * tc).sum() / (pc.norm() * tc.norm() + eps))
        return torch.stack(out)
    pc = p - p.mean(1, keepdim=True)
    tc = t - t.mean(1, keepdim=True)
    return (pc * tc).sum(1) / (pc.norm(dim=1) * tc.norm(dim=1) + eps)


def nanmean(x: torch.Tensor) -> float:
    """Average that skips NaN/inf cases (empty ROIs, degenerate correlations)."""
    x = x.float()
    ok = torch.isfinite(x)
    if not ok.any():
        return float('nan')
    return float(x[ok].mean())


def win_rate(
    pred: torch.Tensor,
    gt: torch.Tensor,
    anchor: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction of cases that **strictly beat** the identity floor.

    Strict ``<`` on purpose: the identity predictor then scores exactly 0,
    which is the interpretable "never improves on itself" value.  Ties count as
    losses.  See ``docs/DESIGN.md`` for why this differs from a coin-flip 0.5.

    Cases whose metric is NaN (empty ROI) are **excluded** rather than counted
    as losses -- otherwise an all-empty-ROI batch reported win_rate 0 and
    dragged the average down.
    """
    mp, ma = mse(pred, gt, mask), mse(anchor, gt, mask)
    ok = torch.isfinite(mp) & torch.isfinite(ma)
    if not ok.any():
        return mp.new_tensor(float('nan'))
    return (mp[ok] < ma[ok]).float().mean()


def summarise(
    pred: torch.Tensor,
    gt: torch.Tensor,
    anchor: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> dict:
    """Per-batch summary.

    Every mean is accompanied by ``{metric}_n`` -- the number of cases that
    actually contributed.  Aggregating batches with ``sum(value*n)/sum(n)`` is
    then exactly the per-case mean even when a batch mixes NaN cases (empty ROI,
    degenerate correlation) with valid ones; weighting by the batch size alone
    would over-weight the batch that lost cases.
    """
    nrm_p = nrmse(pred, gt, mask)
    nrm_a = nrmse(anchor, gt, mask)
    mse_p = mse(pred, gt, mask)
    mse_a = mse(anchor, gt, mask)
    cc = change_correlation(pred, gt, anchor, mask)
    wr = win_rate(pred, gt, anchor, mask)
    return {
        'nrmse': nanmean(nrm_p),
        'nrmse_anchor': nanmean(nrm_a),
        'mse': nanmean(mse_p),
        'mse_anchor': nanmean(mse_a),
        'change_corr': nanmean(cc),
        'win_rate': float(wr.item()),
        # valid-case counts, used as aggregation weights
        'nrmse_n': int(torch.isfinite(nrm_p).sum().item()),
        'mse_n': int(torch.isfinite(mse_p).sum().item()),
        'change_corr_n': int(torch.isfinite(cc).sum().item()),
        # win_rate is a fraction, not a mean: its weight is the case count
        'win_rate_n': int(torch.isfinite(mse_p).sum().item()),
        'n_cases': int(pred.shape[0]),
    }

@torch.no_grad()
def delta_t_response(
    predict_fn,
    batch: dict,
    horizons: Sequence[float] = (4.0, 13.0, 26.0, 52.0, 104.0),
    source_fn=None,
) -> dict:
    """Fixed history, swept query time.

    Two curves are reported because they answer different questions:

    ``displacement_from_anchor`` -- ``|pred - last_observed|``.  What a clinician
    would ask ("how much did this patient change").  It also contains the
    **source drift**: the BioFlow-style weighted source depends on the query
    time, so even a zero-velocity model produces a non-flat curve here.

    ``displacement_from_source`` -- ``|pred - source(h)|``.  Isolates the motion
    the network itself adds; a ``v = 0`` model gives exactly 0 at every horizon.
    ``monotone`` is computed on this curve, so "learned to extrapolate" is not
    confused with "the source moved".

    ``predict_fn(batch)`` must return a prediction for the query week stored in
    ``batch['times'][:, -1]``.  ``source_fn(batch)`` is optional; when omitted
    only the anchor curve is produced.
    """
    hist = batch['history']
    dev = hist.device
    v = hist.shape[1]
    ar = torch.arange(hist.shape[0], device=dev)
    idx = last_valid_index_metric(batch['vol_mask'][:, :v])
    anchor = hist[ar, idx]
    last_week = batch['times'][ar, idx]

    from_anchor, from_source, drift = [], [], []
    for h in horizons:
        b2 = dict(batch)
        b2['times'] = batch['times'].clone()
        b2['times'][:, -1] = last_week + float(h)
        pred = predict_fn(b2)
        from_anchor.append(float((pred - anchor).abs().mean().item()))
        if source_fn is not None:
            src = source_fn(b2)
            from_source.append(float((pred - src).abs().mean().item()))
            drift.append(float((src - anchor).abs().mean().item()))

    out = {'horizons': list(horizons),
           'displacement_from_anchor': from_anchor}
    if source_fn is not None:
        tol = 1e-8
        mono = sum(1 for a, b in zip(from_source, from_source[1:]) if b > a + tol) \
            / max(1, len(from_source) - 1)
        out.update(displacement_from_source=from_source, source_drift=drift,
                   monotone=mono)
    return out


def last_valid_index_metric(vol_mask: torch.Tensor) -> torch.Tensor:
    """Local copy so metrics has no import cycle with baselines/icc_flow."""
    valid = vol_mask.bool()
    b, v = valid.shape
    idx = torch.arange(v, device=valid.device).expand(b, v)
    return torch.where(valid, idx, torch.full_like(idx, -1)).max(dim=1).values.clamp_min(0)
