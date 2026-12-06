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


def _as_flat(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    x = x.reshape(x.shape[0], -1)
    if mask is None:
        return x
    return x[mask.reshape(mask.shape[0], -1).bool()]


def mse(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    d = (pred - gt) ** 2
    if mask is None:
        return d.reshape(d.shape[0], -1).mean(1)
    m = mask.reshape(mask.shape[0], -1).bool()
    return (d.reshape(d.shape[0], -1) * m).sum(1) / m.sum(1).clamp_min(1)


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
    """Per-case Pearson r between predicted and true *change*. Identity -> 0."""
    p = (pred - anchor).reshape(pred.shape[0], -1)
    t = (gt - anchor).reshape(gt.shape[0], -1)
    if mask is not None:
        m = mask.reshape(mask.shape[0], -1).bool()
        out = []
        for i in range(p.shape[0]):
            pi, ti = p[i][m[i]], t[i][m[i]]
            if pi.numel() < 2:
                out.append(p.new_zeros(()))
                continue
            pc = pi - pi.mean()
            tc = ti - ti.mean()
            out.append((pc * tc).sum() / (pc.norm() * tc.norm() + eps))
        return torch.stack(out)
    pc = p - p.mean(1, keepdim=True)
    tc = t - t.mean(1, keepdim=True)
    return (pc * tc).sum(1) / (pc.norm(dim=1) * tc.norm(dim=1) + eps)


def win_rate(
    pred: torch.Tensor,
    gt: torch.Tensor,
    anchor: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction of cases beating the identity floor (copy the anchor)."""
    return (mse(pred, gt, mask) < mse(anchor, gt, mask)).float().mean()


def summarise(
    pred: torch.Tensor,
    gt: torch.Tensor,
    anchor: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> dict:
    return {
        'nrmse': nrmse(pred, gt, mask).mean().item(),
        'nrmse_anchor': nrmse(anchor, gt, mask).mean().item(),
        'mse': mse(pred, gt, mask).mean().item(),
        'mse_anchor': mse(anchor, gt, mask).mean().item(),
        'change_corr': change_correlation(pred, gt, anchor, mask).mean().item(),
        'win_rate': win_rate(pred, gt, anchor, mask).item(),
    }


@torch.no_grad()
def delta_t_response(
    predict_at,
    batch: dict,
    horizons: Sequence[float] = (4.0, 8.0, 16.0, 32.0),
) -> dict:
    """Move only the query time; measure how far the prediction moves.

    The reference is the **last observed scan** (i.e. the LCI anchor), so the
    reported number is literally "how much the model thinks this patient
    changes over the next ``h`` weeks".  A model that learned progression must
    produce a monotonically growing curve; the identity predictor is flat at 0.

    ``predict_at(batch, week)`` must return a prediction for an arbitrary query
    week (see ``ICCFlow.predict_at``).
    """
    hist = batch['history']
    v = hist.shape[1]
    valid = batch['vol_mask'][:, :v]
    last_idx = (valid.sum(1) - 1).clamp_min(0)
    anchor = hist[torch.arange(hist.shape[0], device=hist.device), last_idx]
    if anchor.shape[1] != hist.shape[2]:
        # history is (B,V,C,D,H,W) -> anchor (B,C,D,H,W)
        pass
    last_week = batch['last_week'].to(hist.dtype)

    disp = []
    for dh in horizons:
        b2 = dict(batch)
        b2['times'] = batch['times'].clone()
        b2['times'][:, -1] = last_week + float(dh)
        out = predict_at(b2)
        disp.append((out - anchor).abs().mean().item())

    inc = sum(1 for a, b in zip(disp, disp[1:]) if b >= a) / max(1, len(disp) - 1)
    return {'monotone': inc, 'displacement': disp, 'horizons': list(horizons)}
