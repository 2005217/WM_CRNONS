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


# ------------------------------------------------------- image-quality metrics
# Reimplemented to match WM_CRONOS's tools/audit_lumiere_npy.py::ssim3d and the
# ``psnr`` there (10*log10(1/mse), i.e. data_range = 1.0), so numbers are
# directly comparable with the CRONOS/BioFlow tables. The window is a separable
# Gaussian with sigma=1.5 / truncate=3.5 and **edge (replicate) padding**, which
# is what skimage's ``gaussian_weights=True`` does.

def _gauss_kernel1d(sigma: float = 1.5, truncate: float = 3.5) -> torch.Tensor:
    r = int(truncate * sigma + 0.5)
    x = torch.arange(-r, r + 1, dtype=torch.float64)
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    return (g / g.sum()).to(torch.float32)


def _sep_blur3d(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """(B,C,D,H,W) Gaussian blur, separable over D/H/W, replicate padding."""
    b, c = x.shape[:2]
    r = g.numel() // 2
    out = x
    for axis in (2, 3, 4):          # D, H, W
        shape = [1, 1, 1, 1, 1]
        shape[axis] = -1
        k = g.to(out.device, out.dtype).view(*shape).expand(c, 1, *shape[2:])
        # F.pad takes (W_l,W_r, H_l,H_r, D_l,D_r)
        pad = [0, 0, 0, 0, 0, 0]
        idx = {4: 0, 3: 2, 2: 4}[axis]
        pad[idx] = r
        pad[idx + 1] = r
        out = torch.nn.functional.conv3d(torch.nn.functional.pad(
            out, pad, mode='replicate'), k, groups=c)
    return out


def psnr(pred: torch.Tensor, gt: torch.Tensor,
         mask: torch.Tensor | None = None, data_range: float = 1.0) -> torch.Tensor:
    """Per-case PSNR in dB with ``data_range=1.0`` (WM_CRONOS convention)."""
    m = mse(pred, gt, mask)
    tiny = torch.full_like(m, 1e-12)
    return 10.0 * torch.log10((data_range ** 2) / torch.maximum(m, tiny))


def ssim3d(pred: torch.Tensor, gt: torch.Tensor,
           data_range: float = 1.0) -> torch.Tensor:
    """Per-case 3-D SSIM, global mean over voxels.

    **No mask parameter on purpose**: with a mask the "volume" becomes a 1-D
    vector of voxels and a spatial window is meaningless. Callers must pass the
    full volume; the ROI version is reported as NaN.
    """
    g = _gauss_kernel1d()
    x, y = pred.float(), gt.float()
    mu_x, mu_y = _sep_blur3d(x, g), _sep_blur3d(y, g)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sx = _sep_blur3d(x * x, g) - mu_x2
    sy = _sep_blur3d(y * y, g) - mu_y2
    sxy = _sep_blur3d(x * y, g) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    num = (2 * mu_xy + c1) * (2 * sxy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sx + sy + c2)
    return (num / den).reshape(x.shape[0], -1).mean(1)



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
    ps = psnr(pred, gt, mask)
    ps_a = psnr(anchor, gt, mask)
    # SSIM needs a 3-D window; on a masked (flattened) region it is not defined,
    # so the ROI call deliberately reports NaN and n=0 instead of a meaningless
    # number. This keeps the key present so callers do not need special cases.
    if mask is None:
        ss = ssim3d(pred, gt)
        ss_a = ssim3d(anchor, gt)
    else:
        ss = torch.full_like(mse_p, float('nan'))
        ss_a = torch.full_like(mse_a, float('nan'))
    return {
        'nrmse': nanmean(nrm_p),
        'nrmse_anchor': nanmean(nrm_a),
        'mse': nanmean(mse_p),
        'mse_anchor': nanmean(mse_a),
        'psnr': nanmean(ps),
        'psnr_anchor': nanmean(ps_a),
        'ssim': nanmean(ss),
        'ssim_anchor': nanmean(ss_a),
        'change_corr': nanmean(cc),
        'win_rate': float(wr.item()),
        # valid-case counts, used as aggregation weights
        'nrmse_n': int(torch.isfinite(nrm_p).sum().item()),
        'mse_n': int(torch.isfinite(mse_p).sum().item()),
        'psnr_n': int(torch.isfinite(ps).sum().item()),
        'ssim_n': int(torch.isfinite(ss).sum().item()),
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
