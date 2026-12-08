"""ICC-Flow: in-context conditional flow matching for longitudinal 3D volumes.

Task
----
Given a variable-length history ``H = {(X_i, t_i)}`` of already acquired scans
and a query time ``t*``, produce a sample of ``X(t*)``.

Design in one paragraph
-----------------------
A *single* state is transported; the history never enters the source.  The
source is a patient-specific, target-relative weighted average of the observed
scans (BioFlow, NeurIPS 2026 WS, Eq. 4), optionally perturbed during training.
The history volumes are tokenised by the same conv stem as the state, and all
of them -- history *and* state -- are concatenated into **one token sequence**
that a DiT processes with global self-attention (in-context conditioning, as in
VideoCanvas / OminiControl).  Real acquisition times enter through a 4D RoPE
with fractional time positions, so irregular sampling needs no grid, no
padding-to-a-slot and no LOCF.  The loss is supervised on the state volume only.

Why the history does not become the source
------------------------------------------
CRONOS broadcasts the target across T context frames and averages T endpoint
predictions (a "star": T near-duplicate two-point transports).  Its own paper
says the broadcast exists to make ``X_1 - X_0`` shape-compatible.  The result is
that 7 of 8 channels are usually the same repeated frame, which teaches the
network that the cheapest solution is to copy the last scan.  Moving the
history into the *condition* removes that failure mode structurally: there is
exactly one transport, so there is nothing to average, and the source is a
smoothed trajectory point rather than a verbatim copy of one scan.

Identity collapse
-----------------
Removing the star is necessary but not sufficient: an MSE flow whose source is
close to the target still has a near-zero optimum.  The I2SB longitudinal paper
(MICCAI 2026 DGM4MICCAI) shows exactly this -- its bridge alone loses to the
identity floor on the hippocampus (win rate 0.38).  We therefore keep three
optional knobs that paper showed to matter:

* ``sigma_max``   -- stochastic interpolant ``sigma^2(t) = sigma_max^2 t(1-t)``
                     (zero at the endpoints, maximal at t=1/2);
* ``hinge_w``     -- one-sided ``max(0, e(dt) - ||x1_hat - anchor||)^2`` penalty
                     that only fires when the predicted displacement is too
                     small.  The anchor is the **last observed scan**, not the
                     weighted-mean source, so both sides of the inequality are
                     "change relative to what we last saw";
* ``seg_w``       -- dice auxiliary on the predicted follow-up; LUMIERE ships
                     necrosis / enhancing / edema labels at every visit, so
                     this is free supervision the original CRONOS never used.

Only the hinge is enabled in the first round of experiments (``hinge_w > 0``,
``seg_w = 0``): it is the cheapest of the three (one precomputed scalar table,
no extra network) and it targets exactly the measured symptom -- predictions
that are directionally right but too small.  ``seg_w`` stays implemented but
off, so enabling it later is a config change rather than a code change.

References: CRONOS (arXiv:2512.16577), BioFlow (NeurIPS 2026 WS), IMMFM
(AISTATS 2026), VideoCanvas (arXiv:2510.08555), I2SB identity shortcut
(MICCAI 2026 DGM4MICCAI), DiT (arXiv:2212.09748).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .fm_utils.dit3d import ICC3DDiT


# --------------------------------------------------------------------- source
def last_valid_index(valid: torch.Tensor) -> torch.Tensor:
    """Index of the last real slot per row; works for left- or right-padding.

    ``sum(mask) - 1`` is only correct when ``valid`` is left-packed (True...True
    False...False), which is what ``collate`` produces -- but test fixtures and
    any future loader may pad on the left.  Taking the max valid index is
    padding-agnostic and costs the same.
    """
    b, v = valid.shape
    idx = torch.arange(v, device=valid.device).expand(b, v)
    return torch.where(valid, idx, torch.full_like(idx, -1)).max(dim=1).values.clamp_min(0)


def build_source(
    history: torch.Tensor,
    times: torch.Tensor,
    vol_mask: torch.Tensor,
    *,
    mode: str = 'weighted',
    sigma_b: float = 0.5,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Patient-specific flow source.

    Parameters
    ----------
    history : (B, V, C, D, H, W) padded volumes, oldest first.
    times : (B, V+1) real weeks; the last entry is the query time.
    vol_mask : (B, V+1) bool, True = real volume.
    mode : ``weighted`` | ``last`` | ``mean`` | ``noise``

    ``weighted`` follows BioFlow Eq. (3)-(4)::

        d_tar  = max(eps, min_i |dt_i|)
        sigma  = sqrt(sigma_b * d_tar)
        a_i    = softmax(-|dt_i| / sigma)
        S_tar  = sum_i a_i X_i

    The bandwidth shrinks when some visit is close to the query, so the source
    collapses onto that visit; it widens when all visits are far away, so the
    source becomes a trajectory average.  Only distances enter the weights --
    the *signed* intervals reach the network through RoPE.
    """
    b, v = history.shape[:2]
    dt = times[:, :v] - times[:, v:v + 1]          # (B,V), negative = in the past
    adt = dt.abs()

    valid = vol_mask[:, :v].clone()
    # never weight a padded slot; if a row is all-padding fall back to slot 0
    has_any = valid.any(dim=1, keepdim=True)
    valid = torch.where(has_any, valid, torch.ones_like(valid))

    if mode == 'noise':
        return torch.randn_like(history[:, 0])

    if mode == 'last':
        # The most recent real history scan.  ``last_valid_index`` is
        # padding-agnostic (works for left- and right-padded masks); the old
        # ``v - 1 - flip().cumsum().argmax()`` expression returned the *oldest*
        # real scan and silently turned the "identity baseline" arm into an
        # "oldest-scan baseline".
        last = last_valid_index(valid)
        return history[torch.arange(b, device=history.device), last]

    if mode == 'mean':
        w = valid.float()
        return (history * w[:, :, None, None, None, None]).sum(1) / w.sum(1).clamp_min(1.0).view(b, 1, 1, 1, 1)

    if mode != 'weighted':
        raise ValueError(f'unknown source mode {mode!r}')

    d_tar = torch.where(valid, adt, adt.new_full(adt.shape, float('inf'))).amin(dim=1)
    d_tar = d_tar.clamp_min(eps)                                   # (B,)
    sigma = torch.sqrt(torch.as_tensor(sigma_b, dtype=dt.dtype, device=dt.device) * d_tar)

    logits = -adt / sigma[:, None]
    logits = logits.masked_fill(~valid, float('-inf'))
    a = torch.softmax(logits, dim=1)                               # (B,V)
    a = torch.nan_to_num(a, nan=1.0 / v)
    return (history * a[:, :, None, None, None, None]).sum(1)


# ----------------------------------------------------------------- seg helper
def last_observed(history: torch.Tensor, vol_mask: torch.Tensor) -> torch.Tensor:
    """(B, C, D, H, W) -- the most recent real history scan of each row.

    History is left-packed and padded on the right, so the last real slot is
    ``sum(mask) - 1``.  This is the LCI anchor: both the evaluation identity
    floor and the identity-hinge displacement are measured against it.
    """
    b, v = history.shape[:2]
    valid = vol_mask[:, :v].bool()
    last_idx = last_valid_index(valid)
    return history[torch.arange(b, device=history.device), last_idx]


class SegHead(nn.Module):
    """Tiny 3D segmentation head over the predicted follow-up (4 classes)."""

    def __init__(self, in_ch: int = 1, hidden: int = 16, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, hidden, 3, padding=1), nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv3d(hidden, hidden, 3, padding=1), nn.GroupNorm(4, hidden), nn.SiLU(),
            nn.Conv3d(hidden, n_classes, 1),
        )

    def forward(self, x):
        return self.net(x)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, n_classes: int = 4,
              eps: float = 1e-6) -> torch.Tensor:
    """Soft multi-class Dice on one-hot targets (target: (B,1,D,H,W) float labels)."""
    probs = logits.softmax(dim=1)
    tgt = target[:, 0].round().clamp(0, n_classes - 1).long()
    onehot = F.one_hot(tgt, n_classes).permute(0, 4, 1, 2, 3).to(probs.dtype)
    dims = (0, 2, 3, 4)
    num = 2 * (probs * onehot).sum(dims) + eps
    den = probs.sum(dims) + onehot.sum(dims) + eps
    return 1.0 - (num / den).mean()


# ---------------------------------------------------------------- the method
class ICCFlow(nn.Module):
    """In-context conditional flow matching around :class:`ICC3DDiT`."""

    def __init__(
        self,
        in_shape: Sequence[int] = (96, 96, 64),
        in_ch: int = 1,
        # --- backbone
        patch: int = 16,
        enc_channels: Sequence[int] = (32, 64, 128, 256),
        dec_channels: Sequence[int] = (128, 64, 32, 16),
        depth: int = 6,
        width: int = 384,
        heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        # --- time / flow
        dt0: float = 4.0,
        sigma_max: float = 0.0,
        sigma_schedule: str = 'i2sb',
        source_mode: str = 'weighted',
        source_sigma_b: float = 0.5,
        train_source_noise: float = 0.0,
        source_aug_prob: float = 0.0,
        # --- anti-identity
        hinge_w: float = 0.0,
        seg_w: float = 0.0,
        n_seg_classes: int = 4,
        # --- runtime
        n_infer_steps: int = 50,
        attn_layout: str = 'full',
        same_pos_bias: str = 'none',
    ):
        super().__init__()
        self.net = ICC3DDiT(
            in_shape=in_shape, in_ch=in_ch, patch=patch,
            enc_channels=enc_channels, dec_channels=dec_channels,
            depth=depth, width=width, heads=heads, mlp_ratio=mlp_ratio,
            dropout=dropout, drop_path=drop_path, dt0=dt0,
            attn_layout=attn_layout, same_pos_bias=same_pos_bias,
        )
        self.in_shape = tuple(in_shape)
        self.in_ch = in_ch
        self.sigma_max = float(sigma_max)
        self.sigma_schedule = sigma_schedule
        self.source_mode = source_mode
        self.source_sigma_b = float(source_sigma_b)
        self.train_source_noise = float(train_source_noise)
        self.source_aug_prob = float(source_aug_prob)
        self.hinge_w = float(hinge_w)
        self.seg_w = float(seg_w)
        self.n_infer_steps = int(n_infer_steps)
        self.seg_head = SegHead(in_ch, 16, n_seg_classes) if seg_w > 0 else None

    # ------------------------------------------------------------- utilities
    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters()
                   if p.requires_grad or not trainable_only)

    def sigma(self, tau: torch.Tensor) -> torch.Tensor:
        """Noise scale along the path (zero at both endpoints)."""
        if self.sigma_max <= 0:
            return torch.zeros_like(tau)
        if self.sigma_schedule == 'i2sb':
            return self.sigma_max * torch.sqrt((tau * (1.0 - tau)).clamp_min(0.0))
        if self.sigma_schedule == 'parabola':
            # 4*tau*(1-tau): same endpoints/midpoint as the I2SB schedule but
            # with a **bounded derivative**, which is what lets us regress the
            # exact velocity (see `dsigma_dtau`).
            return 4.0 * self.sigma_max * tau * (1.0 - tau)
        if self.sigma_schedule == 'constant':
            return torch.full_like(tau, self.sigma_max)
        raise ValueError(f'unknown sigma_schedule {self.sigma_schedule!r}')

    def dsigma_dtau(self, tau: torch.Tensor) -> torch.Tensor:
        """d sigma / d tau, or None when the schedule has no usable derivative.

        ``i2sb``'s sqrt(tau(1-tau)) has a vertical tangent at both endpoints
        (|sigma'| -> inf), so the exact interpolant velocity
        ``(x1 - x0) + sigma'(tau) * eps`` is numerically unusable there.  In
        that case we fall back to regressing the displacement ``x1 - x0``, which
        is exactly what the I2SB paper does.
        """
        if self.sigma_max <= 0:
            return None
        if self.sigma_schedule == 'parabola':
            return 4.0 * self.sigma_max * (1.0 - 2.0 * tau)
        return None

    def _source(self, history, times, vol_mask):
        return build_source(history, times, vol_mask,
                            mode=self.source_mode, sigma_b=self.source_sigma_b)

    # --------------------------------------------------------------- forward
    def forward(self, x_tau, history, times, tau, vol_mask=None):
        return self.net(x_tau, history, times, tau, vol_mask)

    # ---------------------------------------------------------- training step
    def training_step(self, batch: dict) -> dict:
        history = batch['history']            # (B,V,C,D,H,W)
        times = batch['times']                # (B,V+1) weeks
        vol_mask = batch['vol_mask']          # (B,V+1) bool
        target = batch['target']              # (B,C,D,H,W)
        b = target.shape[0]
        dev = target.device

        x0 = self._source(history, times, vol_mask)

        # BioFlow-style source augmentation: sometimes start from a real scan.
        # Must draw only among **valid** slots -- a uniform randint over [0,V)
        # can land on a zero-filled padding slot and turn the source into zeros.
        if self.source_aug_prob > 0:
            use_rand = torch.rand(b, device=dev) < self.source_aug_prob
            if use_rand.any():
                v = history.shape[1]
                valid = vol_mask[:, :v].bool()
                w = valid.float()
                # rows with no valid slot keep the fallback index
                fallback = last_valid_index(valid)
                safe_w = torch.where(w.sum(1, keepdim=True) > 0, w,
                                     torch.nn.functional.one_hot(fallback, v).float())
                idx = torch.multinomial(safe_w, 1).squeeze(1)
                pick = history[torch.arange(b, device=dev), idx]
                real = use_rand & (w.sum(1) > 0)
                x0 = torch.where(real.view(b, 1, 1, 1, 1), pick, x0)
        if self.train_source_noise > 0:
            x0 = x0 + torch.randn_like(x0) * self.train_source_noise

        x1 = target
        tau = torch.rand(b, device=dev)
        eps = torch.randn_like(x0)
        sig = self.sigma(tau)
        x_tau = (1.0 - tau.view(b, 1, 1, 1, 1)) * x0 + tau.view(b, 1, 1, 1, 1) * x1 \
            + sig.view(b, 1, 1, 1, 1) * eps

        # Exact interpolant velocity is d/dtau[(1-t)x0 + t*x1 + sigma(t)*eps]
        #                     = (x1 - x0) + sigma'(t) * eps.
        # When sigma has a bounded derivative (parabola schedule) we regress the
        # exact velocity; when it does not (i2sb's sqrt) we regress the
        # displacement x1-x0, which is the I2SB paper's own objective and is
        # consistent with the deterministic ODE used at inference only in the
        # sigma -> 0 limit.
        dsig = self.dsigma_dtau(tau)
        if dsig is None:
            u = x1 - x0
        else:
            u = (x1 - x0) + dsig.view(b, 1, 1, 1, 1) * eps

        v = self.forward(x_tau, history, times, tau, vol_mask)
        loss_cfm = F.mse_loss(v, u)

        logs = {'loss_cfm': loss_cfm.detach()}

        # single-step reconstruction used by the auxiliary heads
        x1_hat = x0 + v

        if self.hinge_w > 0 and 'e_dt' in batch:
            # Identity hinge (I2SB longitudinal, Step 4, loss 2):
            #
            #     max(0, e(dt) - ||z1_hat - z0||)^2
            #
            # One-sided: it only fires when the predicted displacement is
            # SMALLER than the horizon-expected one, so it pushes the model out
            # of the conservative "barely move" optimum without ever punishing
            # a *large* prediction.
            #
            # ``z0`` must be the **last observed scan**, not the weighted-mean
            # source.  The source is already a blurred trajectory average, so
            # ||pred - source|| systematically under-estimates the clinically
            # meaningful change, and ``e(dt)`` (estimated from real consecutive
            # pairs as |I_target - I_neighbour|) would no longer be on the same
            # scale.  Using the anchor keeps both sides of the inequality in
            # "change relative to what we last saw".
            anchor = last_observed(history, vol_mask)
            e_dt = batch['e_dt'].to(dev).view(b, 1, 1, 1, 1)
            disp = (x1_hat - anchor).abs().mean(dim=(1, 2, 3, 4), keepdim=True)
            hinge = (e_dt - disp).clamp_min(0.0).pow(2).mean()
            logs['loss_hinge'] = hinge.detach()
            logs['disp'] = disp.mean().detach()
            loss = loss_cfm + self.hinge_w * hinge
        else:
            loss = loss_cfm

        if self.seg_head is not None and 'seg' in batch:
            logits = self.seg_head(x1_hat)
            d = dice_loss(logits, batch['seg'].to(dev), self.seg_head.net[-1].out_channels)
            logs['loss_seg'] = d.detach()
            loss = loss + self.seg_w * d

        logs['loss'] = loss.detach()
        return {'loss': loss, 'logs': logs, 'x0': x0, 'x1_hat': x1_hat}

    # --------------------------------------------------------------- sampling
    @torch.no_grad()
    def predict(self, batch: dict, n_steps: int | None = None) -> torch.Tensor:
        """Euler integration from the patient-specific source to the query time."""
        n_steps = int(n_steps or self.n_infer_steps)
        history = batch['history']
        times = batch['times']
        vol_mask = batch.get('vol_mask')
        x = self._source(history, times, vol_mask)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tau = torch.full((x.shape[0],), i * dt, device=x.device, dtype=x.dtype)
            x = x + self.forward(x, history, times, tau, vol_mask) * dt
        return x

    # ---------------------------------------------------------------- dtime sweep
    @torch.no_grad()
    def predict_at(self, batch: dict, target_week: float | None = None,
                   n_steps: int | None = None) -> torch.Tensor:
        """Predict at an arbitrary query time (used by the Delta-t response test).

        Two call styles are supported, because both are convenient:
          * ``predict_at(batch)``                 -- use ``batch['times'][:, -1]``
          * ``predict_at(batch, 70.0)``           -- override the query week
        The second is sugar for rewriting the last column of ``times``, which is
        all the sweep does anyway.
        """
        if target_week is None:
            return self.predict(batch, n_steps)
        b2 = dict(batch)
        b2['times'] = batch['times'].clone()
        b2['times'][:, -1] = float(target_week)
        return self.predict(b2, n_steps)


def build_icc_flow(**kwargs) -> ICCFlow:
    return ICCFlow(**kwargs)
