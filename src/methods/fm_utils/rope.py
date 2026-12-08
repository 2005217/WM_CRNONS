"""4D rotary position embedding with fractional (float) positions.

Why 4 axes
----------
A token in ICC-WM is identified by ``(t, d, h, w)``:

* ``t`` -- the **real acquisition time** of the volume the token came from,
  expressed in weeks divided by ``dt0`` (the time unit).  This is a *float*:
  a visit at week 13 with ``dt0 = 4`` sits at position ``3.25``.  Keeping the
  fraction is exactly VideoCanvas's "Temporal RoPE Interpolation"
  (arXiv:2510.08555, ``pos_t = t_i / N``): the rotation angle is a continuous
  function of the position, so nothing has to be rounded to a grid slot.
* ``d, h, w`` -- integer indices of the token on the 3D patch grid.

Rotary embeddings multiply queries/keys by ``exp(i * pos * freq)`` so that
``<q_i, k_j>`` depends on the position **difference** only.  Two consequences
that matter for us:

1. **Irregular sampling is free.**  A 13-week and a 13.5-week visit get
   different angles; the attention logit between them depends on ``0.5``.
   No interpolation-to-a-grid, no padding, no slot bookkeeping.
2. **Relative time difference enters the attention directly**, instead of
   being squeezed into a global conditioning vector (which is what CRONOS
   does with ``week / 255`` -> a sinusoid that is almost constant).

Design choices
--------------
* ``head_dim`` is split into ``len(axes)`` equal chunks.  With ``head_dim=64``
  and 4 axes each chunk is 16 dims = 8 frequency pairs.  (DiT keeps
  ``head_dim=64`` across all sizes; Wan splits ``t/h/w`` as
  ``2*(head_dim//6)`` each -- our equal split is the 4-axis analogue.)
* Rotation uses the **half-chunk** convention (``rotate_half``), matching
  ``diffusers``' ``apply_rotary_emb(use_real=True, use_real_unbind_dim=-1)``.
* Positions are passed as a ``[N, 4]`` float tensor, so the same code works
  for integer spatial indices and fractional time indices.

Reference: Su et al. "RoFormer" (arXiv:2104.09864); RoPE use in diffusion
transformers follows DiT (arXiv:2212.09748) and Wan
(``diffusers.models.transformers.transformer_wan.WanRotaryPosEmbed``).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn


def rope_frequencies(dim: int, theta: float = 10000.0, dtype=torch.float32) -> torch.Tensor:
    """Standard inverse frequencies for a chunk of ``dim`` (even) channels."""
    if dim % 2:
        raise ValueError(f'rope chunk dim must be even, got {dim}')
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype) / dim))


def apply_rope_nd(
    q: torch.Tensor,
    k: torch.Tensor,
    pos: torch.Tensor,
    chunks: Sequence[int],
    *,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``q``/``k`` by a position with **explicit per-axis channel splits**.

    ``apply_rope_4d`` splits ``head_dim`` evenly across the axes.  Factored
    space-time attention needs unequal splits:

    * time axis alone  -> ``chunks=[64]``  (32 frequency pairs, 4x the
      temporal resolution of the 4D-merged layout, which only gets 8)
    * space axes       -> ``chunks=[32, 16, 16]`` for ``(d, h, w)``

    Parameters
    ----------
    q, k : (B, H, N, Dh)
    pos : (N, A) or (B, N, A) float tensor, ``A == len(chunks)``
    chunks : per-axis channel counts; each even, and they must sum to ``Dh``.

    Returns
    -------
    (q_rot, k_rot), same shapes as the inputs.
    """
    if q.shape != k.shape:
        raise ValueError(f'q/k shape mismatch: {tuple(q.shape)} vs {tuple(k.shape)}')
    if q.dim() != 4:
        raise ValueError(f'expected (B,H,N,Dh), got {tuple(q.shape)}')
    chunks = [int(c) for c in chunks]
    dh = q.shape[-1]
    if sum(chunks) != dh:
        raise ValueError(f'rope chunks {chunks} do not sum to head_dim {dh}')
    if any(c % 2 for c in chunks):
        raise ValueError(f'every rope chunk must be even, got {chunks}')
    n_axes = len(chunks)

    pos_b = pos.to(torch.float32)
    if pos_b.dim() == 2:
        pos_b = pos_b.unsqueeze(0)
    if pos_b.dim() != 3 or pos_b.shape[1] != q.shape[2] or pos_b.shape[2] != n_axes:
        raise ValueError(
            f'pos must be (N,{n_axes}) or (B,N,{n_axes}) with N={q.shape[2]}, '
            f'got {tuple(pos.shape)}')

    out_q, out_k = [], []
    off = 0
    for a, chunk in enumerate(chunks):
        freqs = rope_frequencies(chunk, theta=theta,
                                 dtype=torch.float32).to(pos_b.device)  # (chunk/2,)
        angles = pos_b[..., a].unsqueeze(-1) * freqs          # (B, N, chunk/2)
        # keep the rotation in q/k dtype (bf16 under autocast)
        ca = angles.cos().to(q.dtype).unsqueeze(1)            # (B, 1, N, chunk/2)
        sa = angles.sin().to(q.dtype).unsqueeze(1)
        sl = slice(off, off + chunk)
        qa, ka = q[..., sl], k[..., sl]
        qa1, qa2 = qa.chunk(2, dim=-1)
        ka1, ka2 = ka.chunk(2, dim=-1)
        out_q.append(torch.cat([qa1 * ca - qa2 * sa, qa1 * sa + qa2 * ca], dim=-1))
        out_k.append(torch.cat([ka1 * ca - ka2 * sa, ka1 * sa + ka2 * ca], dim=-1))
        off += chunk
    return torch.cat(out_q, dim=-1), torch.cat(out_k, dim=-1)


def apply_rope_4d(
    q: torch.Tensor,
    k: torch.Tensor,
    pos: torch.Tensor,
    *,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate ``q``/``k`` by the 4-axis position ``pos`` (even channel split).

    Parameters
    ----------
    q, k : (B, H, N, Dh)
    pos : (N, A) float tensor with one position per axis per token.
          ``A`` must divide ``Dh`` evenly and each chunk must be even.

    Returns
    -------
    (q_rot, k_rot), same shapes as the inputs.
    """
    if q.dim() != 4:
        raise ValueError(f'expected (B,H,N,Dh), got {tuple(q.shape)}')
    n_axes = int(pos.shape[-1])
    dh = q.shape[-1]
    if dh % n_axes:
        raise ValueError(f'head_dim {dh} not divisible by {n_axes} axes')
    chunk = dh // n_axes
    if chunk % 2:
        raise ValueError(f'rope chunk {chunk} must be even (head_dim {dh}, '
                         f'{n_axes} axes)')
    return apply_rope_nd(q, k, pos, [chunk] * n_axes, theta=theta)


class RoPE4D(nn.Module):
    """Pre-computes nothing: positions are supplied per forward call.

    Keeping it stateless is deliberate -- the time coordinate changes with
    every batch (and with every query time during a dtime sweep), so a
    cached lookup table would be wrong as well as unnecessary.
    """

    def __init__(self, head_dim: int, n_axes: int = 4, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.n_axes = n_axes
        self.theta = theta

    def forward(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor):
        return apply_rope_4d(q, k, pos, theta=self.theta)


def build_positions(
    grid: Sequence[int],
    times: torch.Tensor,
    *,
    dt0: float = 4.0,
) -> torch.Tensor:
    """Positions for a batch of volumes stacked along one sequence axis.

    Parameters
    ----------
    grid : (Gd, Gh, Gw) token grid of a single volume.
    times : (B, V) real acquisition times in **weeks** for the V volumes of
            each batch element (history..., then the state).  ``dt0`` is the
            time unit; positions are ``time / dt0``.

    Returns
    -------
    (B, V*prod(grid), 4) float tensor, ordered ``(t, d, h, w)``.

    Ordering matches ``dit3d.token_order``: volume-major, then ``d``, ``h``,
    ``w`` with ``w`` fastest.
    """
    gd, gh, gw = (int(g) for g in grid)
    dev = times.device
    dd, hh, ww = torch.meshgrid(
        torch.arange(gd, device=dev),
        torch.arange(gh, device=dev),
        torch.arange(gw, device=dev),
        indexing='ij',
    )
    # (N,) each, w fastest -- same order as flatten() on a (Gd,Gh,Gw) map
    dd, hh, ww = dd.reshape(-1), hh.reshape(-1), ww.reshape(-1)
    n_per = dd.numel()

    b, v = times.shape
    t_pos = (times.to(torch.float32) / float(dt0))                       # (B,V)
    t_pos = t_pos.unsqueeze(-1).expand(b, v, n_per).reshape(b, v * n_per)  # (B,V*N)
    spatial = torch.stack([dd, hh, ww], dim=-1).to(torch.float32)          # (N,3)
    spatial = spatial.unsqueeze(0).expand(b, v, n_per, 3).reshape(b, v * n_per, 3)
    return torch.cat([t_pos.unsqueeze(-1), spatial], dim=-1)


if __name__ == '__main__':  # tiny self-check
    torch.manual_seed(0)
    b, h, n, dh = 2, 6, 12, 64
    q, k = torch.randn(b, h, n, dh), torch.randn(b, h, n, dh)
    pos = torch.rand(n, 4) * 8.0
    qr, kr = apply_rope_4d(q, k, pos)
    assert qr.shape == q.shape and kr.shape == k.shape
    # relative-only property: shifting every position by a constant must not
    # change dot products (only true per-axis when the shift is the same).
    shift = torch.tensor([2.0, 0, 0, 0])
    qr2, kr2 = apply_rope_4d(q, k, pos + shift)
    d1 = (qr * kr).sum(-1)
    d2 = (qr2 * kr2).sum(-1)
    print('max |dot shift| =', (d1 - d2).abs().max().item())
    pos2 = build_positions((6, 6, 4), torch.tensor([[0.0, 3.25, 10.0], [1.0, 4.0, 13.0]]))
    print('pos build shape', tuple(pos2.shape), 'expect', (2, 3 * 144, 4))
    print('OK')
