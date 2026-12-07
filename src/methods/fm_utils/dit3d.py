"""ICC-3D-DiT: conv patch encoder + diffusion-transformer blocks + conv decoder.

This is the backbone of ICC-WM.  It is a **hybrid** DiT in the sense that the
volume <-> token conversion is done by convolutions, while every token-to-token
interaction happens in a plain DiT block.  That is the same split used by
BioFlow (NeurIPS 2026 WS) and VolDiT (arXiv:2603.25181), and it is what makes a
transformer viable on ~400 longitudinal pairs:

    conv stem (/patch)  -> 144 tokens per volume
    [history tokens..., state tokens]      one sequence, in-context (ICC)
    L x DiT block (adaLN-Zero tau, RoPE 4D, MLP)
    conv head (/patch back) -> voxelwise velocity

Why not a *pure* DiT (single patch-embed conv + single unpatchify linear)?  With
patch 16^3 one token would have to emit 4096 voxel values through one linear
layer with no spatial weight sharing; on a few hundred samples that is not
learnable.  Keep the transformer core pure, keep the token interface conv.

Hyper-parameter defaults are justified in ``docs/DESIGN.md``; in short:
depth 6 (DiT-S / VolDiT-XS use 6-12; the critical-depth law D_crit ~ W^0.44
puts the knee at ~11.5 layers for W=256, so 6-8 is safely below it),
width 384 or 256, head_dim fixed at 64, MLP ratio 4, adaLN-Zero, patch 16.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .rope import RoPE4D, apply_rope_4d, build_positions


# --------------------------------------------------------------------- helpers
def _groups(ch: int, max_groups: int = 8) -> int:
    g = min(max_groups, ch)
    while ch % g:
        g -= 1
    return g


def _n_downs(patch: int) -> int:
    if patch < 1 or 2 ** round(math.log2(patch)) != patch:
        raise ValueError(f'patch must be a power of two, got {patch}')
    return int(round(math.log2(patch)))


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: float = 10000.0):
    """Sinusoidal embedding; ``timesteps`` may be float.

    NOTE the caller is responsible for scaling: with flow time ``tau in [0,1]``
    the raw angles are ~1e-4..1 rad, so the low-frequency half of the embedding
    is essentially constant and two different tau values look identical.  DiT
    feeds discrete diffusion steps in ``[0, 1000]``, which is why the sinusoid
    assumes a large range.  We therefore pass ``tau * time_scale`` (default
    1000) -- see ``ICC3DDiT.forward``.  Without it 212/384 dims had std < 1e-3
    and cos(e(0.1), e(0.2)) = 0.9997, i.e. the exact "time is not resolvable"
    failure this project is meant to fix.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps.to(torch.float32)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def stochastic_depth(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Per-sample whole-branch skip (stochastic depth), NOT element-wise dropout.

    ``F.dropout`` on the residual branch keeps the branch alive but zeroes a
    random *fraction of elements*, which never actually drops the branch and has
    a different (weaker) regularisation effect.  Stochastic depth draws one
    Bernoulli per sample and either keeps the whole branch (scaled by 1/keep) or
    skips it entirely.  With patch=16 the token tensor is large, so the
    difference is measurable: element-wise dropout produced p^2 fraction of
    zeros and 3 distinct residual values per sample instead of 1.
    """
    if p <= 0.0 or not training:
        return x
    keep = 1.0 - p
    shape = (x.shape[0],) + (1,) * (x.dim() - 1)
    mask = x.new_empty(shape).bernoulli_(keep)
    return x * mask / keep



def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


# ----------------------------------------------------------------------- stem
class ConvStem(nn.Module):
    """(B, C, D, H, W) -> (B, N, dim) tokens on a ``patch``-spaced grid."""

    def __init__(self, in_ch: int, patch: int, channels: Sequence[int], dim: int):
        super().__init__()
        n = _n_downs(patch)
        if len(channels) != n:
            raise ValueError(f'need exactly {n} encoder levels for patch={patch}, got {len(channels)}')
        layers: list[nn.Module] = []
        c_in = in_ch
        for c in channels:
            layers += [
                nn.Conv3d(c_in, c, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(_groups(c), c),
                nn.SiLU(inplace=True),
            ]
            c_in = c
        layers += [nn.Conv3d(c_in, dim, kernel_size=3, stride=1, padding=1)]
        self.net = nn.Sequential(*layers)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)                       # (B, dim, gd, gh, gw)
        return h.flatten(2).transpose(1, 2)   # (B, N, dim)


# ------------------------------------------------------------------ head/decode
class ConvHead(nn.Module):
    """(B, N, dim) tokens -> (B, out_ch, D, H, W) velocity.

    The final conv is zero-initialised so the network starts at ``v = 0`` --
    the same convention as CRC/DiT output layers.  That makes the very first
    optimisation steps identical to the identity predictor, which is exactly
    the baseline we have to beat; keeping it explicit prevents us from
    accidentally "starting ahead" of the baseline.
    """

    def __init__(self, dim: int, patch: int, channels: Sequence[int],
                 grid: Sequence[int], out_ch: int = 1):
        super().__init__()
        n = _n_downs(patch)
        if len(channels) != n:
            raise ValueError(f'need exactly {n} decoder levels for patch={patch}, got {len(channels)}')
        self.grid = tuple(int(g) for g in grid)
        self.from_tokens = nn.Conv3d(dim, channels[0], kernel_size=3, padding=1)
        ups: list[nn.Module] = []
        c_in = channels[0]
        for c in channels[1:]:
            ups += [
                nn.ConvTranspose3d(c_in, c, kernel_size=2, stride=2),
                nn.GroupNorm(_groups(c), c),
                nn.SiLU(inplace=True),
            ]
            c_in = c
        # last level -> output resolution
        ups += [
            nn.ConvTranspose3d(c_in, c_in, kernel_size=2, stride=2),
            nn.GroupNorm(_groups(c_in), c_in),
            nn.SiLU(inplace=True),
        ]
        self.ups = nn.Sequential(*ups)
        self.out = nn.Conv3d(c_in, out_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, d = tokens.shape
        x = tokens.transpose(1, 2).reshape(b, d, *self.grid)
        x = self.from_tokens(x)
        x = self.ups(x)
        return self.out(x)


# ------------------------------------------------------------------ attention
class RoPEAttention(nn.Module):
    """Multi-head self-attention on rotated q/k.

    Uses ``F.scaled_dot_product_attention`` by default: on CUDA with bf16 it
    dispatches to the flash kernel, which never materialises the ``N x N``
    score matrix (memory O(N) instead of O(N^2), and 2-4x faster because the
    four HBM round-trips over that matrix disappear).  That is what makes
    ``patch=8`` (N=8064) feasible at all: hand-written, six layers hold
    6 x 3.1 GB of scores simultaneously.

    ``attn_impl='manual'`` keeps the explicit formulation for numerical
    cross-checks only; it is never the right choice for training.
    """

    IMPLS = ('sdpa', 'manual')

    def __init__(self, dim: int, heads: int, dropout: float = 0.0,
                 attn_impl: str = 'sdpa', theta: float = 10000.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f'dim {dim} not divisible by heads {heads}')
        if attn_impl not in self.IMPLS:
            raise ValueError(f'attn_impl must be one of {self.IMPLS}, got {attn_impl!r}')
        self.heads = heads
        self.dh = dim // heads
        self.theta = float(theta)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.dropout = dropout
        self.attn_impl = attn_impl

    def forward(self, x: torch.Tensor, pos: torch.Tensor,
                key_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = apply_rope_4d(q, k, pos, theta=self.theta)

        # (B,N) bool -> (B,1,1,N); SDPA/`masked_fill` both read True as "keep".
        # Passing it broadcast instead of expanded is what lets flash skip the
        # N x N mask allocation entirely.
        mask = None if key_mask is None else key_mask[:, None, None, :]

        if self.attn_impl == 'sdpa':
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
            if mask is not None:
                attn = attn.masked_fill(~mask, torch.finfo(attn.dtype).min)
            attn = attn.softmax(dim=-1)
            if self.dropout:
                attn = F.dropout(attn, p=self.dropout, training=self.training)
            out = attn @ v

        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate='tanh')
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


class DiTBlock(nn.Module):
    """adaLN-Zero block: tau -> (shift, scale, gate) for attn and MLP."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, drop_path: float = 0.0,
                 attn_impl: str = 'sdpa', theta: float = 10000.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = RoPEAttention(dim, heads, dropout=dropout,
                                  attn_impl=attn_impl, theta=theta)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout=dropout)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        self.drop_path = float(drop_path)

    def forward(self, x, cond, pos, key_mask=None):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(cond).chunk(6, dim=-1)
        h = self.attn(modulate(self.norm1(x), s1, sc1), pos, key_mask)
        x = x + g1.unsqueeze(1) * stochastic_depth(h, self.drop_path, self.training)
        h = self.mlp(modulate(self.norm2(x), s2, sc2))
        return x + g2.unsqueeze(1) * stochastic_depth(h, self.drop_path, self.training)


# ------------------------------------------------------------------- full model
class ICC3DDiT(nn.Module):
    """In-context conditioning velocity network for longitudinal 3D volumes.

    forward(x_tau, history, times, tau, vol_mask) -> velocity (B, C, D, H, W)

    Parameters
    ----------
    x_tau : (B, C, D, H, W) -- noisy state at flow time ``tau``.
    history : (B, V, C, D, H, W) -- padded history volumes, oldest first.
    times : (B, V+1) -- **real acquisition times in weeks**, history then the
            target time in the last slot.
    tau : (B,) -- flow time in [0, 1].
    vol_mask : (B, V+1) bool -- True for real volumes (False = padding).
    """

    def __init__(
        self,
        in_shape: Sequence[int] = (96, 96, 64),
        in_ch: int = 1,
        patch: int = 16,
        enc_channels: Sequence[int] = (32, 64, 128, 256),
        dec_channels: Sequence[int] = (128, 64, 32, 16),
        depth: int = 6,
        width: int = 384,
        heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        dt0: float = 4.0,
        theta: float = 10000.0,
        time_scale: float = 1000.0,
        attn_impl: str = 'sdpa',
    ):
        super().__init__()
        self.in_shape = tuple(int(s) for s in in_shape)
        self.patch = int(patch)
        n = _n_downs(patch)
        if len(enc_channels) != n or len(dec_channels) != n:
            raise ValueError(
                f'patch={patch} needs {n} encoder and decoder levels, got '
                f'{len(enc_channels)} / {len(dec_channels)}'
            )
        if width % heads:
            raise ValueError(f'width {width} not divisible by heads {heads}')
        self.grid = tuple(s // patch for s in self.in_shape)
        if any(s <= 0 for s in self.grid):
            raise ValueError(f'shape {self.in_shape} too small for patch {patch}')
        self.n_tokens = int(math.prod(self.grid))
        self.dim = int(width)
        self.dt0 = float(dt0)
        self.time_scale = float(time_scale)
        if any(s % patch for s in self.in_shape):
            raise ValueError(
                f'in_shape {self.in_shape} is not divisible by patch {patch}'
            )
        if patch < 2:
            raise ValueError(f'patch must be >= 2, got {patch}')

        self.stem = ConvStem(in_ch, patch, enc_channels, width)
        self.t_embed = nn.Sequential(
            nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width)
        )
        self.blocks = nn.ModuleList(
            DiTBlock(width, heads, mlp_ratio, dropout, drop_path, attn_impl, theta)
            for _ in range(depth)
        )
        self.norm_out = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.adaLN_out = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        nn.init.zeros_(self.adaLN_out[-1].weight)
        nn.init.zeros_(self.adaLN_out[-1].bias)
        self.head = ConvHead(width, patch, dec_channels, self.grid, out_ch=in_ch)
        self.rope = RoPE4D(width // heads, n_axes=4, theta=theta)

    # ------------------------------------------------------------------ utils
    def num_parameters(self, trainable_only: bool = True) -> int:
        ps = self.parameters()
        return sum(p.numel() for p in ps if (p.requires_grad or not trainable_only))

    def encode(self, vol: torch.Tensor) -> torch.Tensor:
        return self.stem(vol)

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        x_tau: torch.Tensor,
        history: torch.Tensor,
        times: torch.Tensor,
        tau: torch.Tensor,
        vol_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, v, c = history.shape[:3]
        if history.shape[2:] != x_tau.shape[1:]:
            raise ValueError(f'history {tuple(history.shape)} vs state {tuple(x_tau.shape)} mismatch')

        # --- tokenise every volume with the same stem (independent encoding)
        flat = history.reshape(b * v, *history.shape[2:])
        z_hist = self.encode(flat).reshape(b, v, self.n_tokens, self.dim)
        z_tau = self.encode(x_tau).unsqueeze(1)                       # (B,1,N,d)
        z = torch.cat([z_hist, z_tau], dim=1).reshape(b, (v + 1) * self.n_tokens, self.dim)

        # --- positions: (t, d, h, w); time is fractional
        if times.shape != (b, v + 1):
            raise ValueError(f'times must be {(b, v + 1)}, got {tuple(times.shape)}')
        pos = build_positions(self.grid, times, dt0=self.dt0)          # (B, (V+1)N, 4)

        # --- token mask
        if vol_mask is None:
            token_mask = None
        else:
            if vol_mask.shape != (b, v + 1):
                raise ValueError(f'vol_mask must be {(b, v + 1)}, got {tuple(vol_mask.shape)}')
            # SDPA reads a *float* attn_mask as an additive bias, not as a
            # validity mask -- accepting a float here would silently change the
            # attention instead of masking it.
            vol_mask = vol_mask.bool()
            if not bool(vol_mask[:, -1].all()):
                raise ValueError('vol_mask must mark the state slot (last column) as valid')
            token_mask = vol_mask.unsqueeze(-1).expand(b, v + 1, self.n_tokens)
            token_mask = token_mask.reshape(b, (v + 1) * self.n_tokens)
            if not bool(token_mask.any(dim=1).all()):
                raise ValueError('every sample needs at least one valid volume')

        # --- adaLN conditioning from the *flow* time only.
        # tau is scaled before the sinusoid: raw tau in [0,1] gives angles
        # ~1e-4..1 rad, so most embedding dims are constant and different tau
        # values become indistinguishable (see timestep_embedding docstring).
        # timestep_embedding always returns fp32, so cast to the module dtype
        # before the first Linear (bf16 models would otherwise raise a dtype
        # mismatch).
        temb = timestep_embedding(tau * self.time_scale, self.dim)
        temb = temb.to(self.t_embed[0].weight.dtype)
        cond = self.t_embed(temb)

        for blk in self.blocks:
            z = blk(z, cond, pos, token_mask)

        shift, scale = self.adaLN_out(cond).chunk(2, dim=-1)
        z = modulate(self.norm_out(z), shift, scale)

        # --- only the state volume (last block of tokens) is decoded
        z_state = z[:, -self.n_tokens:]
        return self.head(z_state)


def build_icc_dit(**kwargs) -> ICC3DDiT:
    """Small factory mirroring ``build_backbone`` in WM_CRONOS."""
    return ICC3DDiT(**kwargs)
