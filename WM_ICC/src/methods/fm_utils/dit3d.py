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

from .rope import RoPE4D, apply_rope_4d, apply_rope_nd, build_positions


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
                 attn_impl: str = 'sdpa', theta: float = 10000.0,
                 chunks: Sequence[int] | None = None):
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
        # ``chunks`` pins the per-axis channel split.  ``None`` keeps the
        # original behaviour: split ``head_dim`` evenly over ``pos.shape[-1]``
        # axes at forward time (the 4D-merged layout).
        self.chunks = None if chunks is None else tuple(int(c) for c in chunks)
        if self.chunks is not None:
            if sum(self.chunks) != self.dh:
                raise ValueError(f'chunks {self.chunks} do not sum to head_dim {self.dh}')
            if any(c % 2 for c in self.chunks):
                raise ValueError(f'every chunk must be even, got {self.chunks}')

    def forward(self, x: torch.Tensor, pos: torch.Tensor,
                key_mask: torch.Tensor | None = None,
                extra_bias: torch.Tensor | None = None,
                bias_mask: torch.Tensor | None = None) -> torch.Tensor:
        """``extra_bias``/``bias_mask`` implement design C.

        ``extra_bias`` is ``(H,)`` (or ``(1,)``) per-head additive score, and
        ``bias_mask`` is a ``(N,N)`` 0/1 pattern of where it applies.  They are
        combined into the SDPA ``attn_mask`` as a float tensor, which
        **disables the flash kernel** (the ``N x N`` score matrix has to exist).
        That is the documented price of design C: fine at ``patch=16``
        (K=1008 -> ~24 MB per layer in bf16), impossible at ``patch=8``.
        """
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.chunks is None:
            q, k = apply_rope_4d(q, k, pos, theta=self.theta)
        else:
            q, k = apply_rope_nd(q, k, pos, self.chunks, theta=self.theta)

        if extra_bias is not None:
            # Design C: additive same-position bias.
            #
            # MUST use the explicit formulation, NOT SDPA with a float mask.
            # PyTorch's fused SDPA backends do not backprop into `attn_mask`
            # (the gradient comes back as zero), so a bias parameter passed
            # that way can never be trained -- it looks fine in the forward
            # pass and silently never learns. Verified: autograd grad was
            # exactly 0 while a finite-difference dL/db was ~5e-3.
            #
            # No efficiency is lost anyway: a float mask already forces the
            # N x N score matrix to be materialised, which is what blocks the
            # flash kernel in the first place.
            dtype = q.dtype
            bias = extra_bias.reshape(1, -1, 1, 1).to(dtype)        # (1,H,1,1)
            add = bias * bias_mask.to(dtype)                        # (1,H,N,N)
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh) + add
            if key_mask is not None:
                keep = key_mask[:, None, None, :]                   # (B,1,1,N)
                scores = scores.masked_fill(~keep, torch.finfo(dtype).min)
            attn = scores.softmax(dim=-1)
            if self.dropout:
                attn = F.dropout(attn, p=self.dropout, training=self.training)
            out = attn @ v
            out = out.transpose(1, 2).reshape(b, n, c)
            return self.proj(out)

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


def build_same_pos_mask(grid: Sequence[int], n_vol: int,
                        device=None) -> torch.Tensor:
    """Design C 的 0/1 模式：只在「历史↔历史、同位置、不同体积」处为 1。

    ``both_hist`` 让**状态块对应的整行都是 0**。这是一个关键性质：

        状态 token 作为 query 时 bias 恒为 0
        => 状态 token 的注意力分布完全不受设计 C 影响
        => 数学上不可能加剧"状态 → 最近扫描"的恒等塌缩

    所以 C 只改变"历史 token 怎么互相更新"，那个变化要通过第 2 层才间接
    影响输出（第 1 层里所有 token 从同一份输入并行更新）。

    稀疏度（V=3, N=144）：``V(V-1)N = 864`` 个 1，占 ``576² = 331,776`` 的 0.26%。
    """
    n = int(math.prod(int(g) for g in grid))
    v = int(n_vol) - 1                       # 历史卷数
    k = int(n_vol) * n
    if v <= 1:
        return torch.zeros(k, k, dtype=torch.bool, device=device)
    idx = torch.arange(k, device=device)
    blk = idx // n                           # 0..v-1 历史，v 状态
    pos = idx % n
    is_hist = blk < v
    return ((is_hist[:, None] & is_hist[None, :])
            & (pos[:, None] == pos[None, :])
            & (blk[:, None] != blk[None, :]))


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

    def forward(self, x, cond, pos, key_mask=None,
                same_pos_bias=None, same_pos_mask=None):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(cond).chunk(6, dim=-1)
        h = self.attn(modulate(self.norm1(x), s1, sc1), pos, key_mask,
                      extra_bias=same_pos_bias, bias_mask=same_pos_mask)
        x = x + g1.unsqueeze(1) * stochastic_depth(h, self.drop_path, self.training)
        h = self.mlp(modulate(self.norm2(x), s2, sc2))
        return x + g2.unsqueeze(1) * stochastic_depth(h, self.drop_path, self.training)


def space_chunks(dh: int) -> tuple[int, int, int]:
    """Channel split for the spatial axes ``(d, h, w)`` of factored attention.

    ``dh=64`` -> ``(32, 16, 16)``: depth gets half (it is the axis most likely to
    carry anatomy), height and width a quarter each.  Chosen so the temporal
    branch can take the *whole* head (``[64]`` = 32 frequency pairs, 4x the 8
    pairs the 4D-merged layout gives time).
    """
    if dh % 4:
        raise ValueError(f'head_dim {dh} must be divisible by 4 for the (32,16,16) '
                         f'space split')
    q = dh // 4
    if q % 2:
        raise ValueError(f'head_dim {dh} -> chunk {q} is odd; need even chunks')
    return (2 * q, q, q)


class FactoredDiTBlock(nn.Module):
    """Factorized space-time block (design B, TimeSformer-style).

    One global attention over ``(V+1)*N`` tokens becomes two:

    * **time**  -- per spatial position, attend across the ``V+1`` volumes.
      Sequence length ``V+1``; 1 RoPE axis (``t``) using the whole head,
      so ``head_dim=64`` gives 32 frequency pairs instead of 8.
    * **space** -- per volume, attend across the ``N`` positions.
      Sequence length ``N``; 3 RoPE axes ``(d,h,w)`` with chunks ``(32,16,16)``.

    Why this is not just an efficiency trick
    ----------------------------------------
    The time axis makes "same spatial position, different visit" a first-class
    relation *structurally*: those tokens are the only ones in each other's
    time-attention sequence.  The global layout has to discover that pairing
    from 1008 keys -- and an untrained network weights it at 1.03x uniform.

    Masking
    -------
    Padded volumes are masked out of the **time** attention as keys, so they can
    never influence a real token.  The space attention needs no mask: each
    padded volume only attends within itself, and its output is discarded.

    adaLN
    -----
    Nine vectors ``(shift, scale, gate)`` for ``time / space / mlp``.  The time
    gate is what lets a checkpoint pretrained on a purely spatial model load
    here and start as a spatial-only block (gate = 0 -> the time branch
    contributes nothing at initialisation).
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, drop_path: float = 0.0,
                 attn_impl: str = 'sdpa', theta: float = 10000.0):
        super().__init__()
        dh = dim // heads
        self.dh = dh
        self.time_chunks = (dh,)
        self.space_chunks = space_chunks(dh)
        self.norm_t = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_t = RoPEAttention(dim, heads, dropout=dropout,
                                    attn_impl=attn_impl, theta=theta,
                                    chunks=self.time_chunks)
        self.norm_s = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_s = RoPEAttention(dim, heads, dropout=dropout,
                                    attn_impl=attn_impl, theta=theta,
                                    chunks=self.space_chunks)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dropout=dropout)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        self.drop_path = float(drop_path)

    def forward(self, z: torch.Tensor, cond: torch.Tensor,
                pos_t: torch.Tensor, pos_s: torch.Tensor,
                vol_mask: torch.Tensor) -> torch.Tensor:
        """z: (B, V+1, N, d); pos_t: (B, V+1, 1); pos_s: (N, 3); vol_mask: (B, V+1)."""
        b, nv, n, _ = z.shape
        dev = z.device

        (st, sct, gt, ss, scs, gs, sm, scm, gm) = self.adaLN(cond).chunk(9, dim=-1)

        def mc(t):        # modulate() appends a dim itself: (B,d) -> (B,1,1,d)
            return t[:, None, :]

        def gc(t):        # gate multiplies the residual directly: (B,d) -> (B,1,1,d)
            return t[:, None, None, :]

        # ---------------------------------------------------------- time axis
        h = modulate(self.norm_t(z), mc(st), mc(sct))             # (B,V+1,N,d)
        h = h.permute(0, 2, 1, 3).reshape(b * n, nv, z.shape[-1])
        # the time of a volume is shared by all N positions
        pt = pos_t.unsqueeze(1).expand(b, n, nv, 1).reshape(b * n, nv, 1)
        m = vol_mask[:, None, :].expand(b, n, nv).reshape(b * n, nv)
        h = self.attn_t(h, pt, m)                                 # (B*N,V+1,d)
        h = h.reshape(b, n, nv, z.shape[-1]).permute(0, 2, 1, 3)  # (B,V+1,N,d)
        z = z + gc(gt) * stochastic_depth(h, self.drop_path, self.training)

        # --------------------------------------------------------- space axis
        h = modulate(self.norm_s(z), mc(ss), mc(scs))
        h = h.reshape(b * nv, n, z.shape[-1])
        ps = pos_s.to(dev).unsqueeze(0).expand(b * nv, n, pos_s.shape[-1])
        h = self.attn_s(h, ps, None)
        h = h.reshape(b, nv, n, z.shape[-1])
        z = z + gc(gs) * stochastic_depth(h, self.drop_path, self.training)

        # ----------------------------------------------------------------- mlp
        h = self.mlp(modulate(self.norm2(z), mc(sm), mc(scm)))
        return z + gc(gm) * stochastic_depth(h, self.drop_path, self.training)


# ------------------------------------------------------------------- full model
ATTENTION_LAYOUTS = ('full', 'factored')
SAME_POS_MODES = ('none', 'global', 'head', 'layer_head')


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
        attn_layout: str = 'full',
        same_pos_bias: str = 'none',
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
        self.attn_layout = str(attn_layout)
        if self.attn_layout not in ATTENTION_LAYOUTS:
            raise ValueError(f'attn_layout must be one of {ATTENTION_LAYOUTS}, '
                             f'got {attn_layout!r}')
        block_cls = DiTBlock if self.attn_layout == 'full' else FactoredDiTBlock
        self.blocks = nn.ModuleList(
            block_cls(width, heads, mlp_ratio, dropout, drop_path, attn_impl, theta)
            for _ in range(depth)
        )
        self.norm_out = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.adaLN_out = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        nn.init.zeros_(self.adaLN_out[-1].weight)
        nn.init.zeros_(self.adaLN_out[-1].bias)
        self.head = ConvHead(width, patch, dec_channels, self.grid, out_ch=in_ch)
        self.rope = RoPE4D(width // heads, n_axes=4, theta=theta)

        # ---------------------------------------------------- design C (bias)
        # same_pos_bias: 给"同位置跨时间"这对关系一个**可学的直接加分**。
        # 只有 1/6/36 个参数，但按 docs/EXPERIMENT_PLAN.md §5 只加在
        # 历史↔历史 上，所以状态行的 bias 恒为 0 -> 数学上不可能加剧恒等塌缩。
        self.same_pos_bias_mode = str(same_pos_bias)
        if self.same_pos_bias_mode not in SAME_POS_MODES:
            raise ValueError(f'same_pos_bias must be one of {SAME_POS_MODES}, '
                             f'got {same_pos_bias!r}')
        if self.same_pos_bias_mode != 'none' and self.attn_layout == 'factored':
            # factored 已经把"同位置"变成结构保证（时间分支只在同一空间位置
            # 的 token 之间做注意力），再叠这个 bias 就是重复的同一件事。
            raise ValueError(
                "same_pos_bias is redundant with attn_layout='factored': the "
                'factored time axis already restricts each sequence to one '
                'spatial position. Use the full layout to test the bias.'
            )
        if self.same_pos_bias_mode == 'none':
            self.same_pos_bias = None
        else:
            rows = {'global': 1, 'head': 1, 'layer_head': depth}[self.same_pos_bias_mode]
            cols = 1 if self.same_pos_bias_mode == 'global' else heads
            self.same_pos_bias = nn.Parameter(torch.zeros(rows, cols))
        self._sp_mask_cache: dict = {}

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
        # keep the 4D (volume, position) view: the factored layout needs it, and
        # the full layout flattens it below.
        z4 = torch.cat([z_hist, z_tau], dim=1)                        # (B,V+1,N,d)

        # --- positions: (t, d, h, w); time is fractional
        if times.shape != (b, v + 1):
            raise ValueError(f'times must be {(b, v + 1)}, got {tuple(times.shape)}')
        pos = build_positions(self.grid, times, dt0=self.dt0)          # (B,(V+1)N,4)

        # --- token mask
        if vol_mask is None:
            vol_mask = torch.ones(b, v + 1, dtype=torch.bool, device=z4.device)
        else:
            if vol_mask.shape != (b, v + 1):
                raise ValueError(f'vol_mask must be {(b, v + 1)}, got {tuple(vol_mask.shape)}')
            # SDPA reads a *float* attn_mask as an additive bias, not as a
            # validity mask -- accepting a float here would silently change the
            # attention instead of masking it.
            vol_mask = vol_mask.bool()
            if not bool(vol_mask[:, -1].all()):
                raise ValueError('vol_mask must mark the state slot (last column) as valid')
        if not bool(vol_mask.any(dim=1).all()):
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

        if self.attn_layout == 'full':
            z = z4.reshape(b, (v + 1) * self.n_tokens, self.dim)
            token_mask = vol_mask.unsqueeze(-1).expand(b, v + 1, self.n_tokens)
            token_mask = token_mask.reshape(b, (v + 1) * self.n_tokens)
            # Design C: the 0/1 pattern depends only on (V, N), never on tau or
            # the data, so build it once per (V, device) and reuse.
            sp_mask = None
            if self.same_pos_bias is not None:
                key = (int(v) + 1, z.device)
                sp_mask = self._sp_mask_cache.get(key)
                if sp_mask is None:
                    sp_mask = build_same_pos_mask(self.grid, v + 1, z.device)
                    self._sp_mask_cache[key] = sp_mask
            n_shared = self.same_pos_bias.shape[0] if self.same_pos_bias is not None else 0
            for i, blk in enumerate(self.blocks):
                bias = None
                if self.same_pos_bias is not None:
                    bias = self.same_pos_bias[min(i, n_shared - 1)]
                z = blk(z, cond, pos, token_mask,
                        same_pos_bias=bias, same_pos_mask=sp_mask)
            z_state = z[:, -self.n_tokens:]
        else:
            # positions: time is shared by all N positions of a volume; the
            # spatial coordinate is shared by all volumes.
            pos4 = pos.reshape(b, v + 1, self.n_tokens, pos.shape[-1])
            pos_t = pos4[:, :, 0, 0:1]                     # (B, V+1, 1)
            pos_s = pos4[0, 0, :, 1:]                      # (N, 3)
            for blk in self.blocks:
                z4 = blk(z4, cond, pos_t, pos_s, vol_mask)
            z_state = z4[:, -1]                            # (B, N, d)

        shift, scale = self.adaLN_out(cond).chunk(2, dim=-1)
        z_state = modulate(self.norm_out(z_state), shift, scale)
        return self.head(z_state)


def build_icc_dit(**kwargs) -> ICC3DDiT:
    """Small factory mirroring ``build_backbone`` in WM_CRONOS."""
    return ICC3DDiT(**kwargs)
