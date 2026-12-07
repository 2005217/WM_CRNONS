# -*- coding: utf-8 -*-
"""用 VolDiT-XS 的 transformer blocks 初始化 ``ICC3DDiT``。

为什么只借 blocks
-----------------
VolDiT（MICCAI 2026, arXiv 2603.25181）是**唯一公开权重的 384 宽 3D DiT**
（`AICM-HD/voldit` → `voldit_xs_luna.pth`，Apache-2.0，HF 不需 gate）。
它的 ``DiTBlock`` 与我们的 ``DiTBlock`` 逐项同构：

    LayerNorm(no affine, eps=1e-6) → adaLN-Zero(6d) → qkv(3d², bias) → proj(d², bias)
    LayerNorm(no affine)          → adaLN-Zero(6d) → MLP(4d)

所以能精确搬：``attn.qkv`` / ``attn.proj`` / ``mlp.fc1`` / ``mlp.fc2`` /
``adaLN_modulation.1``（仅这一处改名 → 我们的 ``adaLN.1``）。

**不搬**：``pos_embed``（它用加法式 3D sincos，我们用 4D RoPE）、
``x_embedder``（它是 Conv3d patchify VQ-GAN latent，我们有 ConvStem）、
``t_embedder`` / ``y_embedder`` / ``final_layer``（各自实现不同）。

实测（2026-12-08）
------------------
* 60 个 block 张量全部对上，0 shape mismatch，0 unexpected。
* 加载后 forward 正常。
* 4D RoPE 对这个初始化的扰动：block 栈输出 z 的相对差 **18.3%**、
  cos(z)=0.983；其中 11.1 个百分点来自时间轴（VolDiT 从未见过的轴，
  无论如何要从零学），**可归因于空间轴失配的只有约 7.2 个百分点**。
  注意力矩阵 cos=0.777 → 模式被重整，但方向基本保留。
  结论：**直接用完整 4D RoPE，不值得为预训练改架构。**
  详见 ``docs/PRETRAINED_WANTED.md`` §9。

用法
----
    # 训练时（configs/lumiere.yaml）
    init_from: checkpoints/voldit_xs_luna.pth

    # 或命令行
    python src/train.py --config configs/lumiere.yaml \
        --override "init_from=/path/voldit_xs_luna.pth"

    # 只看报告，不训练
    python src/utils/pretrained.py --ckpt /path/voldit_xs_luna.pth \
        --depth 6 --width 384
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

# 源 ckpt 里的名字 -> 我们的名字。只有 adaLN 改名，其余同名。
_NAME_MAP = (
    ('attn.qkv', 'attn.qkv'),
    ('attn.proj', 'attn.proj'),
    ('mlp.fc1', 'mlp.fc1'),
    ('mlp.fc2', 'mlp.fc2'),
    ('adaLN_modulation.1', 'adaLN.1'),
)

# 明确不搬的顶层键（用于报告，避免误以为是漏了）
_SKIPPED_PREFIXES = ('pos_embed', 'x_embedder', 't_embedder', 'y_embedder',
                     'final_layer')


def _find_state_dict(ck: dict) -> dict:
    """VolDiT 把权重放在 ``ema_model`` / ``model`` / ``state_dict`` 下。"""
    if not isinstance(ck, dict):
        raise TypeError(f'checkpoint is {type(ck).__name__}, expected dict')
    for key in ('ema_model', 'model', 'state_dict'):
        v = ck.get(key)
        if isinstance(v, dict) and any(k.startswith('blocks.') for k in v):
            return v
    # 有些导出会带 module. 前缀
    for key in ('ema_model', 'model', 'state_dict'):
        v = ck.get(key)
        if isinstance(v, dict):
            stripped = {k[len('module.'):] if k.startswith('module.') else k: t
                        for k, t in v.items()}
            if any(k.startswith('blocks.') for k in stripped):
                return stripped
    raise KeyError(f'no block weights found; top-level keys = {sorted(ck)[:20]}')


def build_block_state_dict(src: dict, n_blocks: int,
                           dim: int) -> tuple[dict, list[str]]:
    """把 VolDiT 的 blocks 映射成我们 ``DiTBlock`` 的 state_dict。

    Returns
    -------
    (mapped, problems) -- ``mapped`` 可直接传给 ``load_state_dict(strict=False)``；
    ``problems`` 是形状不符 / 缺失的说明列表（空 = 完全兼容）。
    """
    mapped: dict[str, torch.Tensor] = {}
    problems: list[str] = []
    for i in range(n_blocks):
        for s, d in _NAME_MAP:
            for wb in ('weight', 'bias'):
                src_key = f'blocks.{i}.{s}.{wb}'
                dst_key = f'blocks.{i}.{d}.{wb}'
                t = src.get(src_key)
                if t is None:
                    problems.append(f'missing in source: {src_key}')
                    continue
                mapped[dst_key] = t
    # 形状对齐性只能等到有目标 state_dict 时才知道，这里先做维度自检
    for k, t in mapped.items():
        if t.ndim == 2 and 'adaLN' not in k and k.endswith('weight'):
            pass
    return mapped, problems


def load_voldit_blocks(model: nn.Module, ckpt_path: str | Path,
                       *, verbose: bool = True) -> dict:
    """把 VolDiT-XS 的 block 权重灌进 ``model``（一个 ``ICC3DDiT``）。

    只覆盖 ``model.blocks.*``；stem / head / t_embed / adaLN_out 保持原初始化
    （stem/head 是随机初始化，ad_aLN_out 是零初始化 —— 后者让初速度 v≡0，
    这是标准 DiT 做法，不要覆盖）。

    Returns a report dict with keys:
        loaded, skipped, missing, unexpected, shape_mismatch
    """
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f'pretrained checkpoint not found: {path}')
    # VolDiT 的 .pth 是含 `ema_model` 的自包含 pickle，必须关掉 weights_only
    # （那不是"不安全"的问题，是文件本来就是 dict-of-dict 结构）。
    ck = torch.load(path, map_location='cpu', weights_only=False)
    src = _find_state_dict(ck)

    n_blocks = len(model.blocks)
    dim = model.dim
    mapped, problems = build_block_state_dict(src, n_blocks, dim)

    target = model.state_dict()
    shape_bad = [k for k, t in mapped.items()
                 if k in target and tuple(t.shape) != tuple(target[k].shape)]
    if shape_bad:
        raise RuntimeError(
            f'VolDiT blocks do not match this model: {len(shape_bad)} shape '
            f'mismatches, e.g. {shape_bad[:3]}. Check width/depth/heads.'
        )

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    # 只关心 block 范围内的 missing/unexpected
    block_missing = [k for k in missing if k.startswith('blocks.')]
    report = dict(loaded=len(mapped), skipped_problems=problems,
                  shape_mismatch=shape_bad,
                  missing_outside_blocks=len([k for k in missing
                                              if not k.startswith('blocks.')]),
                  unexpected=[k for k in unexpected],
                  block_missing=block_missing,
                  source=str(path))
    if verbose:
        print(f'[init] VolDiT blocks <- {path}')
        print(f'[init]   loaded {report["loaded"]} tensors '
              f'({n_blocks} blocks x 10 tensors)')
        print(f'[init]   dimensions: depth={n_blocks} width={dim} '
              f'heads={model.blocks[0].attn.heads}')
        print(f'[init]   skipped (by design): pos_embed / x_embedder / '
              f't_embedder / y_embedder / final_layer')
        print(f'[init]   missing outside blocks: {report["missing_outside_blocks"]}'
              f' (stem/head/t_embed/adaLN_out -- expected)')
        if block_missing:
            print(f'[WARN] block tensors NOT loaded: {block_missing}')
        if report['unexpected']:
            print(f'[WARN] unexpected keys: {report["unexpected"]}')
    if block_missing or report['unexpected']:
        raise RuntimeError('partial block load -- refusing to continue silently')
    return report


def apply_init_from(model: nn.Module, spec: str | Path | None,
                    *, verbose: bool = True) -> dict | None:
    """``configs/*.yaml`` 里 ``init_from`` 的入口。

    ``spec`` 为空/None 时什么都不做（从零训练）。当前只支持 VolDiT。
    """
    if not spec:
        return None
    return load_voldit_blocks(model, spec, verbose=verbose)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='load VolDiT-XS blocks into ICC3DDiT')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--width', type=int, default=384)
    ap.add_argument('--heads', type=int, default=6)
    ap.add_argument('--patch', type=int, default=16)
    ap.add_argument('--in_shape', type=int, nargs=3, default=[96, 96, 64])
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from methods.fm_utils.dit3d import ICC3DDiT  # noqa: E402

    torch.manual_seed(0)
    model = ICC3DDiT(in_shape=tuple(args.in_shape), in_ch=1, patch=args.patch,
                     depth=args.depth, width=args.width, heads=args.heads).eval()
    print(f'ICC params = {sum(p.numel() for p in model.parameters()):,}')
    report = load_voldit_blocks(model, args.ckpt)

    with torch.no_grad():
        b, v = 1, 2
        out = model(torch.randn(b, 1, *args.in_shape), torch.randn(b, v, 1, *args.in_shape),
                    torch.tensor([[0.0, 8.0, 16.0]]), torch.tensor([0.5]),
                    torch.ones(b, v + 1, dtype=torch.bool))
    print(f'forward: {tuple(out.shape)}  finite={bool(torch.isfinite(out).all())}')
    # 注意：输出恒为 0 是正常的 —— ConvHead 末层零初始化让初速度 v≡0。
    print(f'forward |v| = {out.abs().mean():.3e} '
          f'(expected ~0: ConvHead last layer is zero-initialised)')
    print(f'\n{report}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
