"""CRONOS 训练/验证显存实测（在服务器 GPU 上跑）。

    python probes/vram_probe_cronos.py --device cuda
    python probes/vram_probe_cronos.py --device cuda --dtype amp --batches 2 4 8

默认参数对应 configs/lumiere.yaml：
    model_type: cronos, base_channels: 32
    in_shape  = (8, 1, 96, 96, 64)   -> ConditionedUNet(dim=(8,96,96,64), in_channels=8)

用 minGPT 那套做法：(1) reset_peak_memory_stats 前后对比、(2) max_memory_allocated。

只依赖 torch —— 不 import torchcfm/torchsde（那些只在策略层的 CRONOS 类里用，
显存大头是 UNet）。这样脚本在任何装好 torch 的环境都能跑。

注意：真实峰值还要加上 CUDA context（约 0.3–0.6 GB）和 cuDNN workspace，
所以看到 7.5 GB 时按 8.5–9 GB 规划。
"""
import argparse
import gc
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "src")))

MB = 2 ** 20


def build_model(args):
    from methods.fm_utils.image_cond_unet import ConditionedUNet

    dim = (args.frames,) + tuple(args.shape)
    m = ConditionedUNet(
        dim=dim,
        num_channels=args.base,
        num_res_blocks=1,
        channel_mult=list(args.mult),
    )
    return m


def measure(args, batch, model):
    dev = torch.device(args.device)
    model = model.to(dev).train()

    x = torch.randn(batch, args.frames, *args.shape, device=dev)
    t = torch.rand(batch, args.frames, device=dev)

    from contextlib import nullcontext

    if args.dtype in ("amp", "bf16"):
        ctx = torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
    else:
        ctx = nullcontext()

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with ctx:
        y = model(t, [x, None])
        loss = y.float().pow(2).mean()
    loss.backward()

    if dev.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / MB
        reserved = torch.cuda.memory_reserved() / MB
    else:
        peak = reserved = float("nan")

    model.zero_grad(set_to_none=True)
    del x, t, y, loss
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return peak, reserved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frames", type=int, default=8, help="num_context (process_batch_non_zero max_images)")
    ap.add_argument("--shape", type=int, nargs=3, default=[96, 96, 64], help="(D, H, W) after RESIZE_SHAPE")
    ap.add_argument("--base", type=int, default=32, help="base_channels")
    ap.add_argument("--mult", type=int, nargs="+", default=[1, 1, 2, 4], help="fm_model_unet_expands")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "amp", "bf16"])
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，退出。用 --device cpu 只能验证代码路径，测不到显存。")
        return 1

    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"总显存: {torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GiB")
    print(f"frames={args.frames} shape={tuple(args.shape)} base={args.base} mult={args.mult} dtype={args.dtype}")
    print()

    m = build_model(args)
    nparam = sum(p.numel() for p in m.parameters())
    print(f"参数量 = {nparam/1e6:.2f} M   (fp32 权重+梯度+AdamW两矩 ≈ {nparam*16/2**30:.2f} GiB)")
    print()
    print(f"{'batch':>6} {'peak_alloc':>12} {'reserved':>12}   {'每样本':>10}")
    for b in args.batches:
        m = build_model(args)
        peak, reserved = measure(args, b, m)
        per = peak / b if b else 0
        print(f"{b:>6} {peak/1024:>9.2f} GiB {reserved/1024:>9.2f} GiB   {per/1024:>7.2f} GiB")
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print()
    print("提示：真实可用余量要减掉 CUDA context（约 0.3-0.6 GiB）与碎片。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
