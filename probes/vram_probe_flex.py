"""CRONOSFlex / LatentFM 的显存与参数量实测（CPU 上也能量，不占显卡）。

方法：`torch.autograd.graph.saved_tensors_hooks` 按 storage 去重，统计反向必须保留的
激活字节数（等价于 GPU 激活占用），再加 fp32 权重+梯度+AdamW 两矩 = 16 B/参数。

    python probes/vram_probe_flex.py
"""
import gc
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

MB = 2 ** 20
SPATIAL = (96, 96, 64)


def measure(build, make_input, call, batches):
    for B in batches:
        gc.collect()
        m = build()
        nparam = sum(p.numel() for p in m.parameters())
        seen = {}

        def pack(t):
            if isinstance(t, torch.Tensor):
                try:
                    seen[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
                except Exception:
                    pass
            return t

        def unpack(t):
            return t

        try:
            args = make_input(B)
            with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
                y = call(m, *args)
            if isinstance(y, (tuple, list)):
                y = sum(v.sum() for v in y if isinstance(v, torch.Tensor))
            else:
                y = y.sum()
            y.backward()
            act = sum(seen.values()) / MB
            fixed = nparam * 16 / MB
            print(f'  B={B:<2} params={nparam / 1e6:6.2f} M  activations={act:8.1f} MB  '
                  f'params+grads+Adam={fixed:7.1f} MB  TOTAL={act + fixed:8.1f} MB')
        except Exception as e:
            print(f'  B={B:<2} FAILED {type(e).__name__}: {str(e)[:150]}')
        del m
        gc.collect()


def main():
    from methods.fm_utils.per_frame_unet import PerFrameUNet

    def build_flex(C):
        return lambda: PerFrameUNet(in_channels=C, out_channels=C, spatial_shape=SPATIAL,
                                    feature_size=32, channel_mult=[1, 1, 2, 4],
                                    frame_encoder='conv', cross_frame='attn_deepest').train()

    def input_flex(C, T=8):
        def make(B):
            z = torch.randn(B, T, C, *SPATIAL)
            t = torch.rand(B, T)
            return z, t
        return make

    def call_flex(m, z, t):
        return m(t, [z, None])

    for C in (1, 4):
        print(f'\n=== CRONOSFlex PerFrameUNet | T=8 frames, C={C} ch, {SPATIAL} | fp32 ===')
        measure(build_flex(C), input_flex(C), call_flex, [1, 2])

    # LatentFM: 需要一个假的 torchcfm 才能 import（只在 __init__ 里构造 matcher）
    import types
    fake = types.ModuleType('torchcfm')
    cfm = types.ModuleType('torchcfm.conditional_flow_matching')

    class _Stub:
        def __init__(self, *a, **k):
            pass

    cfm.ExactOptimalTransportConditionalFlowMatcher = _Stub
    cfm.VariancePreservingConditionalFlowMatcher = _Stub
    cfm.ConditionalFlowMatcher = _Stub
    fake.conditional_flow_matching = cfm
    sys.modules.setdefault('torchcfm', fake)
    sys.modules.setdefault('torchcfm.conditional_flow_matching', cfm)

    from methods.latent_fm import LatentFMModel

    print(f'\n=== LatentFM | AE 20.9M-free lightweight, latent 8ch @ 16x12x8 | fp32 ===')
    m = LatentFMModel(in_shape=(8, 1, *SPATIAL), device='cpu', num_context=8,
                      diffusion_latent_channels=8, latent_down=3, feature_size=32,
                      ae_perc_weight=0.0)
    n_enc = sum(p.numel() for p in m.encoder.parameters())
    n_dec = sum(p.numel() for p in m.decoder.parameters())
    n_head = sum(p.numel() for p in m.fm_head.parameters())
    print(f'  encoder={n_enc / 1e6:.2f} M  decoder={n_dec / 1e6:.2f} M  fm_head={n_head / 1e3:.1f} K')

    # Phase 1 只训 AE（编码+解码），Phase 2 只训 head
    def build_ae():
        return m.train()

    def input_ae(B):
        return (torch.randn(B, 1, *SPATIAL),)

    print('  [Phase 1: AE only]')
    measure(build_ae, input_ae, lambda mod, x: mod.decoder(mod.encoder(x)), [1, 2])
    return 0


if __name__ == '__main__':
    sys.exit(main())
