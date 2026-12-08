# -*- coding: utf-8 -*-
"""注意力实现回归测试：SDPA 与手写版必须数值一致，且 SDPA 默认生效。

为什么需要这个测试
------------------
手写 softmax-attention 与 ``F.scaled_dot_product_attention`` 在数学上完全
等价，但前者会物化 N×N 的 scores 矩阵：patch=8 时 N=8064，6 层同时驻留
约 18.7 GB，直接把 24 GB 卡打满。SDPA 在 CUDA+bf16 下走 flash kernel，
内存 O(N) 且快 2-4 倍。所以「默认用 SDPA」这件事需要被钉住，不能再退回去。
"""
import sys

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'src')

import torch
import torch.nn.functional as F

from methods.fm_utils.dit3d import ICC3DDiT, RoPEAttention
from methods.fm_utils.rope import apply_rope_4d

torch.manual_seed(0)
ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


# ---------------------------------------------------- 1) 两种实现数值一致
dim, heads, n = 64, 4, 37
attn_sdpa = RoPEAttention(dim, heads, attn_impl='sdpa').eval()
attn_manual = RoPEAttention(dim, heads, attn_impl='manual').eval()
attn_manual.load_state_dict(attn_sdpa.state_dict())

x = torch.randn(2, n, dim)
pos = torch.rand(n, 4) * 6.0
mask = torch.ones(2, n, dtype=torch.bool)
mask[1, -5:] = False          # 第二条样本末尾 5 个 token 是 padding

with torch.no_grad():
    a = attn_sdpa(x, pos, mask)
    b = attn_manual(x, pos, mask)
d = (a - b).abs().max().item()
check('SDPA 与手写版数值一致', d < 1e-5, f'max|diff|={d:.2e}')

# 无 mask 时也要一致
with torch.no_grad():
    a2 = attn_sdpa(x, pos, None)
    b2 = attn_manual(x, pos, None)
d2 = (a2 - b2).abs().max().item()
check('无 mask 时也一致', d2 < 1e-5, f'max|diff|={d2:.2e}')

# mask 必须真的生效：改动 padding 位置的 v，输出不应有任何变化。
# （注意不能用 NaN 来测：softmax 权重为 0 时 0 * NaN 仍是 NaN，
#  两种实现都会"泄漏"，那不是 mask 失效。）
with torch.no_grad():
    q = torch.randn(2, heads, n, dim // heads)
    k = torch.randn(2, heads, n, dim // heads)
    v = torch.randn(2, heads, n, dim // heads)
    v2 = v.clone()
    v2[1, :, -5:] = 1e6                   # padding 位置放极端值
    m = mask[:, None, None, :]
    o1 = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    o2 = F.scaled_dot_product_attention(q, k, v2, attn_mask=m)
check('mask 屏蔽位置的 v 不影响输出',
      (o1 - o2).abs().max().item() == 0.0,
      f'max|diff|={(o1 - o2).abs().max().item():.2e}')

# ---------------------------------------------------- 2) 默认实现是 sdpa
D, H, W = 64, 64, 32
m1 = ICC3DDiT(in_shape=(D, H, W), depth=1, width=64, heads=4, patch=16,
              enc_channels=(16, 32, 64, 128), dec_channels=(64, 32, 16, 8))
impls = {blk.attn.attn_impl for blk in m1.blocks}
check('ICC3DDiT 默认使用 sdpa', impls == {'sdpa'}, str(impls))

m2 = ICC3DDiT(in_shape=(D, H, W), depth=1, width=64, heads=4, patch=16,
              enc_channels=(16, 32, 64, 128), dec_channels=(64, 32, 16, 8),
              attn_impl='manual')
check('可切换为 manual（仅对照用）',
      all(b.attn.attn_impl == 'manual' for b in m2.blocks))

# 非法值要报错，不能静默
try:
    RoPEAttention(dim, heads, attn_impl='flash_attn_v3')
    check('非法 attn_impl 报错', False)
except ValueError:
    check('非法 attn_impl 报错', True)

# ---------------------------------------------------- 3) 端到端前向一致
x_tau = torch.randn(1, 1, D, H, W)
hist = torch.randn(1, 2, 1, D, H, W)
times = torch.tensor([[1.0, 8.0, 20.0]])
tau = torch.tensor([0.4])
m1.eval(); m2.eval()
m2.load_state_dict(m1.state_dict())
with torch.no_grad():
    v1 = m1(x_tau, hist, times, tau)
    v2 = m2(x_tau, hist, times, tau)
d3 = (v1 - v2).abs().max().item()
check('端到端前向：两种实现一致', d3 < 1e-5, f'max|diff|={d3:.2e}')

# ---------------------------------------------------- 4) 反向也一致
m1.train(); m2.train()
l1 = m1(x_tau, hist, times, tau).sum()
l2 = m2(x_tau, hist, times, tau).sum()
l1.backward(); l2.backward()
gd = max((p1.grad - p2.grad).abs().max().item()
         for p1, p2 in zip(m1.parameters(), m2.parameters())
         if p1.grad is not None and p2.grad is not None)
check('反向梯度：两种实现一致', gd < 1e-4, f'max|grad diff|={gd:.2e}')

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
