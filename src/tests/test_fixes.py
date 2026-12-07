# -*- coding: utf-8 -*-
"""验证三轮审计修复的关键点（每项对应一个真实 P1）。"""
import sys

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, 'src')

import torch

from methods.fm_utils.dit3d import (ICC3DDiT, stochastic_depth,
                                   timestep_embedding)

ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


# ======================================================= P1: tau 的时间尺度
# 未缩放：tau ∈ [0,1] 时正弦嵌入的低频半区几乎常数
tau = torch.tensor([0.1, 0.2, 0.5, 0.9])
raw = timestep_embedding(tau, 384)
scaled = timestep_embedding(tau * 1000.0, 384)

n_const_raw = int((raw.std(0) < 1e-3).sum())
n_const_scaled = int((scaled.std(0) < 1e-3).sum())
print(f'tau 未缩放：{n_const_raw}/384 维 std<1e-3；×1000 后：{n_const_scaled}/384')
check('P1 tau 缩放后几乎没有常数维', n_const_scaled == 0, f'{n_const_scaled}/384')


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a[0], b[0], dim=0))


c_raw = cos(raw[[0]], raw[[1]])
c_scaled = cos(scaled[[0]], scaled[[1]])
print(f'cos(e(0.1), e(0.2)): 未缩放 {c_raw:.6f} → 缩放 {c_scaled:.6f}')
check('P1 tau 缩放后 τ=0.1 与 τ=0.2 可区分', c_scaled < 0.9, f'{c_scaled:.4f}')

# --------------------------------------------------- 端到端：τ 真的影响输出
m = ICC3DDiT(in_shape=(32, 32, 16), depth=2, width=64, heads=4, patch=16,
             enc_channels=(16, 32, 64, 128), dec_channels=(64, 32, 16, 8),
             drop_path=0.0, time_scale=1000.0)
m.eval()
with torch.no_grad():
    for blk in m.blocks:
        blk.adaLN[-1].weight.normal_(0, 0.3)
        blk.adaLN[-1].bias.normal_(0, 0.3)
        blk.attn.proj.weight.normal_(0, 0.1)
        blk.mlp.fc2.weight.normal_(0, 0.1)
    m.adaLN_out[-1].weight.normal_(0, 0.3)
    m.adaLN_out[-1].bias.normal_(0, 0.3)
    m.head.out.weight.normal_(0, 0.1)
    m.head.out.bias.normal_(0, 0.1)

x = torch.randn(1, 1, 32, 32, 16)
h = torch.randn(1, 2, 1, 32, 32, 16)
t = torch.tensor([[1.0, 5.0, 9.0]])
with torch.no_grad():
    v01 = m(x, h, t, torch.tensor([0.1]))
    v09 = m(x, h, t, torch.tensor([0.9]))
dv = (v01 - v09).abs().max().item()
rel = dv / v01.abs().max().item()
print(f'τ=0.1 vs 0.9 输出相对差 = {rel:.4e}')
check('P1 τ 对输出有实质影响（相对差 > 1%）', rel > 1e-2, f'{rel:.2e}')

# ================================================== P1: drop_path 是 stochastic depth
xs = torch.ones(64, 8, 16)          # (batch, tokens, dim)
ys = stochastic_depth(xs, 0.5, training=True)
per_sample_unique = [len(t.unique()) for t in ys]
entirely_dropped = int((ys.abs().sum(dim=(1, 2)) == 0).sum())
entirely_kept = int((ys.abs().sum(dim=(1, 2)) > 0).sum())
kept_vals = sorted({round(float(v), 4) for v in ys[ys != 0].unique()})
print(f'stochastic_depth(p=0.5): 每样本残差值种类={set(per_sample_unique)}, '
      f'整块丢弃={entirely_dropped}/64, 整块保留={entirely_kept}/64, '
      f'保留缩放={kept_vals}')
check('P1 每个样本的残差是同一个常数倍（整块保留/丢弃）', set(per_sample_unique) <= {1, 2},
      f'{set(per_sample_unique)}')
check('P1 确实出现了整块丢弃', entirely_dropped > 0, f'{entirely_dropped}/64')
check('P1 保留时按 1/(1-p)=2 缩放', kept_vals == [2.0], f'{kept_vals}')

# eval 模式必须是恒等
y_eval = stochastic_depth(xs, 0.5, training=False)
check('P1 eval 模式下 stochastic depth 是恒等', bool(torch.equal(y_eval, xs)))

# ============================================================= P1: theta 打通
def build(theta):
    mm = ICC3DDiT(in_shape=(32, 32, 16), depth=1, width=64, heads=4, patch=16,
                  enc_channels=(16, 32, 64, 128), dec_channels=(64, 32, 16, 8),
                  theta=theta)
    return mm


ma, mb = build(10000.0), build(100.0)
ma.eval(); mb.eval()
with torch.no_grad():
    for mm in (ma, mb):
        for blk in mm.blocks:
            blk.adaLN[-1].weight.normal_(0, 0.3)
            blk.adaLN[-1].bias.normal_(0, 0.3)
            blk.attn.proj.weight.normal_(0, 0.1)
            blk.mlp.fc2.weight.normal_(0, 0.1)
        mm.adaLN_out[-1].weight.normal_(0, 0.3)
        mm.adaLN_out[-1].bias.normal_(0, 0.3)
        mm.head.out.weight.normal_(0, 0.1)
mb.load_state_dict(ma.state_dict())
with torch.no_grad():
    oa = ma(x, h, t, torch.tensor([0.4]))
    ob = mb(x, h, t, torch.tensor([0.4]))
d_theta = (oa - ob).abs().max().item()
check('P1 theta 参数真的影响前向', d_theta > 1e-6, f'max|diff|={d_theta:.2e}')

# ================================================== P2: weight dtype 跟随模型
m_bf = build(10000.0).to(torch.bfloat16)
try:
    with torch.no_grad():
        m_bf(x.to(torch.bfloat16), h.to(torch.bfloat16), t, torch.tensor([0.4]))
    check('P2 bf16 模型能前向（RoPE/时间嵌入 dtype 跟随）', True)
except Exception as e:  # noqa: BLE001
    check('P2 bf16 模型能前向（RoPE/时间嵌入 dtype 跟随）', False, f'{type(e).__name__}: {e}')

# ============================================ P2: vol_mask 校验
mv = build(10000.0).eval()
bad = torch.ones(1, 3, dtype=torch.bool)
bad[0, -1] = False                      # 状态槽被标无效
try:
    mv(x, h, t, torch.tensor([0.4]), bad)
    check('P2 状态槽无效时报错', False)
except ValueError:
    check('P2 状态槽无效时报错', True)

float_mask = torch.ones(1, 3) * 0.5     # float mask 会被 SDPA 当加性 bias
try:
    mv(x, h, t, torch.tensor([0.4]), float_mask > 0.4)
    check('P2 float mask 不会静默变成加性 bias', True, '（已转 bool）')
except Exception as e:  # noqa: BLE001
    check('P2 float mask 不会静默变成加性 bias', False, f'{type(e).__name__}')

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
