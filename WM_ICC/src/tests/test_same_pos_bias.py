# -*- coding: utf-8 -*-
"""设计 C（同位置跨时间 bias）的单元测试。

设计要点（docs/EXPERIMENT_PLAN.md §5）
-------------------------------------
给"同一空间位置、不同访视"这对关系一个**可学的直接加分**：

    score(i,j) += b_h · 1[(d,h,w) 相同 且 体积不同]

**只加在「历史↔历史」上**（`both_hist`），因此状态 token 作为 query 时
bias 恒为 0 —— 数学上不可能加剧"状态→最近扫描"的恒等塌缩。

覆盖七类：
  1. 掩码结构：只有历史↔历史、同位置、不同体积；状态行/列全 0；稀疏度
  2. bias=0 时与无 bias 模型**逐位相同**（零开销等价性）
  3. bias≠0 时历史区显著变化，状态区只被**间接**影响（量级小一个数量级）
  4. 参数化：none/global/head/layer_head 的参数个数
  5. 与 factored 布局互斥（重复先验，构造时 raise）
  6. 缓存：mask 与 τ 无关，同一 (V, device) 复用同一张量
  7. 接线：ICCFlow / train.build_model / eval.build_model / config / 训练一步

**三个必须避开的假通过陷阱**（写这文件时实际踩过）：
  a) 新建模型的 adaLN 门控**零初始化**，attention 分支完全不贡献
     -> 不打开门控就量不出 bias 的任何效应，梯度也是 0。
  b) `ConvHead` 末层**零初始化**，模型输出恒为 v≡0
     -> 不能拿模型输出做比较，要比较 block 栈的输出 z。
  c) 即使打开了 block 门控，`out.sum().backward()` 也会被 ConvHead 的零权重
     挡住 -> 查 bias 梯度前要先把 ConvHead 打开。
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

import torch

from methods.fm_utils.dit3d import (SAME_POS_MODES, ICC3DDiT,
                                    build_same_pos_mask)

ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


def close(a, b, tol=1e-6):
    return bool(torch.allclose(a, b, atol=tol, rtol=0))


SHAPE = (96, 96, 64)
GRID = (6, 6, 4)
N = 144


# ==================================================== 1) 掩码结构
print('--- 1) same_pos_mask 结构 ---')
check('SAME_POS_MODES 含四种',
      set(SAME_POS_MODES) == {'none', 'global', 'head', 'layer_head'},
      f'{SAME_POS_MODES}')

for n_vol in (1, 2, 3, 4, 7):
    m = build_same_pos_mask(GRID, n_vol)
    k = n_vol * N
    v = n_vol - 1
    expect = v * (v - 1) * N if v >= 2 else 0
    check(f'V+1={n_vol}: 形状 {k}x{k}', tuple(m.shape) == (k, k))
    check(f'V+1={n_vol}: 1 的个数 = {expect}', int(m.sum()) == expect,
          f'{int(m.sum())}')
    state = m[v * N:] if v >= 1 else m
    check(f'V+1={n_vol}: 状态行全 0（不可能加剧恒等塌缩）',
          int(state.sum()) == 0, f'{int(state.sum())}')
    check(f'V+1={n_vol}: 状态列全 0', int(m[:, v * N:].sum()) == 0)

m3 = build_same_pos_mask(GRID, 4)          # V=3
check('对称', bool(torch.equal(m3, m3.t())))
check('对角线为 0（不同体积才加）', int(m3.diagonal().sum()) == 0)
sparsity = int(m3.sum()) / m3.numel()
check('稀疏度 ≈ 0.26%（V=3, K=576）', abs(sparsity - 864 / 576 ** 2) < 1e-9,
      f'{sparsity:.4%}')

# 抽查两对：同位置跨体积 = 1；同体积不同位置 = 0；历史 vs 状态 = 0
pos, blk = 5, lambda i, k_: (i * N + k_)
i_h0, i_h1 = blk(0, pos), blk(1, pos)
i_same_vol_other_pos = blk(0, pos + 1)
i_state = blk(3, pos)
check('同位置跨体积 -> 1', bool(m3[i_h0, i_h1]))
check('同体积不同位置 -> 0', not bool(m3[i_h0, i_same_vol_other_pos]))
check('历史 vs 状态 -> 0', not bool(m3[i_h0, i_state]))

# ==================================================== 4) 参数化（先做，后面要用）
print('\n--- 4) 参数化 ---')


def make(mode, depth=2, width=256, heads=4, seed=0):
    torch.manual_seed(seed)
    return ICC3DDiT(in_shape=SHAPE, in_ch=1, patch=16, depth=depth, width=width,
                    heads=heads, drop_path=0.0, same_pos_bias=mode)


n_base = sum(p.numel() for p in make('none').parameters())
for mode, expect in (('global', 1), ('head', 4), ('layer_head', 8)):
    m = make(mode)
    extra = sum(p.numel() for p in m.parameters()) - n_base
    check(f'{mode}: 额外参数 = {expect}', extra == expect, f'{extra}')


def open_gates(model, scale=0.05):
    """打开所有 adaLN 门控 + ConvHead（否则两个零初始化会让测量假通过）。"""
    with torch.no_grad():
        for blk in model.blocks:
            blk.adaLN[-1].weight.normal_(0, scale)
            blk.adaLN[-1].bias.normal_(0, scale)
        for p in model.head.parameters():
            p.normal_(0, 0.02)


def block_out(model, x, hist, times, tau, vm):
    """捕获 block 栈输出（模型输出恒为 0，不能用来比较）。"""
    cap = {}
    hk = model.blocks[-1].register_forward_hook(
        lambda m, i, o: cap.__setitem__('z', o.detach().clone()))
    with torch.no_grad():
        model(x, hist, times, tau, vm)
    hk.remove()
    return cap['z']


torch.manual_seed(7)
x = torch.randn(1, 1, *SHAPE)
hist = torch.randn(1, 3, 1, *SHAPE)
times = torch.tensor([[0.0, 4.0, 9.0, 15.0]])
tau, vm = torch.tensor([0.5]), torch.ones(1, 4, dtype=torch.bool)

# ==================================================== 2) bias=0 等价性
print('\n--- 2) bias=0 时与无 bias 模型逐位相同 ---')
base = make('none').eval()
head = make('head').eval()
open_gates(base)
open_gates(head)
with torch.no_grad():
    # 权重对齐：head 除了 same_pos_bias 之外完全等于 base
    sd = head.state_dict()
    for k, v in base.state_dict().items():
        if k in sd:
            sd[k] = v.clone()
    head.load_state_dict(sd)
check('head 模型的 bias 初始为 0',
      float(head.same_pos_bias.abs().max()) == 0.0)

zb = block_out(base, x, hist, times, tau, vm)
zh = block_out(head, x, hist, times, tau, vm)
check('block 输出非退化（不是全 0，否则等价性无意义）',
      float(zb.abs().max()) > 1e-6, f'|z|max={float(zb.abs().max()):.3e}')
# bias 打开后走的是显式 softmax（不是 SDPA），两者在 fp32 下有 ~1e-7 的
# 舍入差，所以用 1e-6 容差而不是"逐位"。
check('★ bias=0 时两种模型的 block 输出数值相同（1e-6）',
      close(zb, zh, 1e-6), f'max|diff|={float((zb - zh).abs().max()):.2e}')

# ==================================================== 3) bias≠0 的效应范围
print('\n--- 3) bias≠0：历史直接受影响，状态只被间接影响 ---')
with torch.no_grad():
    head.same_pos_bias.normal_(0, 2.0)
zb = block_out(base, x, hist, times, tau, vm)
zh = block_out(head, x, hist, times, tau, vm)
d_hist = float((zb[:, :-N] - zh[:, :-N]).abs().max())
d_state = float((zb[:, -N:] - zh[:, -N:]).abs().max())
check('历史 token 显著变化', d_hist > 1e-4, f'{d_hist:.3e}')
check('状态 token 也变了（通过第 2 层间接影响）', d_state > 0, f'{d_state:.3e}')
check('状态区的变化比历史区小一个数量级以上（符合"只间接"的设计）',
      d_state < d_hist / 10, f'state={d_state:.3e} hist={d_hist:.3e}')

# 深度 1 时状态区必须**完全不变**（第 1 层里所有 token 从同一份输入并行更新）
print('\n--- 3b) 深度 1 时状态区完全不变（结构性质）---')
base1 = make('none', depth=1).eval()
head1 = make('head', depth=1).eval()
open_gates(base1)
open_gates(head1)
with torch.no_grad():
    sd = head1.state_dict()
    for k, v in base1.state_dict().items():
        if k in sd:
            sd[k] = v.clone()
    head1.load_state_dict(sd)
    head1.same_pos_bias.normal_(0, 2.0)
zb1 = block_out(base1, x, hist, times, tau, vm)
zh1 = block_out(head1, x, hist, times, tau, vm)
check('深度 1：历史区变化', float((zb1[:, :-N] - zh1[:, :-N]).abs().max()) > 1e-4)
check('★ 深度 1：状态区不变（bias 状态行恒为 0；1e-6 容差含 SDPA 舍入差）',
      close(zb1[:, -N:], zh1[:, -N:], 1e-6),
      f'max|diff|={float((zb1[:, -N:] - zh1[:, -N:]).abs().max()):.2e}')

# ==================================================== 4b) 梯度到达 bias
print('\n--- 4b) 梯度能到达 bias ---')
head.zero_grad()
out = head(x, hist, times, tau, vm)
out.sum().backward()
g = head.same_pos_bias.grad
check('bias 收到梯度', g is not None and float(g.abs().max()) > 0,
      f'{float(g.abs().max()):.3e}' if g is not None else 'None')
# 无 bias 的模型里不该冒出一个同名参数
check('none 模式没有 same_pos_bias 属性值', base.same_pos_bias is None)
check('none 模式的 state_dict 不含 same_pos_bias',
      not any('same_pos_bias' in k for k in base.state_dict()))

# ==================================================== 5) 与 factored 互斥
print('\n--- 5) 与 factored 布局互斥 ---')
try:
    ICC3DDiT(in_shape=SHAPE, in_ch=1, patch=16, depth=1, width=256, heads=4,
             attn_layout='factored', same_pos_bias='head')
    check('factored + same_pos_bias 报错', False)
except ValueError as e:
    check('factored + same_pos_bias 报错', 'redundant' in str(e).lower(), str(e)[:60])

try:
    ICC3DDiT(in_shape=SHAPE, in_ch=1, patch=16, depth=1, width=256, heads=4,
             same_pos_bias='nonsense')
    check('非法 same_pos_bias 报错', False)
except ValueError:
    check('非法 same_pos_bias 报错', True)

# ==================================================== 6) 缓存
print('\n--- 6) mask 缓存与 τ 无关 ---')
m = make('head').eval()
open_gates(m)
_ = m(x, hist, times, tau, vm)
key = (4, x.device)
check('forward 后缓存里有了 (V+1, device) 的 mask', key in m._sp_mask_cache)
first = m._sp_mask_cache[key]
m(x, hist, times, torch.tensor([0.9]), vm)      # 换 τ
check('换 τ 后复用同一个张量（mask 与 τ 无关）',
      m._sp_mask_cache[key] is first)
m(x, hist, times, tau, vm)
check('mask 内容 = build_same_pos_mask 的结果',
      bool(torch.equal(first, build_same_pos_mask(GRID, 4, x.device))))

# ==================================================== 7) 接线
print('\n--- 7) 接线：ICCFlow / train / eval / config ---')
from methods.icc_flow import ICCFlow  # noqa: E402

flow = ICCFlow(in_shape=SHAPE, in_ch=1, patch=16,
               enc_channels=(32, 64, 128, 256), dec_channels=(128, 64, 32, 16),
               depth=1, width=256, heads=4, same_pos_bias='head')
check('ICCFlow 接受 same_pos_bias', flow.net.same_pos_bias_mode == 'head')
check('ICCFlow 的 bias 参数形状 (1, heads)',
      tuple(flow.net.same_pos_bias.shape) == (1, 4))

import yaml  # noqa: E402
cfg = yaml.safe_load((REPO / 'configs' / 'lumiere.yaml').read_text(encoding='utf-8'))
check('configs/lumiere.yaml 有 same_pos_bias 键',
      cfg.get('same_pos_bias') == 'none', f"{cfg.get('same_pos_bias')!r}")

import eval as eval_mod    # noqa: E402
import train as train_mod  # noqa: E402

small = dict(cfg, depth=1, width=256, heads=4, patch=4,
             in_shape=[32, 32, 16], same_pos_bias='head',
             enc_channels=[32, 64], dec_channels=[32, 16])
check('train.build_model 透传 same_pos_bias',
      train_mod.build_model(small).net.same_pos_bias_mode == 'head')
check('eval.build_model 透传 same_pos_bias',
      eval_mod.build_model(small).net.same_pos_bias_mode == 'head')
check('train.build_model_empty_keys 含 same_pos_bias',
      'same_pos_bias' in train_mod.build_model_empty_keys())

# 训练一步：bias 打开时 loss/梯度都得有限
# ⚠️ 必须 depth>=2。depth=1 时 bias 只改历史行，而模型只解码状态行，
#    所以输出**可证明地**不受 bias 影响 -> 梯度恒为 0（这是设计意图，
#    见 3b 的断言）。只有第 2 层起，历史表征的变化才会间接进入状态。
model = ICCFlow(in_shape=(32, 32, 16), in_ch=1, patch=4,
                enc_channels=(32, 64), dec_channels=(32, 16),
                depth=2, width=256, heads=4,
                source_mode='weighted', same_pos_bias='head')
ds = dict(
    history=torch.randn(2, 2, 1, 32, 32, 16),
    times=torch.tensor([[0.0, 6.0, 12.0], [0.0, 3.0, 20.0]]),
    vol_mask=torch.tensor([[True, True, True], [True, True, True]]),
    target=torch.rand(2, 1, 32, 32, 16),
    seg=torch.randint(0, 4, (2, 1, 32, 32, 16)).float(),
)
resp = model.training_step(ds)
check('training_step 在 bias 打开时产出有限损失',
      bool(torch.isfinite(resp['loss'].detach())),
      f"{float(resp['loss'].detach()):.4f}")

# ⚠️ 为什么第 0 步 bias 梯度必为 0：这个模型有**三层串联的零初始化**
#    ① ConvHead 的 `out` 卷积（让初速度 v≡0）
#    ② adaLN_out 末层（让输出调制从恒等起步）
#    ③ 每个 DiTBlock 的 adaLN 门控（让残差分支从 0 起步）
#    任一层为 0 都会把到 bias 的梯度精确截断。所以要验证"bias 可训练"，
#    必须先模拟"零初始化已暖机"的状态。
resp['loss'].backward()
g0 = model.net.same_pos_bias.grad
check('第 0 步 bias 梯度为 0（三层零初始化挡住，属预期）',
      g0 is None or float(g0.abs().max()) == 0.0,
      f'{0.0 if g0 is None else float(g0.abs().max()):.2e}')


def warm_up_zero_inits(m, scale=0.05):
    """模拟训练若干步后三层零初始化已脱离 0 的状态。"""
    with torch.no_grad():
        for blk in m.net.blocks:
            blk.adaLN[-1].weight.normal_(0, scale)
            blk.adaLN[-1].bias.normal_(0, scale)
        m.net.adaLN_out[-1].weight.normal_(0, scale)
        m.net.adaLN_out[-1].bias.normal_(0, scale)
        for p in m.net.head.parameters():
            p.normal_(0, scale)


warm_up_zero_inits(model)
model.zero_grad(set_to_none=True)
resp = model.training_step(ds)
resp['loss'].backward()
g1 = model.net.same_pos_bias.grad
check('★ 零初始化暖机后 bias 拿到非零梯度（确实可训练）',
      g1 is not None and float(g1.abs().max()) > 0,
      f'{float(g1.abs().max()):.3e}' if g1 is not None else 'None')
check('暖机后 loss 仍有限',
      bool(torch.isfinite(resp['loss'].detach())),
      f"{float(resp['loss'].detach()):.4f}")

# 反向对照：depth=1 的模型 bias 梯度**必须**是 0（输出与 bias 无关）
m1 = ICCFlow(in_shape=(32, 32, 16), in_ch=1, patch=4,
             enc_channels=(32, 64), dec_channels=(32, 16),
             depth=1, width=256, heads=4,
             source_mode='weighted', same_pos_bias='head')
warm_up_zero_inits(m1)
m1.zero_grad(set_to_none=True)
r1 = m1.training_step(ds)
r1['loss'].backward()
g_d1 = m1.net.same_pos_bias.grad
check('depth=1 时 bias 梯度恒为 0（输出可证明地与 bias 无关）',
      g_d1 is None or float(g_d1.abs().max()) == 0.0,
      f'{0.0 if g_d1 is None else float(g_d1.abs().max()):.2e}')

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
