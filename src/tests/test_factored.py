# -*- coding: utf-8 -*-
"""设计 B（因式分解时空注意力）的单元测试。

覆盖六类：
  1. RoPE 的通用分块：``apply_rope_nd`` 与 ``apply_rope_4d`` 在等分时必须逐位相等
  2. 相对位置性质：平移时间轴不改变点积（含小数的"周数/4"位置）
  3. 掩码：padding 体积的内容不能影响真实 token，但真实历史必须能影响状态
  4. 结构性质：时间注意力的序列维是 V+1、空间是 N；时间轴 32 个频率对
  5. ★ V=0 时 factored 与 full 逐位等价（最强的 reshape 正确性检查）
  6. 接线：ICCFlow / train.build_model / eval.build_model 都能建出 factored，
     且 VolDiT 预训练能加载进 factored 并保持"时间门控=0"

**注意**：不能拿"模型输出"做等价性比较。``ConvHead`` 末层零初始化让初速度
``v ≡ 0``，两个模型会都输出全 0，测试会假通过。必须比较 **block 栈的输出 z**。
"""
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

import torch

from methods.fm_utils.dit3d import (ATTENTION_LAYOUTS, DiTBlock, FactoredDiTBlock,
                                    ICC3DDiT, space_chunks)
from methods.fm_utils.rope import (apply_rope_4d, apply_rope_nd, build_positions,
                                   rope_frequencies)

ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


def close(a, b, tol=1e-6):
    # full 的 block 输出是 (B, (V+1)*N, d)，factored 是 (B, V+1, N, d)；
    # 统一展平再比，否则 allclose 会靠广播"通过"（形状不同也算通过）。
    return bool(torch.allclose(a.reshape(a.shape[0], -1, a.shape[-1]),
                               b.reshape(b.shape[0], -1, b.shape[-1]),
                               atol=tol, rtol=0))


torch.manual_seed(0)

# ============================================================ 1) RoPE 分块
print('--- 1) apply_rope_nd 与 apply_rope_4d 一致 ---')
b, h_, n, dh = 2, 6, 37, 64
q = torch.randn(b, h_, n, dh)
k = torch.randn(b, h_, n, dh)
pos4 = torch.rand(n, 4) * 8.0
r4 = apply_rope_4d(q, k, pos4, theta=10000.0)
rnd = apply_rope_nd(q, k, pos4, [16, 16, 16, 16], theta=10000.0)
check('等分 [16,16,16,16] 与 apply_rope_4d 逐位相同',
      close(r4[0], rnd[0], 0) and close(r4[1], rnd[1], 0))

rt = apply_rope_nd(q, k, pos4[:, 0:1], [64], theta=10000.0)
check('时间单轴 [64] 可运行', rt[0].shape == q.shape)
rs = apply_rope_nd(q, k, pos4[:, 1:4], [32, 16, 16], theta=10000.0)
check('空间 [32,16,16] 可运行', rs[0].shape == q.shape)

check('时间轴 32 个频率对', rope_frequencies(64).numel() == 32)
check('时间频率分辨率是 4D 合并的 4 倍',
      rope_frequencies(64).numel() == 4 * rope_frequencies(16).numel())

for bad, why in (([64, 8], 'sum != head_dim'), ([63], 'odd chunk'),
                 ([32, 8], 'sum 40 != 64')):
    try:
        apply_rope_nd(q, k, torch.zeros(n, len(bad)), bad)
        check(f'非法分块 {bad} 报错（{why}）', False)
    except ValueError:
        check(f'非法分块 {bad} 报错（{why}）', True)

check('space_chunks(64) == (32,16,16)', space_chunks(64) == (32, 16, 16))
check('space_chunks 和为 head_dim', sum(space_chunks(64)) == 64)

# ============================================================ 2) 相对位置
print('\n--- 2) 旋转的相对位置性质（含小数时间）---')
torch.manual_seed(1)
pos_t = torch.tensor([[0.0], [3.25], [10.75], [16.0]])   # 周/4，带小数
qt, kt = torch.randn(1, 1, 4, 64), torch.randn(1, 1, 4, 64)
qa, ka = apply_rope_nd(qt, kt, pos_t, [64])
qb, kb = apply_rope_nd(qt, kt, pos_t + 5.0, [64])        # 整体平移时间
dot_a = (qa * ka).sum(-1)
dot_b = (qb * kb).sum(-1)
check('时间轴整体平移不改变点积（相对位置）',
      close(dot_a, dot_b, 1e-5), f'max|diff|={float((dot_a - dot_b).abs().max()):.2e}')

q1, k1 = torch.randn(1, 1, 1, 64), torch.randn(1, 1, 1, 64)
p1 = apply_rope_nd(q1, k1, torch.tensor([[3.0]]), [64])[0]
p2 = apply_rope_nd(q1, k1, torch.tensor([[3.5]]), [64])[0]
check('3.0 周与 3.5 周产生不同旋转（不规则采样有意义）',
      not close(p1, p2, 1e-7), f'max|diff|={float((p1 - p2).abs().max()):.3e}')

# ============================================================ 3) 掩码
print('\n--- 3) padding 体积被屏蔽 ---')
torch.manual_seed(2)
model = FactoredDiTBlock(dim=256, heads=4, mlp_ratio=4.0, dropout=0.0,
                         drop_path=0.0).eval()
with torch.no_grad():                      # 打开门控，让分支真的起作用
    model.adaLN[-1].weight.normal_(0, 0.02)
    model.adaLN[-1].bias.normal_(0, 0.02)
z = torch.randn(1, 4, 9, 256)              # V+1=4 个体积，N=9
cond = torch.randn(1, 256)
pos_t = torch.tensor([[[0.0], [2.0], [5.0], [9.0]]])
pos_s = torch.randn(9, 3)
mask_drop = torch.tensor([[True, True, False, True]])   # 第 3 个体积是 padding

with torch.no_grad():
    o_a = model(z, cond, pos_t, pos_s, mask_drop)
    # **同一个 mask**，只改 padding 体积的内容
    z2 = z.clone()
    z2[:, 2] = torch.randn_like(z2[:, 2]) * 5.0
    o_b = model(z2, cond, pos_t, pos_s, mask_drop)
real = [0, 1, 3]
check('padding 体积的内容不影响真实 token',
      close(o_a[:, real], o_b[:, real], 1e-6),
      f'max|diff|={float((o_a[:, real] - o_b[:, real]).abs().max()):.2e}')

# 反向对照：改真实历史必须影响状态 -> 证明 mask 没把所有东西挡掉
with torch.no_grad():
    z3 = z.clone()
    z3[:, 0] = torch.randn_like(z3[:, 0]) * 5.0
    o_c = model(z3, cond, pos_t, pos_s, mask_drop)
check('改真实历史会影响状态 token（mask 没过度屏蔽）',
      not close(o_a[:, -1], o_c[:, -1], 1e-7),
      f'max|diff|={float((o_a[:, -1] - o_c[:, -1]).abs().max()):.3e}')

# ============================================================ 4) 结构性质
print('\n--- 4) 注意力连通性（结构保证，不靠学）---')
check('head_dim = 64（dim 256 / heads 4）', model.dh == 64, f'{model.dh}')
check('时间分支只用 1 个 RoPE 轴', model.time_chunks == (64,), f'{model.time_chunks}')
check('空间分支用 3 个 RoPE 轴', model.space_chunks == (32, 16, 16),
      f'{model.space_chunks}')
check('空间分块和为 head_dim', sum(model.space_chunks) == model.dh)

captured = {}
hs = [model.attn_t.register_forward_pre_hook(
          lambda m, a: captured.__setitem__('t', tuple(a[0].shape))),
      model.attn_s.register_forward_pre_hook(
          lambda m, a: captured.__setitem__('s', tuple(a[0].shape)))]
with torch.no_grad():
    model(z, cond, pos_t, pos_s, mask_drop)
for hh in hs:
    hh.remove()
check('时间 attention 的序列维 = V+1', captured['t'] == (1 * 9, 4, 256),
      f"{captured['t']}")
check('空间 attention 的序列维 = N', captured['s'] == (1 * 4, 9, 256),
      f"{captured['s']}")

# ============================================================ 5) 等价性
print('\n--- 5) ★ 等价性与因式分解语义 ---')
torch.manual_seed(3)
full = ICC3DDiT(in_shape=(96, 96, 64), in_ch=1, patch=16, depth=1,
                width=256, heads=4, drop_path=0.0, attn_layout='full').eval()
fact = ICC3DDiT(in_shape=(96, 96, 64), in_ch=1, patch=16, depth=1,
                width=256, heads=4, drop_path=0.0, attn_layout='factored').eval()

# 把 factored 的 attn_s / mlp / adaLN 与 full 对齐，时间门控置 0
with torch.no_grad():
    # ⚠️ 必须先随机化 full 的 adaLN 门控。新建模型的 adaLN 是**零初始化**，
    # 若直接拷贝，两个 block 都退化成恒等映射，"等价"会变成"恒等等于恒等"
    # —— 一个永远通过的假测试。
    full.blocks[0].adaLN[-1].weight.normal_(0, 0.05)
    full.blocks[0].adaLN[-1].bias.normal_(0, 0.05)
    sd_full = full.state_dict()
    sd_fact = fact.state_dict()
    for kk, vv in sd_full.items():
        if kk.endswith(('.adaLN.1.weight', '.adaLN.1.bias')):
            continue                      # adaLN 需要 6 -> 9 扩展，下面单独处理
        if kk.startswith('blocks.'):
            # attn -> attn_s，mlp / 其它同名直搬
            tgt = kk.replace('.attn.', '.attn_s.')
            if tgt in sd_fact and tuple(sd_fact[tgt].shape) == tuple(vv.shape):
                sd_fact[tgt] = vv.clone()
        else:
            sd_fact[kk] = vv.clone()
    qd = sd_full['blocks.0.adaLN.1.weight'].shape[0] // 6
    w = sd_full['blocks.0.adaLN.1.weight']
    bb = sd_full['blocks.0.adaLN.1.bias']
    sd_fact['blocks.0.adaLN.1.weight'] = torch.cat(
        [torch.zeros(3 * qd, qd), w[0:3 * qd], w[3 * qd:6 * qd]], 0)
    sd_fact['blocks.0.adaLN.1.bias'] = torch.cat(
        [torch.zeros(3 * qd), bb[0:3 * qd], bb[3 * qd:6 * qd]], 0)
    fact.load_state_dict(sd_fact)

# 自检：MLP 和 attn 都必须真的搬过来了，否则等价性测试没有意义
with torch.no_grad():
    check('MLP 权重确实从 full 拷贝（否则等价性无意义）',
          bool(torch.equal(fact.blocks[0].mlp.fc1.weight,
                           full.blocks[0].mlp.fc1.weight)))
    check('空间注意力权重确实从 full 拷贝',
          bool(torch.equal(fact.blocks[0].attn_s.qkv.weight,
                           full.blocks[0].attn.qkv.weight)))

with torch.no_grad():
    gs_f = float(fact.blocks[0].adaLN[-1].weight[5 * qd:6 * qd].abs().max())
    gt_f = float(fact.blocks[0].adaLN[-1].weight[2 * qd:3 * qd].abs().max())
check('拷贝后的空间门控非 0（等价性测试才有意义）', gs_f > 0, f'{gs_f:.2e}')
check('时间门控为 0（factored 退化成纯空间）', gt_f == 0.0, f'{gt_f:.2e}')

# --- 5a) 位置全置零时，两种 layout 必须逐位相等
#      （这样 RoPE 变成恒等，分块差异消失；剩下的是纯 reshape/attention plumbing）
import methods.fm_utils.dit3d as D3  # noqa: E402
_orig_build = D3.build_positions


def _zero_pos(grid, times, *, dt0=4.0):
    p = _orig_build(grid, times, dt0=dt0)
    return torch.zeros_like(p)


D3.build_positions = _zero_pos

cap = {}


def _snap_full(m, i, o):
    cap['full'] = o.detach().clone()


def _snap_fact(m, i, o):
    cap['fact'] = o.detach().clone()


hc = [full.blocks[-1].register_forward_hook(_snap_full),
      fact.blocks[-1].register_forward_hook(_snap_fact)]
x = torch.randn(1, 1, 96, 96, 64)
hist0 = torch.randn(1, 0, 1, 96, 96, 64)          # V=0：只有状态自己
times0 = torch.tensor([[8.0]])
tau, vm0 = torch.tensor([0.5]), torch.ones(1, 1, dtype=torch.bool)
try:
    with torch.no_grad():
        full(x, hist0, times0, tau, vm0)
        fact(x, hist0, times0, tau, vm0)
finally:
    D3.build_positions = _orig_build
    for hh in hc:
        hh.remove()

zf, zk = cap['full'], cap['fact']
check('block 输出非退化（不是全 0，否则比较无意义）',
      float(zf.abs().max()) > 1e-6, f'|z|max={float(zf.abs().max()):.3e}')
check('★ 位置全零 + V=0 时 factored 与 full 逐位相等（reshape 正确）',
      close(zf, zk, 2e-5),
      f'max|diff|={float((zf.reshape(1, -1, 256) - zk.reshape(1, -1, 256)).abs().max()):.2e}')

def branch_vectors(block, cond, dim):
    """取出 factored block 的 (shift, scale, gate) 三组，共 9 个向量。

    顺序是 ``[time, space, mlp]``，每组 ``[shift, scale, gate]`` —— 这个顺序
    和 ``FactoredDiTBlock.forward`` 里的 ``chunk(9, dim=-1)`` 一致。
    直接用下标 ``weight[i*d:(i+1)*d]`` 很容易把 scale 当成 gate，所以包一层。
    """
    with torch.no_grad():
        out = block.adaLN(cond).chunk(9, dim=-1)
    return {name: {'shift': out[3 * i], 'scale': out[3 * i + 1],
                   'gate': out[3 * i + 2]}
            for i, name in enumerate(('time', 'space', 'mlp'))}


def set_branch_weights(block, dim, branch: str, which: str, std: float | None):
    """把某一分支的某一组（shift/scale/gate）的最后一层权重设成 0 或随机。"""
    idx = {'time': 0, 'space': 1, 'mlp': 2}[branch] * 3 + \
        {'shift': 0, 'scale': 1, 'gate': 2}[which]
    lo = block.adaLN[-1].weight.shape[0] // 9 * idx
    hi = block.adaLN[-1].weight.shape[0] // 9 * (idx + 1)
    with torch.no_grad():
        if std is None:
            block.adaLN[-1].weight[lo:hi].zero_()
            block.adaLN[-1].bias[lo:hi].zero_()
        else:
            block.adaLN[-1].weight[lo:hi].normal_(0, std)
            block.adaLN[-1].bias[lo:hi].normal_(0, std)


# --- 5b) 因式分解语义：时间门控为 0 时，各体积互不交互
#      即「一起跑 2 个体积」的每个体积输出 == 「单独跑那个体积」的输出
block = fact.blocks[0]
set_branch_weights(block, 256, 'time', 'gate', None)   # 明确关掉时间门控
z2 = torch.randn(1, 2, 9, 256)
cond = torch.randn(1, 256)
pt2 = torch.tensor([[[0.0], [4.0]]])
ps = torch.randn(9, 3)
vm2 = torch.ones(1, 2, dtype=torch.bool)
with torch.no_grad():
    both = block(z2, cond, pt2, ps, vm2)                    # (1,2,9,256)
    solo0 = block(z2[:, 0:1], cond, pt2[:, 0:1], ps, vm2[:, 0:1])
    solo1 = block(z2[:, 1:2], cond, pt2[:, 1:2], ps, vm2[:, 1:2])
# 不同 batch 形状会让归约顺序变化，所以用 1e-5 而不是 0
check('时间门控为 0 时体积互不交互（体积0）',
      close(both[:, 0], solo0[:, 0], 1e-5),
      f'max|diff|={float((both[:, 0] - solo0[:, 0]).abs().max()):.2e}')
check('时间门控为 0 时体积互不交互（体积1）',
      close(both[:, 1], solo1[:, 0], 1e-5),
      f'max|diff|={float((both[:, 1] - solo1[:, 0]).abs().max()):.2e}')

# --- 5c) 时间门控一旦打开，体积之间必须开始交互
#      门控要设得足够大，否则效应和浮点噪声同量级，测试会退化成"碰巧通过"
set_branch_weights(block, 256, 'time', 'gate', 0.5)
with torch.no_grad():
    both_t = block(z2, cond, pt2, ps, vm2)
    solo0_t = block(z2[:, 0:1], cond, pt2[:, 0:1], ps, vm2[:, 0:1])
d_inter = float((both_t[:, 0] - solo0_t[:, 0]).abs().max())
check('时间门控打开后体积显著交互（证明时间轴真的在工作）',
      d_inter > 1e-3, f'max|diff|={d_inter:.3e}')

# 顺便验证门控索引没有串位：只打开 time.gate，time 的 shift/scale 必须仍为 0
for which in ('shift', 'scale', 'gate'):
    set_branch_weights(block, 256, 'time', which, None)
set_branch_weights(block, 256, 'time', 'gate', 0.5)
vecs = branch_vectors(block, cond, 256)
check('只开 time.gate：time.gate 非 0',
      float(vecs['time']['gate'].abs().max()) > 0,
      f'{float(vecs["time"]["gate"].abs().max()):.2e}')
check('只开 time.gate：time.shift 仍为 0（索引没串位）',
      float(vecs['time']['shift'].abs().max()) == 0.0,
      f'{float(vecs["time"]["shift"].abs().max()):.2e}')
check('只开 time.gate：time.scale 仍为 0（索引没串位）',
      float(vecs['time']['scale'].abs().max()) == 0.0,
      f'{float(vecs["time"]["scale"].abs().max()):.2e}')
check('只开 time.gate：space 分支不受影响',
      float(vecs['space']['gate'].abs().max()) > 0,
      f'{float(vecs["space"]["gate"].abs().max()):.2e}')

# ============================================================ 6) 接线
print('\n--- 6) 接线：ICCFlow / train / eval / 预训练 ---')
from methods.icc_flow import ICCFlow  # noqa: E402

flow = ICCFlow(in_shape=(96, 96, 64), in_ch=1, patch=16,
               enc_channels=(32, 64, 128, 256), dec_channels=(128, 64, 32, 16),
               depth=1, width=256, heads=4, attn_layout='factored')
check('ICCFlow 接受 attn_layout=factored', flow.net.attn_layout == 'factored')
check('ICCFlow 的 blocks 是 FactoredDiTBlock',
      isinstance(flow.net.blocks[0], FactoredDiTBlock))

try:
    ICCFlow(in_shape=(96, 96, 64), patch=16, depth=1, width=64, heads=4,
            enc_channels=(32, 64, 128, 256), dec_channels=(128, 64, 32, 16),
            attn_layout='nonsense')
    check('非法 attn_layout 报错', False)
except ValueError:
    check('非法 attn_layout 报错', True)

check('ATTENTION_LAYOUTS == {full, factored}',
      set(ATTENTION_LAYOUTS) == {'full', 'factored'})

import yaml  # noqa: E402
cfg = yaml.safe_load((REPO / 'configs' / 'lumiere.yaml').read_text(encoding='utf-8'))
check('configs/lumiere.yaml 有 attn_layout 键', 'attn_layout' in cfg,
      f"= {cfg.get('attn_layout')!r}")

import eval as eval_mod    # noqa: E402
import train as train_mod  # noqa: E402

small = dict(cfg, depth=1, width=256, heads=4, patch=4,
             in_shape=[32, 32, 16], attn_layout='factored',
             enc_channels=[32, 64], dec_channels=[32, 16])
m_tr = train_mod.build_model(small)
check('train.build_model 透传 attn_layout',
      getattr(m_tr.net, 'attn_layout', None) == 'factored')
m_ev = eval_mod.build_model(small)
check('eval.build_model 透传 attn_layout',
      getattr(m_ev.net, 'attn_layout', None) == 'factored')
check('train.build_model_empty_keys 含 attn_layout',
      'attn_layout' in train_mod.build_model_empty_keys())

def find_voldit_ckpt() -> Path | None:
    """找 VolDiT-XS 权重：$VOLDIT_CKPT → <repo>/weights/ → <repo>/../_ckpt/ → <cwd>/_ckpt/."""
    cands = []
    env = os.environ.get('VOLDIT_CKPT')
    if env:
        cands.append(Path(env))
    cands += [
        REPO / 'weights' / 'voldit_xs_luna.pth',
        REPO.parent / '_ckpt' / 'voldit_xs_luna.pth',
        REPO.parent / 'weights' / 'voldit_xs_luna.pth',
        Path.cwd() / '_ckpt' / 'voldit_xs_luna.pth',
    ]
    for c in cands:
        if c.is_file():
            return c
    return None


CK = find_voldit_ckpt()
if CK is not None:
    from utils.pretrained import load_voldit_blocks  # noqa: E402
    m = ICCFlow(in_shape=(96, 96, 64), in_ch=1, patch=16,
                enc_channels=(32, 64, 128, 256), dec_channels=(128, 64, 32, 16),
                depth=6, width=384, heads=6, drop_path=0.0,
                attn_layout='factored')
    rep = load_voldit_blocks(m, CK, verbose=False)
    check('VolDiT 加载进 factored：0 block missing', not rep['block_missing'])
    check('VolDiT 加载进 factored：layout 记录正确', rep['layout'] == 'factored')
    w = m.net.blocks[0].adaLN[-1].weight
    dd = w.shape[0] // 9
    check('★ 时间门控权重为 0（初始化时等价于纯空间 block）',
          float(w[2 * dd:3 * dd].abs().max()) == 0.0,
          f'{float(w[2 * dd:3 * dd].abs().max()):.2e}')
    check('空间门控权重非 0（真的搬过来了）',
          float(w[5 * dd:6 * dd].abs().max()) > 0,
          f'{float(w[5 * dd:6 * dd].abs().max()):.2e}')
    check('MLP 门控权重非 0', float(w[8 * dd:9 * dd].abs().max()) > 0)
    with torch.no_grad():
        o = m.net(torch.randn(1, 1, 96, 96, 64), torch.randn(1, 2, 1, 96, 96, 64),
                  torch.tensor([[0.0, 8.0, 16.0]]), torch.tensor([0.5]),
                  torch.ones(1, 3, dtype=torch.bool))
    check('加载后 forward 有限', bool(torch.isfinite(o).all()))
else:
    print('[SKIP] 没有 VolDiT ckpt，跳过预训练接线测试')

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
