# -*- coding: utf-8 -*-
"""VolDiT-XS 预训练初始化：加载器 + train.py 接线 的回归测试。

钉住三件事：
1. 加载器能把 VolDiT-XS 的 60 个 block 张量映射进 ICC3DDiT，0 mismatch
2. block 外的参数（stem/head/t_embed/adaLN_out）**不被覆盖**
3. train.py 的 init_from 键在 config 里、被识别、且能真实灌进去
   （ad_aLN_out 零初始化 ⇒ 初速度 v≡0 仍成立 —— 否则"从恒等起步"这个性质就丢了）

没有 ckpt 时跳过（CI/无权重环境不失败）。
"""
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

# 可移植：从 __file__ 推仓库根，Python 用当前解释器（别写死绝对路径）
REPO = Path(__file__).resolve().parents[2]
PY = sys.executable
sys.path.insert(0, str(REPO / 'src'))

import torch

ok = True


def check(name, cond, extra=''):
    global ok
    print(f'[{"OK " if cond else "FAIL"}] {name} {extra}')
    if not cond:
        ok = False


def find_voldit_ckpt() -> Path | None:
    """找 VolDiT-XS 权重。

    顺序：``$VOLDIT_CKPT`` → ``<repo>/weights/`` → ``<repo>/../_ckpt/`` →
    ``<cwd>/_ckpt/``。后三个是仓库相对路径，所以在服务器上（包内自带
    ``weights/voldit_xs_luna.pth``）能直接找到；本地开发时如果权重在别处，
    设 ``export VOLDIT_CKPT=/path/to/voldit_xs_luna.pth`` 即可。
    找不到就 SKIP，不让测试失败。
    """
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

# ---------------------------------------------------------------- 1) 静态检查
from utils.pretrained import _find_state_dict, build_block_state_dict  # noqa: E402

cfg_keys = (REPO / 'configs' / 'lumiere.yaml').read_text(encoding='utf-8')
check('configs/lumiere.yaml 暴露 init_from 键', 'init_from:' in cfg_keys)

src_keys = (REPO / 'src' / 'train.py').read_text(encoding='utf-8')
check('train.py 读取 init_from', "cfg.get('init_from')" in src_keys)
check('train.py 把 init_from 列入 known keys', "'init_from'," in src_keys)

# ---------------------------------------------------------------- 2) 真实加载
if CK is None:
    print(f'[SKIP] 没找到 VolDiT 权重（试过 $VOLDIT_CKPT 和仓库 weights/），跳过真实加载测试')
    print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
    sys.exit(0 if ok else 1)

from methods.fm_utils.dit3d import ICC3DDiT  # noqa: E402
from utils.pretrained import load_voldit_blocks  # noqa: E402

torch.manual_seed(0)
model = ICC3DDiT(in_shape=(96, 96, 64), in_ch=1, patch=16,
                 depth=6, width=384, heads=6).eval()
before = {k: v.clone() for k, v in model.state_dict().items()}

report = load_voldit_blocks(model, CK, verbose=False)
check('加载 60 个 block 张量', report['loaded'] == 60, f"{report['loaded']}")
check('0 shape mismatch', not report['shape_mismatch'])
check('0 unexpected', not report['unexpected'])
check('block 内无 missing', not report['block_missing'],
      f"{report['block_missing'][:3]}")

after = model.state_dict()
# 2a. block 参数必须被改
changed_blocks = [k for k in after if k.startswith('blocks.')
                  and not torch.equal(after[k], before[k])]
check('block 参数确实被替换', len(changed_blocks) == 60, f'{len(changed_blocks)}/60')

# 2b. block 外的参数必须**完全没变**
outside = [k for k in after if not k.startswith('blocks.')]
untouched = [k for k in outside if torch.equal(after[k], before[k])]
check('stem/head/t_embed/adaLN_out 完全未被覆盖',
      len(untouched) == len(outside), f'{len(untouched)}/{len(outside)}')

# 2c. adaLN_out 仍是零初始化 ⇒ 初速度 v≡0（模型的"恒等起步"性质）
check('adaLN_out 仍为零初始化（v≡0 性质保住）',
      float(model.adaLN_out[-1].weight.detach().abs().max()) == 0.0
      and float(model.adaLN_out[-1].bias.detach().abs().max()) == 0.0)

with torch.no_grad():
    out = model(torch.randn(1, 1, 96, 96, 64), torch.randn(1, 2, 1, 96, 96, 64),
                torch.tensor([[0.0, 8.0, 16.0]]), torch.tensor([0.5]),
                torch.ones(1, 3, dtype=torch.bool))
check('forward 跑通且有限', bool(torch.isfinite(out).all()))
check('加载后初速度仍为 0（从恒等起步）', float(out.abs().max()) == 0.0,
      f'|v|max={float(out.abs().max()):.3e}')

# ---------------------------------------------------------------- 3) 错误路径
# 3a. 宽度不匹配必须明确报错，而不是静默半加载
try:
    m2 = ICC3DDiT(in_shape=(96, 96, 64), in_ch=1, patch=16,
                  depth=6, width=256, heads=4)
    load_voldit_blocks(m2, CK, verbose=False)
    check('宽度不匹配时报错', False)
except RuntimeError as e:
    check('宽度不匹配时报错', 'shape' in str(e).lower() or 'match' in str(e).lower(),
          str(e)[:90])
except Exception as e:  # noqa: BLE001
    check('宽度不匹配时报错', False, f'{type(e).__name__}: {e}')

# 3b. 不存在的文件必须 FileNotFoundError
try:
    load_voldit_blocks(model, 'nope.pth', verbose=False)
    check('文件不存在时报错', False)
except FileNotFoundError:
    check('文件不存在时报错', True)

# 3c. init_from 为空时必须什么都不做
from utils.pretrained import apply_init_from  # noqa: E402
check('init_from 为空时不做事', apply_init_from(model, '') is None)

print('\n' + ('ALL OK' if ok else 'SOME FAILED'))
sys.exit(0 if ok else 1)
