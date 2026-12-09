# -*- coding: utf-8 -*-
"""PSNR / SSIM 与图像导出的单元测试。

锚定的都是**可手算或可自证**的性质：

  · PSNR 的定义就是 10*log10(range^2/mse)，与手算必须逐位一致
  · pred == gt 时 SSIM 必须**恰好 1.0**（不是 0.999），PSNR 必须被 clamp 到有限值
  · SSIM 必须随噪声单调下降
  · 常量图 -> SSIM 1.0（窗口方差为 0 时 c1/c2 保证不除零）
  · ROI 版的 SSIM 必须是 NaN（掩码后是 1-D 向量，空间窗口无意义）
  · PNG 写出后 IHDR 的宽高必须和数组 shape 一致
"""
import sys
import tempfile
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

import numpy as np
import torch

from utils import metrics as M

OK = [0, 0]


def check(name, cond, extra=''):
    OK[1] += 1
    if cond:
        OK[0] += 1
        print(f'[OK ] {name} {extra}')
    else:
        print(f'[FAIL] {name} {extra}')


torch.manual_seed(0)

# ------------------------------------------------------------------ PSNR
g = torch.rand(3, 1, 16, 24, 8)
g = (g - g.min()) / (g.max() - g.min())

ps_self = M.psnr(g, g)
check('自身 PSNR 有限（clamp 1e-12）', bool(torch.isfinite(ps_self).all()),
      f'{ps_self[0].item():.1f} dB')
check('自身 PSNR == 120 dB（10*log10(1/1e-12)）',
      torch.allclose(ps_self, torch.full_like(ps_self, 120.0), atol=1e-4))

p = (g + 0.1 * torch.randn_like(g)).clamp(0, 1)
manual = 10.0 * torch.log10(1.0 / M.mse(p, g))
check('PSNR == 10*log10(1/mse) 手算',
      torch.allclose(M.psnr(p, g), manual, atol=1e-5))

# data_range 的平方进分子
manual2 = 10.0 * torch.log10(4.0 / M.mse(p, g))
check('data_range=2 时 PSNR 高 20*log10(2)=6.02 dB',
      torch.allclose(M.psnr(p, g, data_range=2.0), manual2, atol=1e-5),
      f'差值 {float((M.psnr(p, g, data_range=2.0) - M.psnr(p, g))[0]):.3f} dB')

# ROI 版就是 ROI 的 mse
m = torch.zeros_like(g, dtype=torch.bool)
m[:, :, 4:10, 6:14, 2:6] = True
manual_roi = 10.0 * torch.log10(1.0 / M.mse(p, g, mask=m))
check('ROI PSNR == ROI mse 对应值',
      torch.allclose(M.psnr(p, g, mask=m), manual_roi, atol=1e-5))

# ------------------------------------------------------------------ SSIM
ss_self = M.ssim3d(g, g)
check('自身 SSIM 恰好 1.0',
      bool(torch.allclose(ss_self, torch.ones_like(ss_self), atol=1e-6)),
      f'{ss_self[0].item():.8f}')

prev = 1.1
mono = True
for s in (0.0, 0.02, 0.05, 0.1, 0.3, 0.6):
    q = (g + s * torch.randn_like(g)).clamp(0, 1)
    cur = float(M.ssim3d(q, g)[0])
    if cur > prev + 1e-6:
        mono = False
    prev = cur
check('SSIM 随噪声单调下降', mono, f'最后 {prev:.4f}')

c_same = torch.full_like(g, 0.5)
check('相同的常量图 SSIM == 1.0（方差为 0 也不除零）',
      abs(float(M.ssim3d(c_same, c_same)[0]) - 1.0) < 1e-6,
      f'{float(M.ssim3d(c_same, c_same)[0]):.8f}')

# 两张**不同**的常量图，方差项都是 0、结构项都是 1，只剩亮度项
A, B = torch.full_like(g, 0.3), torch.full_like(g, 0.5)
c1 = (0.01 * 1.0) ** 2
expect = (2 * 0.3 * 0.5 + c1) / (0.3 ** 2 + 0.5 ** 2 + c1)
# 容差 5e-4：ssim3d 在 float32 下算高斯模糊，方差项残差 ~1e-7 会被 c2=9e-4 放大成
# ~1e-4 的绝对误差。这个容差仍然能把正确答案 (0.8824) 和错误答案 (1.0) 分开。
check('不同常量图的 SSIM == 亮度项手算值（说明亮度项确实在起作用）',
      abs(float(M.ssim3d(A, B)[0]) - expect) < 5e-4,
      f'实测 {float(M.ssim3d(A, B)[0]):.6f} vs 手算 {expect:.6f}')

# 平移后的图 SSIM 应该明显小于 1
shifted = torch.roll(g, 4, dims=3)
check('整体平移后 SSIM 明显 < 1', float(M.ssim3d(shifted, g)[0]) < 0.9,
      f'{float(M.ssim3d(shifted, g)[0]):.4f}')

# 逐 batch 独立：把 3 个 case 各算一次应等于一次 batch 算
one = torch.cat([M.ssim3d(g[i:i + 1], g[i:i + 1]) for i in range(3)])
check('SSIM 逐 case 与批量一致',
      torch.allclose(M.ssim3d(g, g), one, atol=1e-6))

# ------------------------------------------------------------------ summarise
sm_full = M.summarise(p, g, g)
check('summarise 含 psnr/ssim（full）',
      all(k in sm_full for k in ('psnr', 'psnr_anchor', 'ssim', 'ssim_anchor',
                                'psnr_n', 'ssim_n')))
roi_m = torch.zeros_like(g, dtype=torch.bool)
roi_m[:, :, 3:9, 5:13, 1:5] = True
sm_roi = M.summarise(p, g, g, mask=roi_m)
check('ROI 版 ssim 为 NaN 且 ssim_n=0（不报无意义的数）',
      np.isnan(sm_roi['ssim']) and sm_roi['ssim_n'] == 0)
check('ROI 版 psnr 仍有效', np.isfinite(sm_roi['psnr']), f"{sm_roi['psnr']:.3f}")

# ------------------------------------------------------------------ PNG / montage
from eval import _png_gray, _stamp_text, save_case_montage  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix='imgq_'))
arr = (np.random.rand(37, 53) * 255).astype(np.uint8)
_png_gray(tmp / 'a.png', arr)
raw = (tmp / 'a.png').read_bytes()
check('PNG 魔数正确', raw[:8] == b'\x89PNG\r\n\x1a\n')
w, h = int.from_bytes(raw[16:20], 'big'), int.from_bytes(raw[20:24], 'big')
check('PNG IHDR 宽高 == (53, 37)', (w, h) == (53, 37), f'{w}x{h}')
# IDAT 能被 zlib 解开，且行数与高一致（每行 1 字节 filter + 53 字节）
i = raw.find(b'IDAT')
n = int.from_bytes(raw[i - 4:i], 'big')
rows = zlib.decompress(raw[i + 4:i + 4 + n])
check('IDAT 解压后长度 == h*(1+w)', len(rows) == 37 * 54, f'{len(rows)}')

img = np.zeros((60, 120), dtype=np.uint8)
_stamp_text(img, 'TEST', 2, 2, scale=2)
check('位图字体确实画出了白像素', int((img == 255).sum()) > 50,
      f'{int((img == 255).sum())} 个白像素')

vol = torch.randn(1, 1, 32, 32, 24)
roi = torch.zeros(1, 1, 32, 32, 24)
roi[:, :, 8:20, 8:20, 6:18] = 1
save_case_montage(tmp, 'c1', vol, vol + 0.1, vol * 0.8, vol * 0.8, roi)
raw = (tmp / 'c1.png').read_bytes()
w, h = int.from_bytes(raw[16:20], 'big'), int.from_bytes(raw[20:24], 'big')
check('montage 尺寸 == 5 列 x 4 行（每格 2x 上采样）',
      (w, h) == (5 * 2 * 24, 4 * 2 * 32), f'{w}x{h}')

print()
print(f'{OK[0]}/{OK[1]} 通过')
print('临时目录', tmp)
sys.exit(0 if OK[0] == OK[1] else 1)
