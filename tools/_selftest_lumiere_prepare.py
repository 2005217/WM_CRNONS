"""Self-test for tools/lumiere_atlas_to_npy.py using a synthetic atlas tree."""
import os
import sys
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import lumiere_atlas_to_npy as L  # noqa: E402

try:
    import nibabel as nib
except ImportError:
    print('SKIP: nibabel not installed')
    raise SystemExit(0)

MODS = L.ATLAS_MODALITIES
SHAPE = (28, 34, 26)   # stand-in for (182, 218, 182); keeps the test fast


def make_tree(root: Path, patients, visits_per):
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(0)
    for pi in range(patients):
        pid = f'Patient-{pi:03d}'
        for vi in range(visits_per):
            wdir = f'week-{vi * 4:03d}'
            base = root / 'Imaging' / pid / wdir / 'DeepBraTumIA-segmentation' / 'atlas'
            (base / 'skull_strip').mkdir(parents=True, exist_ok=True)
            (base / 'segmentation').mkdir(parents=True, exist_ok=True)
            for mod in MODS:
                # smooth, MRI-like volume: spline ringing on pure noise would
                # exaggerate the overshoot the real data does not have
                vol = gaussian_filter(rng.random(SHAPE).astype(np.float32), 1.5) * 1000
                nib.save(nib.Nifti1Image(vol, np.eye(4)),
                         str(base / 'skull_strip' / f'{mod}_skull_strip.nii.gz'))
            seg = np.zeros(SHAPE, np.int16)
            seg[8:18, 10:22, 8:18] = 1
            seg[10:14, 12:18, 10:14] = 2
            seg[12:16, 14:20, 12:16] = 3
            nib.save(nib.Nifti1Image(seg, np.eye(4)),
                     str(base / 'segmentation' / 'seg_mask.nii.gz'))


def make_flat_tree(root: Path, patients, visits_per, with_seg=True):
    """扁平布局：<root>/<pid>/<week>/<文件>，可选带 seg_mask 和 brain_mask。

    模仿手动 `tar czf lumiere_skullstrip.tar.gz` 打出来的形状：
    只保留 4 个 skull_strip + brain_mask（+ 可选 seg_mask），没有
    DeepBraTumIA-segmentation/atlas 那几层。
    """
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(7)
    for pi in range(patients):
        pid = f'Patient-{pi:03d}'
        for vi in range(visits_per):
            d = root / pid / f'week-{vi * 8:03d}'
            d.mkdir(parents=True, exist_ok=True)
            for mod in MODS:
                vol = gaussian_filter(rng.random(SHAPE).astype(np.float32), 1.5) * 1000
                nib.save(nib.Nifti1Image(vol, np.eye(4)),
                         str(d / f'{mod}_skull_strip.nii.gz'))
            brain = np.zeros(SHAPE, np.uint8)
            brain[6:22, 8:26, 6:20] = 1
            nib.save(nib.Nifti1Image(brain, np.eye(4)), str(d / 'brain_mask.nii.gz'))
            if with_seg:
                seg = np.zeros(SHAPE, np.int16)
                seg[9:16, 11:20, 9:15] = 1
                seg[11:14, 13:17, 11:13] = 2
                nib.save(nib.Nifti1Image(seg, np.eye(4)), str(d / 'seg_mask.nii.gz'))


def main():
    tmp = Path(tempfile.mkdtemp(prefix='lu_test_'))
    try:
        src = tmp / 'atlas'
        make_tree(src, patients=6, visits_per=3)
        s = L.open_source(src)
        print('--- inspect ---')
        print(L.inspect(s))

        out = tmp / 'out'
        print('\n--- convert (ct1, fraction split) ---')
        meta = L.convert(s, out, modality='ct1', split='fraction')
        assert meta['patients'] == 6, meta
        assert meta['timepoints'] == 18, meta

        print('\n--- validate npy structure ---')
        cases = np.load(out / 'trn_lumiere.npy', allow_pickle=True)
        assert len(cases) >= 1
        pat = cases[0]
        assert isinstance(pat, dict)
        k = sorted(pat)[0]
        img, seg, wk = pat[k]
        assert img.shape == L.RESIZE_SHAPE, img.shape
        assert img.dtype == np.float32, img.dtype
        # upstream does not clip, so spline ringing may overshoot slightly
        assert -0.5 <= float(img.min()) and float(img.max()) <= 1.5, (img.min(), img.max())
        assert seg.shape == L.RESIZE_SHAPE, seg.shape
        assert set(np.unique(seg)).issubset({0.0, 1.0, 2.0, 3.0}), np.unique(seg)
        assert isinstance(wk, int), type(wk)
        print(f'  patient visits: {len(pat)}  first img {img.shape} [{img.min():.3f},{img.max():.3f}]'
              f'  seg labels {sorted(set(np.unique(seg).tolist()))}  week={wk}')

        print('\n--- --clip gives [0,1] ---')
        L.convert(s, tmp / 'out_clip', modality='ct1', split='fraction', clip=True)
        c2 = np.load(tmp / 'out_clip' / 'trn_lumiere.npy', allow_pickle=True)
        i2 = c2[0][sorted(c2[0])[0]][0]
        assert i2.min() >= 0.0 and i2.max() <= 1.0, (i2.min(), i2.max())
        print(f'  clip -> [{i2.min():.3f}, {i2.max():.3f}]')

        # loader-contract check: shapes the CRONOS loader builds
        ctx = np.stack([pat[k2][0] for k2 in sorted(pat)])
        ctx = ctx[:, np.newaxis, ...]
        tgt = pat[k][0][np.newaxis, np.newaxis, ...]
        assert ctx.shape[1:] == (1,) + L.RESIZE_SHAPE
        assert tgt.shape == (1, 1) + L.RESIZE_SHAPE
        print(f'  loader contract: context {ctx.shape}  target {tgt.shape}')

        print('\n--- convert (cronos split counts, ct1) ---')
        meta2 = L.convert(s, tmp / 'out2', modality='ct1', split='cronos')
        print(f"  split=cronos -> patients={meta2['patients']} (falls back to fraction below 60)")

        print('\n--- limit=5 ---')
        meta3 = L.convert(s, tmp / 'out3', modality='t1', split='fraction', limit=5)
        assert meta3['timepoints'] <= 5, meta3
        print(f"  limited -> timepoints={meta3['timepoints']} modality={meta3['source_modality']}")

        print('\n=== 第二种布局：扁平 <pid>/<week>/ + tar.gz（模仿手打包的 lumiere_skullstrip.tar.gz）===')
        flat = tmp / 'flat' / 'lumiere_skullstrip'
        make_flat_tree(flat, patients=4, visits_per=3, with_seg=False)
        tar_path = tmp / 'lumiere_skullstrip.tar.gz'
        with tarfile.open(tar_path, 'w:gz') as tf:
            tf.add(flat, arcname='lumiere_skullstrip')
        print(f'  打包 {tar_path.name}: {tar_path.stat().st_size / 1024:.0f} KB')

        s2 = L.open_source(tar_path)
        print('  --- --list（只有 4 序列 + brain_mask，没有 seg_mask）---')
        report = L.inspect(s2)
        print('\n'.join('    ' + ln for ln in report.splitlines()))
        assert 'seg_mask             : 0' in report, report
        assert 'brain_mask' in report, report
        assert 'usable (4 mod + seg)  : 0' in report, report

        print('  --- --no-seg 强制转换（全零分割）---')
        meta4 = L.convert(s2, tmp / 'out4', modality='ct1', split='fraction',
                          no_seg=True, limit=6)
        assert meta4['timepoints'] > 0, meta4
        c4 = np.load(tmp / 'out4' / 'trn_lumiere.npy', allow_pickle=True)
        _i, _s, _w = c4[0][sorted(c4[0])[0]]
        assert float(np.abs(_s).max()) == 0.0, 'no_seg 应该产出全零 mask'
        print(f"  no_seg -> timepoints={meta4['timepoints']}, mask 全零 OK")

        print('  --- 不加 --no-seg 应该拒绝并说明原因 ---')
        try:
            L.convert(s2, tmp / 'out5', modality='ct1', split='fraction', limit=6)
            raise AssertionError('缺 seg 时应该抛错')
        except RuntimeError as e:
            assert 'seg_mask' in str(e), str(e)
            print(f'  正确拒绝：{str(e).splitlines()[0]}')
            print(f"            {str(e).splitlines()[2].strip()}")

        print('  --- 补上 seg_mask 后，tar.gz 里也能正常转换 ---')
        flat2 = tmp / 'flat2' / 'lumiere_skullstrip'
        make_flat_tree(flat2, patients=4, visits_per=3, with_seg=True)
        tar2 = tmp / 'with_seg.tar.gz'
        with tarfile.open(tar2, 'w:gz') as tf:
            tf.add(flat2, arcname='lumiere_skullstrip')
        s3 = L.open_source(tar2)
        assert 'usable (4 mod + seg)  : 12' in L.inspect(s3), L.inspect(s3)
        meta6 = L.convert(s3, tmp / 'out6', modality='ct1', split='fraction')
        assert meta6['timepoints'] == 12, meta6
        print(f"  OK -> patients={meta6['patients']}, timepoints={meta6['timepoints']}")

        print('\nALL CHECKS PASSED')
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
