"""Self-test for tools/lumiere_atlas_to_npy.py using a synthetic atlas tree."""
import os
import sys
import shutil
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

        print('\nALL CHECKS PASSED')
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
