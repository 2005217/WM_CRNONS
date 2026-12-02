"""End-to-end check: our converted npy is accepted by CRONOS's own LumiereDataset.

Builds a synthetic atlas tree, converts it, then instantiates upstream's
`src/data_loaders/lumiere_loader.py::LumiereDataset` against the output and
verifies the batch shapes match what `methods/cronos.py` expects.

    python tools/_selftest_loader_contract.py
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))

import lumiere_atlas_to_npy as L  # noqa: E402

try:
    import nibabel as nib
    from scipy.ndimage import gaussian_filter
except ImportError as e:
    print('SKIP:', e)
    raise SystemExit(0)

SHAPE = (28, 34, 26)


def make_tree(root, patients, visits_per):
    rng = np.random.default_rng(1)
    for pi in range(patients):
        pid = f'Patient-{pi:03d}'
        for vi in range(visits_per):
            wdir = f'week-{vi * 6:03d}'
            base = root / 'Imaging' / pid / wdir / 'DeepBraTumIA-segmentation' / 'atlas'
            (base / 'skull_strip').mkdir(parents=True, exist_ok=True)
            (base / 'segmentation').mkdir(parents=True, exist_ok=True)
            for mod in L.ATLAS_MODALITIES:
                vol = gaussian_filter(rng.random(SHAPE).astype(np.float32), 1.5) * 1000
                nib.save(nib.Nifti1Image(vol, np.eye(4)),
                         str(base / 'skull_strip' / f'{mod}_skull_strip.nii.gz'))
            seg = np.zeros(SHAPE, np.int16)
            seg[8:18, 10:22, 8:18] = 1
            nib.save(nib.Nifti1Image(seg, np.eye(4)),
                     str(base / 'segmentation' / 'seg_mask.nii.gz'))


def main():
    tmp = Path(tempfile.mkdtemp(prefix='lu_contract_'))
    old_env = os.environ.get('DATASET_LOCATION')
    try:
        src = tmp / 'atlas'
        make_tree(src, patients=8, visits_per=4)
        out = tmp / 'npy'
        L.convert(L.open_source(src), out, modality='ct1', split='fraction')

        os.environ['DATASET_LOCATION'] = str(out)
        # upstream's loader resolves `data_dir` from this env var
        from data_loaders.lumiere_loader import LumiereDataset  # noqa: E402

        ds = LumiereDataset(data_name='Lumiere', train_test_val='trn', debug=True,
                            num_to_keep_context=2, data_time_embed_resolution=16)
        print(f'  dataset len = {len(ds)}')
        assert len(ds) > 0
        sample = ds[0]
        print('  keys:', sorted(sample))
        for k, v in sample.items():
            print(f'    {k:14s} {tuple(np.shape(v))}  {np.asarray(v).dtype}')

        tgt = sample['target_img']
        ctx = sample['context']
        assert tgt.shape == (1, 1, *L.RESIZE_SHAPE), tgt.shape
        assert ctx.shape[1:] == (1, *L.RESIZE_SHAPE), ctx.shape
        assert ctx.shape[0] == 16, ctx.shape          # min_context padding
        assert sample['target_time'].shape == (1,)
        assert sample['context_time'].shape == (16,)

        # what cronos.py does: context.squeeze(2) -> (B,T,D,H,W)
        ctx_sq = ctx[:, 0]
        assert ctx_sq.shape[1:] == L.RESIZE_SHAPE, ctx_sq.shape
        print(f'  after squeeze(2): context {ctx_sq.shape} (B,T,D,H,W)')
        print(f'  target_time={float(sample["target_time"][0]):.4f} '
              f'(week/255) -> week {float(sample["target_time"][0]) * 255:.1f}')

        print('\nLOADER CONTRACT OK — upstream accepts our npy unchanged')
        return 0
    finally:
        if old_env is None:
            os.environ.pop('DATASET_LOCATION', None)
        else:
            os.environ['DATASET_LOCATION'] = old_env
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
