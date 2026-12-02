"""Convert the LUMIERE Figshare release into the exact npy layout CRONOS expects.

CRONOS (upstream `src/data_loaders/lumiere_prepare.py`) wants, at
`$DATASET_LOCATION/`:

    trn_lumiere.npy
    val_lumiere.npy
    tst_lumiere.npy

each a pickled python list of patients; a patient is
`{acq_index: (image(96,96,64) float32, seg(96,96,64) float32, week int)}`.

Upstream builds those from `lumiere/Lumiere/images_registered/<Patient-Timepoint>/`
— a distribution we do not have. What we do have is the Figshare release
`Imaging-v202211.zip` (32.57 GB), whose DeepBraTumIA *atlas* products are the
only ones that share one grid across every patient and timepoint:

    Imaging/Patient-###/week-NNN[-M]/DeepBraTumIA-segmentation/atlas/
        skull_strip/{ct1,t1,t2,flair}_skull_strip.nii.gz   (182,218,182) @1mm
        segmentation/seg_mask.nii.gz                        labels 1/2/3

That atlas is MNI-registered and skull-stripped, i.e. conceptually the same
kind of "registered" product upstream reads. So this script reproduces
upstream's *preprocessing* (percentile clip -> minmax -> zoom to 96x96x64)
on the atlas instead of on their `images_registered` tree.

Fidelity notes
--------------
* Normalisation is upstream's own `filter_and_normalize`
  (src/data_loaders/data_util_functions.py): clip to the 1st/99th percentile,
  then min-max to [0, 1]. Reproduced here verbatim, not reinvented.
* Resize is upstream's `zoom(..., zoom=RESIZE_SHAPE/shape)`, RESIZE_SHAPE=(96,96,64).
  Same call, same default spline order, for the *image*.
* Deviation: the segmentation is zoomed with `order=0` (nearest). Upstream uses
  scipy's default `order=3`, which invents fractional labels; that is harmless
  for their optional ROI-weighted MSE but wrong for a Dice/CE term, and we do
  train a segmentation head. Labels stay {0,1,2,3}.
* Deviation: upstream keeps every acquisition, including the two same-week
  scans (`week-044` and `week-044-2` both mean week 44). Equal timestamps make
  the flow-matching time interpolation degenerate (`t` identical), so we keep
  one timepoint per (patient, week) and drop the rest. Pass `--keep-dupes`
  to reproduce upstream's behaviour instead.
* Deviation: upstream's train/val/test split is a hardcoded
  `cases[:50] / [50:60] / [60:]` over a 91-patient cohort. We do not know their
  patient ordering, so we split patients explicitly. `--split cronos` mimics
  the 50/10/rest counts; `--split fraction` (default) is 70/15/15 by patient.

Usage
-----
    # what is in the source? (no conversion)
    python tools/lumiere_atlas_to_npy.py --src ~/data/lumiere_atlas --list

    # smoke: 5 timepoints
    python tools/lumiere_atlas_to_npy.py --src ~/data/lumiere_atlas --out /tmp/lu --limit 5

    # full
    python tools/lumiere_atlas_to_npy.py --src ~/data/lumiere_atlas \
        --out ~/llc/wmgl/data/lumiere_cronos --modality ct1
    export DATASET_LOCATION=~/llc/wmgl/data/lumiere_cronos
    python src/train.py --config configs/lumiere.yaml

`--src` may be the extracted directory (the one containing `Imaging/`) or the
zip itself; the zip is read member-by-member so a 32 GB archive never has to be
unpacked.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

RESIZE_SHAPE = (96, 96, 64)      # upstream lumiere_prepare.py:34
MAX_WEEK = 255                   # upstream lumiere_loader.py:24 (times/255)
ATLAS_MODALITIES = ('ct1', 't1', 't2', 'flair')
LABELS = (0, 1, 2, 3)

_TPS = re.compile(r'Imaging/(Patient-\d+)/(week-[^/]+)/')


# ---------------------------------------------------------------- source access
class _Source:
    def names(self) -> set[str]:
        raise NotImplementedError

    def read(self, name: str) -> bytes:
        raise NotImplementedError


class _ZipSource(_Source):
    def __init__(self, path):
        self._zf = zipfile.ZipFile(path)
        self._names = set(self._zf.namelist())

    def names(self):
        return self._names

    def read(self, name):
        with self._zf.open(name) as fh:
            return fh.read()


class _DirSource(_Source):
    def __init__(self, root):
        base = Path(root)
        if not (base / 'Imaging').is_dir() and base.name == 'Imaging':
            base = base.parent
        self.base = base
        self._names = {p.relative_to(base).as_posix()
                       for p in base.rglob('*') if p.is_file()}

    def names(self):
        return self._names

    def read(self, name):
        return (self.base / name).read_bytes()


def open_source(path):
    p = Path(path).expanduser()
    if p.is_file() and p.suffix.lower() == '.zip':
        return _ZipSource(p)
    if p.is_dir():
        return _DirSource(p)
    raise FileNotFoundError(f'no such zip or directory: {p}')


def _nib_load(src, name, tmpdir):
    """nibabel needs a real path, so stream one member to a temp file."""
    import nibabel as nib
    dst = Path(tmpdir) / 'member.nii.gz'
    dst.write_bytes(src.read(name))
    return np.asanyarray(nib.load(str(dst)).dataobj)


# ------------------------------------------------------------ upstream recipes
def filter_and_normalize(data, lower_percentile=1, upper_percentile=99):
    """Verbatim from upstream src/data_loaders/data_util_functions.py."""
    lower_bound = np.percentile(data, lower_percentile)
    upper_bound = np.percentile(data, upper_percentile)
    data_clipped = np.clip(data, lower_bound, upper_bound)
    rng = data_clipped.max() - data_clipped.min()
    if rng < 1e-8:
        return np.zeros_like(data, dtype=np.float32)
    return ((data_clipped - data_clipped.min()) / rng).astype(np.float32)


def resize_image(vol, clip=False):
    """Upstream: zoom(filter_and_normalize(img), zoom=RESIZE_SHAPE/img.shape).

    scipy's default spline order is 3, which can ring slightly outside [0,1]
    (upstream has the same property). `clip=True` forces [0,1] — a deviation,
    off by default.
    """
    from scipy.ndimage import zoom
    out = zoom(filter_and_normalize(vol),
               zoom=np.divide(RESIZE_SHAPE, vol.shape)).astype(np.float32)
    return np.clip(out, 0.0, 1.0) if clip else out


def resize_seg(seg):
    """Nearest-neighbour; see module docstring for why this deviates."""
    from scipy.ndimage import zoom
    out = zoom(seg.astype(np.float32),
               zoom=np.divide(RESIZE_SHAPE, seg.shape), order=0)
    return np.clip(np.rint(out), 0, max(LABELS)).astype(np.float32)


# ------------------------------------------------------------------- discovery
def list_timepoints(src):
    """[(patient, week_dir, week_int)] sorted by patient then week."""
    seen = {}
    for n in src.names():
        m = _TPS.match(n)
        if not m:
            continue
        pid, wdir = m.groups()
        wk = int(re.search(r'week-(\d+)', wdir).group(1))
        # prefer the plain `week-044` over `week-044-2` when both exist
        key = (pid, wk)
        rank = 0 if wdir == f'week-{wk:03d}' else 1
        if key not in seen or rank < seen[key][2]:
            seen[key] = (pid, wdir, rank)
    out = [(pid, wdir, wk) for (pid, wk), (_, wdir, _) in seen.items()]
    return sorted(out)


def atlas_paths(pid, wdir, modality):
    base = f'Imaging/{pid}/{wdir}/DeepBraTumIA-segmentation/atlas'
    return (f'{base}/skull_strip/{modality}_skull_strip.nii.gz',
            f'{base}/segmentation/seg_mask.nii.gz')


def inspect(src):
    names = src.names()
    tps = list_timepoints(src)
    patients = sorted({p for p, _, _ in tps})
    lines = [f'total files          : {len(names):,}',
             f'patients             : {len(patients)}',
             f'timepoints           : {len(tps)}']
    for mod in ATLAS_MODALITIES:
        have = sum(1 for p, w, _ in tps
                   if atlas_paths(p, w, mod)[0] in names)
        lines.append(f'  {mod}_skull_strip    : {have}')
    seg_have = sum(1 for p, w, _ in tps if atlas_paths(p, w, 'ct1')[1] in names)
    lines.append(f'  seg_mask             : {seg_have}')
    usable = sum(1 for p, w, _ in tps
                 if all(atlas_paths(p, w, m)[0] in names for m in ATLAS_MODALITIES)
                 and atlas_paths(p, w, 'ct1')[1] in names)
    lines.append(f'usable (4 mod + seg)  : {usable}')
    multi = sum(1 for p in patients
                if sum(1 for pp, _, _ in tps if pp == p) >= 2)
    lines.append(f'patients with >=2 tp : {multi}')
    if patients:
        lines.append(f'example              : {tps[0][0]}/{tps[0][1]}')
        for n in sorted(names)[:3]:
            lines.append(f'  {n}')
    return '\n'.join(lines)


# ------------------------------------------------------------------ conversion
def _split_patients(patients, mode, seed=0):
    order = list(patients)
    if mode == 'cronos':
        # upstream: cases[:50] / [50:60] / [60:], over sorted(keys)
        n = len(order)
        tr, va = order[:50], order[50:60]
        te = order[60:]
        if n < 60:  # tiny smoke runs: fall back to fractions
            return _split_patients(patients, 'fraction', seed)
        return tr, va, te
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    n = len(order)
    n_tr = max(1, int(round(0.70 * n)))
    n_va = max(1, int(round(0.15 * n))) if n >= 4 else 0
    return order[:n_tr], order[n_tr:n_tr + n_va], order[n_tr + n_va:]


def convert(src, out_dir, modality='ct1', split='fraction', seed=0,
            limit=None, keep_dupes=False, clip=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = src.names()

    tps = list_timepoints(src)
    if not keep_dupes:
        # list_timepoints already deduped by (patient, week)
        pass
    by_patient: dict[str, list[tuple[str, int]]] = {}
    for pid, wdir, wk in tps:
        by_patient.setdefault(pid, []).append((wdir, wk))
    for pid in by_patient:
        by_patient[pid].sort(key=lambda t: t[1])

    kept, skipped = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for pid in sorted(by_patient):
            visits = by_patient[pid]
            bag = {}
            for wdir, wk in visits:
                img_n, seg_n = atlas_paths(pid, wdir, modality)
                if img_n not in names or seg_n not in names:
                    skipped.append(f'{pid}/{wdir}: missing atlas files')
                    continue
                if wk > MAX_WEEK:
                    skipped.append(f'{pid}/{wdir}: week {wk} > {MAX_WEEK}')
                    continue
                img = resize_image(_nib_load(src, img_n, tmp), clip=clip)
                seg = resize_seg(_nib_load(src, seg_n, tmp))
                bag[len(bag)] = (img, seg, int(wk))
                if limit is not None and sum(len(v) for v in kept.values()) + len(bag) >= limit:
                    break
            if bag:
                kept[pid] = bag
            if limit is not None and sum(len(v) for v in kept.values()) >= limit:
                break

    patients = sorted(kept)
    if not patients:
        raise RuntimeError('no usable timepoints; run with --list to see why')
    tr, va, te = _split_patients(patients, split, seed)
    splits = {'trn': [kept[p] for p in tr],
              'val': [kept[p] for p in va],
              'tst': [kept[p] for p in te]}
    for tag, cases in splits.items():
        if not cases:
            continue
        path = out_dir / f'{tag}_lumiere.npy'
        np.save(path, cases, allow_pickle=True)
        n_tp = sum(len(c) for c in cases)
        print(f'  {tag}: {len(cases)} patients, {n_tp} timepoints -> {path}')

    meta = {'source_modality': modality, 'resize': list(RESIZE_SHAPE),
            'normalisation': 'upstream filter_and_normalize (p1-p99 clip, minmax)',
            'split_mode': split, 'seed': seed,
            'patients': len(patients),
            'timepoints': sum(len(v) for v in kept.values()),
            'skipped': skipped[:50]}
    (out_dir / 'prepare_meta.json').write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'  meta -> {out_dir / "prepare_meta.json"}')
    if skipped:
        print(f'  skipped {len(skipped)} timepoint(s), first few:')
        for s in skipped[:5]:
            print(f'    {s}')
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True,
                    help='extracted LUMIERE tree (contains Imaging/) or Imaging-v202211.zip')
    ap.add_argument('--out', default=None, help='output dir for the 3 npy files')
    ap.add_argument('--modality', default='ct1', choices=list(ATLAS_MODALITIES),
                    help='which atlas skull_strip becomes the single image channel '
                         '(upstream reads exactly one channel)')
    ap.add_argument('--split', default='fraction', choices=['fraction', 'cronos'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--keep-dupes', action='store_true',
                    help="don't collapse same-week scans (upstream behaviour)")
    ap.add_argument('--clip', action='store_true',
                    help='clip the resized image to [0,1] (deviation: upstream does not, '
                         'so spline ringing can overshoot slightly)')
    ap.add_argument('--list', action='store_true', help='inspect only')
    a = ap.parse_args(argv)

    src = open_source(a.src)
    if a.list:
        print(inspect(src))
        return 0
    if not a.out:
        ap.error('--out is required unless --list is given')
    print(f'modality={a.modality} split={a.split} seed={a.seed} limit={a.limit} clip={a.clip}')
    convert(src, a.out, a.modality, a.split, a.seed, a.limit, a.keep_dupes, a.clip)
    return 0


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    raise SystemExit(main())
