#!/usr/bin/env bash
# 阶段 1：容量搜索（L × d），6 组，每组 60 epoch。
#
#   export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
#   bash scripts/hpo_stage1.sh [GPU_ID]
#
# 判据：change_corr_roi（不是 nrmse）。
set -u

GPU="${1:-0}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONIOENCODING=utf-8
EPOCHS="${EPOCHS:-60}"
ROOT="checkpoints/stage1"

mkdir -p "${ROOT}"

run () {
  local tag="$1"; shift
  local override="$*"
  echo "=== ${tag} : ${override} ==="
  python src/train.py \
    --config configs/lumiere.yaml \
    --out "${ROOT}/${tag}" \
    --override "num_epochs=${EPOCHS},${override}" \
    2>&1 | tee "${ROOT}/${tag}.log"
}

run L4_d256 "depth=4,width=256,heads=4"
run L6_d256 "depth=6,width=256,heads=4"
run L8_d256 "depth=8,width=256,heads=4"
run L4_d384 "depth=4,width=384,heads=6"
run L6_d384 "depth=6,width=384,heads=6"
run L8_d384 "depth=8,width=384,heads=6"

echo
echo "=== 汇总（按 change_corr_roi 排序）==="
python - <<'PY'
import json, re, glob, os
rows = []
for log in sorted(glob.glob('checkpoints/stage1/*.log')):
    best = None
    for line in open(log, encoding='utf-8', errors='ignore'):
        m = re.search(r'new best change_corr=([\-0-9.]+)', line)
        if m:
            best = float(m.group(1))
    rows.append((os.path.basename(log)[:-4], best))
rows.sort(key=lambda r: (r[1] is None, -(r[1] or 0)))
for tag, score in rows:
    print(f'  {tag:<12} change_corr_roi = {"n/a" if score is None else f"{score:.4f}"}')
PY
