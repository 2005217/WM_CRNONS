#!/usr/bin/env bash
# 阶段 1：容量搜索（L × d），6 组。
#
#   export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
#   bash scripts/hpo_stage1.sh [GPU_ID]
#
# 判据：change_corr_roi（不是 nrmse）。
#
# 失败处理：任一组崩了立刻退出（不再"6 组全崩但 exit 0"），
# 且只有日志里出现 "done in" 的 run 才参与排序——被 OOM 杀掉的 run
# 会留下一个只跑了几 epoch 的 best.pt，不能当成完整结果。
set -euo pipefail

GPU="${1:-0}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PYTHONIOENCODING=utf-8
EPOCHS="${EPOCHS:-60}"
ROOT="checkpoints/stage1"

if [[ -z "${DATASET_LOCATION:-}" ]]; then
  echo "ERROR: DATASET_LOCATION 未设置。例如：" >&2
  echo "  export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg" >&2
  exit 1
fi
if [[ ! -d "${DATASET_LOCATION}" ]]; then
  echo "ERROR: DATASET_LOCATION=${DATASET_LOCATION} 不是目录" >&2
  exit 1
fi

# 必须在仓库根目录运行，否则 checkpoint 会建到别处、日志汇总也找不到
cd "$(dirname "$0")/.."

mkdir -p "${ROOT}"
echo "repo   = $(pwd)"
echo "data   = ${DATASET_LOCATION}"
echo "git    = $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
echo "gpu    = ${GPU}   epochs = ${EPOCHS}"
echo

run () {
  local tag="$1"; shift
  local override="$*"
  echo "=== ${tag} : ${override} ==="
  # tee 会吃掉 python 的退出码 -> 用 PIPESTATUS[0]
  set +e
  python src/train.py \
    --config configs/lumiere.yaml \
    --out "${ROOT}/${tag}" \
    --override "num_epochs=${EPOCHS},${override}" \
    2>&1 | tee "${ROOT}/${tag}.log"
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ ${rc} -ne 0 ]]; then
    echo "ERROR: ${tag} 退出码 ${rc}，中止整个 HPO。" >&2
    exit ${rc}
  fi
  if ! grep -q "done in" "${ROOT}/${tag}.log"; then
    echo "ERROR: ${tag} 没有正常结束（日志里没有 'done in'），中止。" >&2
    exit 1
  fi
}

run L4_d256 "depth=4,width=256,heads=4"
run L6_d256 "depth=6,width=256,heads=4"
run L8_d256 "depth=8,width=256,heads=4"
run L4_d384 "depth=4,width=384,heads=6"
run L6_d384 "depth=6,width=384,heads=6"
run L8_d384 "depth=8,width=384,heads=6"

echo
echo "=== 汇总（只统计正常结束的 run）==="
python - <<'PY'
import glob
import os
import re

rows = []
for log in sorted(glob.glob('checkpoints/stage1/*.log')):
    txt = open(log, encoding='utf-8', errors='ignore').read()
    if 'done in' not in txt:
        rows.append((os.path.basename(log)[:-4], None, 'INCOMPLETE'))
        continue
    best = None
    for line in txt.splitlines():
        m = re.search(r'new best change_corr=(-?[0-9.]+)', line)
        if m:
            best = float(m.group(1))
    rows.append((os.path.basename(log)[:-4], best, ''))

rows.sort(key=lambda r: (r[1] is None, -(r[1] or 0)))
for tag, score, note in rows:
    print(f'  {tag:<12} change_corr_roi = '
          f'{"n/a" if score is None else f"{score:.4f}"}  {note}')
PY
