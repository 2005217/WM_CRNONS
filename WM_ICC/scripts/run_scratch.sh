#!/usr/bin/env bash
# 从零训练（不用任何预训练权重）的对照实验。
#
# 目的：拿到"零权重"的基线数字，用来回答两个问题
#   1) 我们的 ICC 架构在 LUMIERE 上从零训练能不能超过 LCI / mean 基线
#   2) 22.7M（d=384）是不是过拟合了 —— 和 11.7M（d=256）对照
#
# 用法：
#   export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
#   export CUDA_VISIBLE_DEVICES=0
#   bash scripts/run_scratch.sh                 # 两个 arm 都跑
#   EPOCHS=60 bash scripts/run_scratch.sh       # 缩短预算（快速试跑）
#   ARMS="d384" bash scripts/run_scratch.sh     # 只跑一个
#
# 产物：
#   checkpoints/scratch_<tag>/{best.pt,last.pt}
#   logs/scratch_<tag>.log
#   eval/scratch_<tag>/{summary.json,per_case.csv}
set -euo pipefail
cd "$(dirname "$0")/.."

: "${DATASET_LOCATION:?请先 export DATASET_LOCATION=<含 trn/val/tst_lumiere.npy 的目录>}"
[[ -d "$DATASET_LOCATION" ]] || { echo "DATASET_LOCATION 不存在: $DATASET_LOCATION"; exit 1; }
for f in trn_lumiere.npy val_lumiere.npy tst_lumiere.npy; do
  [[ -f "$DATASET_LOCATION/$f" ]] || { echo "缺少 $DATASET_LOCATION/$f"; exit 1; }
done

PY=${PY:-python}
EPOCHS=${EPOCHS:-500}
SEED=${SEED:-0}
ARMS=${ARMS:-"d384 d256"}

# arm -> 额外 override。空表示用 configs/lumiere.yaml 的默认值。
declare -A OVERRIDES=(
  [d384]=""                             # 22,670,801 参数（当前默认）
  [d256]="width=256,heads=4"            # 11,664,593 参数
  [d256_L4]="width=256,heads=4,depth=4" # 9,297,617  参数（可选）
)

mkdir -p logs
echo "DATASET_LOCATION = $DATASET_LOCATION"
echo "EPOCHS=$EPOCHS  SEED=$SEED  ARMS=$ARMS"
echo

for tag in $ARMS; do
  extra="${OVERRIDES[$tag]:-}"
  out="checkpoints/scratch_$tag"
  log="logs/scratch_$tag.log"
  ov="num_epochs=$EPOCHS,seed=$SEED"
  [[ -n "$extra" ]] && ov="$ov,$extra"

  echo "=================================================================="
  echo "ARM $tag"
  echo "  override : $ov"
  echo "  out      : $out"
  echo "  log      : $log"
  echo "=================================================================="

  # init_from 必须为空 —— 这个脚本就是"不用权重"的对照组
  "$PY" src/train.py --config configs/lumiere.yaml --out "$out" \
      --override "$ov" 2>&1 | tee "$log"

  # 训练失败/被截断时不要继续（tee 掩盖退出码是这里唯一的坑）
  if ! grep -q "done in" "$log"; then
    echo "[FAIL] $tag 没有跑到 'done in'，训练中断。看 $log"
    exit 1
  fi
  if [[ ! -f "$out/best.pt" ]]; then
    echo "[FAIL] $tag 没有写出 best.pt（验证分数全程非有限？）。看 $log"
    exit 1
  fi

  echo "--- 评估 $tag (tst) ---"
  "$PY" src/eval.py --config configs/lumiere.yaml --ckpt "$out/best.pt" \
      --split tst --out "eval/scratch_$tag" --force 2>&1 | tee -a "$log"
  echo
done

echo "=================================================================="
echo "汇总"
echo "=================================================================="
"$PY" scripts/compare_arms.py --evals $(for t in $ARMS; do echo "eval/scratch_$t"; done)
