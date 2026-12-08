#!/usr/bin/env bash
# 设计 B 的 A/B：全局注意力（full）vs 因式分解时空注意力（factored）。
#
# 目的：回答"把'同位置跨时间'变成结构保证，值不值得"
#   判据是 change_corr_roi，同时必须看 mean 基线（它的 ΔP 本来就有 ~0.37）
#
# 用法：
#   export DATASET_LOCATION=/home/w/llc/WM_CRONOS/data/lumiere_reg
#   export CUDA_VISIBLE_DEVICES=0
#   bash scripts/run_layout_ab.sh                    # 默认 L6/d256 两种 layout
#   EPOCHS=60 bash scripts/run_layout_ab.sh          # 缩短预算
#   WIDTH=384 HEADS=6 bash scripts/run_layout_ab.sh  # 用 d384
#   ARMS="full" bash scripts/run_layout_ab.sh        # 只跑一个
#
# 参数代价（实测）：
#   L6/d256  full 11.66M -> factored 14.43M (+24%)
#   L6/d384  full 22.67M -> factored 28.88M (+27%)
# 每块 18d² -> 25d²（+38.9%），但注意力对数 V=6 时 1,016,064 -> 152,208（6.7× 少）
set -euo pipefail
cd "$(dirname "$0")/.."

: "${DATASET_LOCATION:?请先 export DATASET_LOCATION=<含 trn/val/tst_lumiere.npy 的目录>}"
[[ -d "$DATASET_LOCATION" ]] || { echo "DATASET_LOCATION 不存在: $DATASET_LOCATION"; exit 1; }
for f in trn_lumiere.npy val_lumiere.npy tst_lumiere.npy; do
  [[ -f "$DATASET_LOCATION/$f" ]] || { echo "缺少 $DATASET_LOCATION/$f"; exit 1; }
done

PY=${PY:-python}
EPOCHS=${EPOCHS:-150}
SEED=${SEED:-0}
WIDTH=${WIDTH:-256}
HEADS=${HEADS:-4}
ARMS=${ARMS:-"full factored"}

mkdir -p logs
echo "DATASET_LOCATION = $DATASET_LOCATION"
echo "EPOCHS=$EPOCHS  SEED=$SEED  WIDTH=$WIDTH  HEADS=$HEADS  ARMS=$ARMS"
echo

for tag in $ARMS; do
  out="checkpoints/layout_$tag"
  log="logs/layout_$tag.log"
  ov="num_epochs=$EPOCHS,seed=$SEED,width=$WIDTH,heads=$HEADS,attn_layout=$tag"

  echo "=================================================================="
  echo "ARM $tag"
  echo "  override : $ov"
  echo "  out      : $out"
  echo "  log      : $log"
  echo "=================================================================="

  # init_from 必须为空：这个实验只看 layout，不混入预训练
  "$PY" src/train.py --config configs/lumiere.yaml --out "$out" \
      --override "$ov" 2>&1 | tee "$log"

  # tee 会把退出码换成 tee 的，所以用日志标记兜底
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
      --split tst --out "eval/layout_$tag" --force 2>&1 | tee -a "$log"
  echo
done

echo "=================================================================="
echo "汇总（layout A/B）"
echo "=================================================================="
"$PY" scripts/compare_arms.py --evals $(for t in $ARMS; do echo "eval/layout_$t"; done)
