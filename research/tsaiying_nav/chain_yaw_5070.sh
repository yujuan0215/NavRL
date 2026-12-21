#!/usr/bin/env bash
# 5070: yaw-free S0 training (heading target applied in training and, via run_yaw.py, in evaluation), then dev12 -> test12.
#   bash chain_yaw_5070.sh NAME INIT.pt [FRAMES]
set -uo pipefail
NAME=${1:?}; INIT=${2:?}; FRAMES=${3:-500000}
cd "$(dirname "$0")/../.."; W=${W:-$HOME/tsaiying-nav}
export PY_SCRIPT=train_s0_v4.py
bash research/tsaiying_nav/train_native.sh "$W/out/$NAME/train" "$INIT" --frames "$FRAMES" --snapshot-every 100000 --envs 64 --lr 5e-5 \
  --decision-ticks 6 --step-scale 6 --timeout-penalty 0 --gamma 0.99 --yaw ${YAW:-rate} --layout ${LAYOUT:-open} --seed 61 > "$W/out/$NAME.train.log" 2>&1 || { echo "$(date -Is) TRAIN FAILED"; exit 1; }
echo "$(date -Is) trained"
RUN_SH=run_native_yaw.sh YAW_MODE=${YAW_MODE:-rate} DECISION_TICKS=6 bash research/tsaiying_nav/eval_native_snapshots.sh "$W/out/$NAME/eval" "$W/out/$NAME/train/run"
