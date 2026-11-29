#!/usr/bin/env bash
# Train all RQ1 conditions x seeds (parallel on one GPU), then evaluate.
# Usage: PY=/path/to/python ./run_all.sh [iters] [seeds]
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
ITERS=${1:-400}
SEEDS=${2:-"0 1 2"}
mkdir -p runs logs
for s in $SEEDS; do
  for c in mask_ff mask_gru mask_gru_ro null360_gru oracle_ff; do
    $PY train.py --cond $c --seed $s --iters $ITERS > logs/${c}_s${s}.log 2>&1 &
  done
  wait
done
$PY evaluate.py --checkpoints --out results.jsonl
$PY summarize.py results.jsonl
