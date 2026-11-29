#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python}"
STEPS="${STEPS:-1048576}"
"$PYTHON_BIN" tests/test_protocol.py
for seed in 0 1 2; do
  for variant in reactive gru gru_info; do
    run="results/${variant}_s${seed}"
    mkdir -p "$run"
    "$PYTHON_BIN" -u ppo.py --variant "$variant" --seed "$seed" --steps "$STEPS" --out "$run" > "$run/console.log" 2>&1
  done
done
"$PYTHON_BIN" evaluate.py --checkpoint results/*_s*/policy.pt --episodes 128 --out results/eval
echo 'SUITE_COMPLETE'
