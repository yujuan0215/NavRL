#!/usr/bin/env bash
# 5070: GRU control smoke, then the full run (train 1.5M frames, 12 dev seeds, best -> 10000-10011 once).
set -uo pipefail
cd "$(dirname "$0")/../.."
W=${W:-$HOME/tsaiying-nav}; INIT=$W/inputs/s0_cur_lr1e4_stage3_100k.pt
ARGS=(--envs 64 --lr 5e-5 --step-scale 1 --timeout-penalty 0 --gamma 0.99 --p-conflict 0.25 --p-blocker 0.25 --gru)
export PY_SCRIPT=train_s0_v5_gru.py
rm -rf "$W/out/smoke_gru"
bash research/tsaiying_nav/train_native.sh "$W/out/smoke_gru" "$INIT" --frames 9216 --snapshot-every 100000 "${ARGS[@]}" --envs 16 > "$W/out/smoke_gru.log" 2>&1 \
  && grep -q TRAIN_COMPLETE "$W/out/smoke_gru.log" || { echo "$(date -Is) GRU SMOKE FAILED"; exit 1; }
echo "$(date -Is) smoke ok"
export TIMEOUT=14400 TRAIN_SH=train_native.sh RUN_SH=run_native.sh DEV_SEEDS='evaluation.seeds=[20000,20001,20002,20003,20004,20005,20006,20007,20008,20009,20010,20011]'
bash research/tsaiying_nav/queue_train_s0.sh "$W/out/v5_gru" "$INIT" --frames 1500000 --snapshot-every 500000 --seed 51 "${ARGS[@]}"
echo "$(date -Is) CHAIN DONE"
