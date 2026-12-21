#!/usr/bin/env bash
# Wait for the v4 hard-case run to finish (GPU is shared), smoke-test the GRU trainer, then run the GRU control with the
# same init, reward, environment and hard cases. Detached: nohup setsid bash chain_gru_after_v4.sh </dev/null > log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
T=~/tsaiying-nav-integration/train; INIT=$T/best_so_far/s0_cur_lr1e4_stage3_100k.pt
ARGS=(--envs 64 --lr 5e-5 --step-scale 1 --timeout-penalty 0 --gamma 0.99 --p-conflict 0.25 --p-blocker 0.25 --gru)
until grep -q FINISHED "$T/v4_hardcases.status.log" 2>/dev/null; do sleep 120; done
echo "$(date -Is) v4 finished; GRU smoke"
rm -rf "$T/smoke_gru"
bash research/tsaiying_nav/train_s0_v5_gru.sh "$T/smoke_gru" "$INIT" --frames 9216 --snapshot-every 100000 "${ARGS[@]}" --envs 16 > "$T/smoke_gru.log" 2>&1 \
  && grep -q TRAIN_COMPLETE "$T/smoke_gru.log" || { echo "$(date -Is) GRU SMOKE FAILED"; exit 1; }
echo "$(date -Is) GRU smoke ok; training"
export TIMEOUT=10800 TRAIN_SH=train_s0_v5_gru.sh DEV_SEEDS='evaluation.seeds=[20000,20001,20002,20003,20004,20005,20006,20007,20008,20009,20010,20011]'
bash research/tsaiying_nav/queue_train_s0.sh "$T/v5_gru" "$INIT" --frames 1500000 --snapshot-every 500000 --seed 51 "${ARGS[@]}"
echo "$(date -Is) CHAIN DONE"
