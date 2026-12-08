#!/usr/bin/env bash
# Batch C: potential-based shaping (pbrs) and the reward fix (near-obstacle penalty x own speed), 90 deg camera.
# All evaluations use the ORIGINAL task reward (prox_mode=full, no shaping) so returns are comparable.
cd "$(dirname "$0")"
PY=~/miniforge3/bin/python
mkdir -p logs_shared90c runs_shared90c
st() { echo "$(date '+%F %T') $*" >> logs_shared90c/STATUS; }
: > queue_shared90c.txt
for c in sh90_base_pbrs1 sh90_corner_pbrs1 sh90_corner_pbrs3 sh90_base_pspd sh90_corner_pspd sh90_base_pspd_pbrs1 sh90_corner_pspd_pbrs1; do
  for s in 0 1 2; do echo "train.py $c $s runs_shared90c" >> queue_shared90c.txt; done
done
st "batch C start ($(wc -l < queue_shared90c.txt) runs)"
cat queue_shared90c.txt | xargs -P 8 -L 1 sh -c "$PY \$0 --cond \$1 --seed \$2 --out \$3 > logs_shared90c/\$1_s\$2.log 2>&1"
st "batch C training done"
ORIG='{"prox_mode": "full", "pbrs": 0.0}'
NOLOOK='{"prox_mode": "full", "pbrs": 0.0, "no_look": true}'
$PY eval_shared.py "runs_shared90c/*/policy.pt" results_shared90c.jsonl "$ORIG" > logs_shared90c/eval.log 2>&1
for c in sh90_base sh90_corner sh90_base_fix sh90_corner_fix; do      # baselines re-evaluated with the return column
  $PY eval_shared.py "runs_shared90/${c}_s[0-9]/policy.pt" results_shared90c.jsonl "$ORIG" >> logs_shared90c/eval.log 2>&1
done
st "batch C eval done"
$PY eval_shared.py "runs_shared90c/*/policy.pt" results_shared90c_nolook.jsonl "$NOLOOK" >> logs_shared90c/eval.log 2>&1
st "ALLDONE"
