#!/usr/bin/env bash
# Batch B (queued after the 90-degree 2x2x3 batch). Status lines go to logs_shared90b/STATUS.
cd "$(dirname "$0")"
PY=~/miniforge3/bin/python
mkdir -p runs_shared90b logs_shared90b
st(){ echo "$(date '+%F %T') $*" >> logs_shared90b/STATUS; }
st "waiting for 90-degree batch + eval"
until [ -f logs_shared90/ALLDONE ] && [ -f results_shared90.jsonl ] && [ "$(wc -l < results_shared90.jsonl)" -ge 30 ]; do sleep 60; done
st "batch B start"
: > queue_shared90b.txt
for c in sh90_base_priv sh90_base_aux sh90_base_privaux sh90_corner_priv sh90_corner_aux sh90_corner_privaux; do
  for s in 0 1 2; do echo "train2.py $c $s runs_shared90b" >> queue_shared90b.txt; done; done
for c in sh90_base sh90_corner sh90_corner_fix; do
  for s in 3 4; do echo "train.py $c $s runs_shared90" >> queue_shared90b.txt; done; done
cat queue_shared90b.txt | xargs -P 8 -L 1 sh -c "$PY \$0 --cond \$1 --seed \$2 --out \$3 > logs_shared90b/\$1_s\$2.log 2>&1"
st "batch B training done: $(ls runs_shared90b/*/policy.pt | wc -l) aids + extra seeds"
$PY eval_shared.py "runs_shared90b/*/policy.pt" results_shared90b.jsonl > eval_shared90b.out 2>&1
$PY eval_shared.py "runs_shared90/*_s[34]/policy.pt" results_shared90.jsonl >> eval_shared90b.out 2>&1
st "batch B eval done"
# counterfactual: remove what the head turn added (same position, camera facing the goal)
for d in runs_shared90 runs_shared90b; do
  $PY eval_shared.py "$d/*/policy.pt" results_shared90_nolook.jsonl '{"no_look": true}' >> eval_shared90b.out 2>&1
done
st "ALLDONE (no_look eval done)"
