#!/usr/bin/env bash
# Batch 3D-A (PLAN_3D.md): 3D warehouse (shared_env3d.py), 90 deg camera, same metrics as the 2D runs.
#   s3_static                 navigation only (2 seeds)
#   s3_lane_base / _fix       2D scene's random side-aisle movers          (3 + 3)  vs 2D sh90_base
#   s3_lane_trig / _fix       + drone-triggered corner traffic, p=0.5     (5 + 5)  replicates 2D batch E
#   s3_cross / _fix           shared-benchmark junction crossers only     (3 + 3)
#   s3_canon / _fix           all five shared-benchmark movers            (3 + 3)
# Evaluation: 2048 paired episodes, each run's own task reward; no_look = counterfactual.
cd "$(dirname "$0")"
PY=${PY:-~/miniforge3/bin/python}
mkdir -p logs_3d runs_3d
st() { echo "$(date '+%F %T') $*" >> logs_3d/STATUS; }
st "rule baselines start"
rm -f results_rules_3d.jsonl
for sc in s3_static s3_lane_base s3_lane_trig; do
  $PY rules_shared.py $sc react_mem,wait2,peek,sham_fwd,oracle results_rules_3d.jsonl '{"look_yaw": 0.7, "planner": "stop"}' >> logs_3d/rules.log 2>&1
done
for sc in s3_cross s3_canon s3_canon_trig; do
  $PY rules_shared.py $sc react_mem,wait2,peek,sham_fwd,oracle results_rules_3d.jsonl '{"look_yaw": 0.7, "planner": "dwa"}' >> logs_3d/rules.log 2>&1
done
st "rule baselines done"
: > queue_3d.txt
q() { for s in $(seq 0 $(($2 - 1))); do echo "train.py $1 $s runs_3d" >> queue_3d.txt; done; }
q s3_lane_trig 5; q s3_lane_trig_fix 5
q s3_lane_base 3; q s3_lane_base_fix 3
q s3_cross 3; q s3_cross_fix 3
q s3_canon 3; q s3_canon_fix 3
q s3_static 2
st "batch 3D-A start ($(wc -l < queue_3d.txt) runs, PAR=${PAR:-6})"
cat queue_3d.txt | xargs -P ${PAR:-6} -L 1 sh -c "$PY \$0 --cond \$1 --seed \$2 --out \$3 > logs_3d/\$1_s\$2.log 2>&1"
st "batch 3D-A training done"
$PY eval_shared.py "runs_3d/*/policy.pt" results_3d.jsonl '{}' > logs_3d/eval.log 2>&1
st "batch 3D-A eval done"
$PY eval_shared.py "runs_3d/*/policy.pt" results_3d_nolook.jsonl '{"no_look": true}' >> logs_3d/eval.log 2>&1
st "ALLDONE"
