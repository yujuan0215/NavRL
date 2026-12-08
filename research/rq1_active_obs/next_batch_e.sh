#!/usr/bin/env bash
# Batch E: drone-triggered corner traffic (sh90_trig, p=0.5, waiting is free), 90 deg camera, 5 seeds.
# Question: when looking is worth it (rules, batch D), does a free-head RL beat a head-locked RL?
#   sh90_trig / sh90_trig_fix                 crash penalty 10 (original)
#   sh90_trig_rc20 / _rc20_fix / _rc20_pbrs1  crash penalty 20
# Evaluations use each run's own task reward without shaping (pbrs=0); no_look = counterfactual.
cd "$(dirname "$0")"
PY=${PY:-~/miniforge3/bin/python}
mkdir -p logs_shared90e runs_shared90e
st() { echo "$(date '+%F %T') $*" >> logs_shared90e/STATUS; }
: > queue_shared90e.txt
for c in sh90_trig_rc20 sh90_trig_rc20_fix sh90_trig_rc20_pbrs1 sh90_trig sh90_trig_fix; do
  for s in 0 1 2 3 4; do echo "train.py $c $s runs_shared90e" >> queue_shared90e.txt; done
done
st "batch E start ($(wc -l < queue_shared90e.txt) runs)"
cat queue_shared90e.txt | xargs -P ${PAR:-8} -L 1 sh -c "$PY \$0 --cond \$1 --seed \$2 --out \$3 > logs_shared90e/\$1_s\$2.log 2>&1"
st "batch E training done"
OWN='{"pbrs": 0.0}'
NOLOOK='{"pbrs": 0.0, "no_look": true}'
$PY eval_shared.py "runs_shared90e/*/policy.pt" results_shared90e.jsonl "$OWN" > logs_shared90e/eval.log 2>&1
st "batch E eval done"
$PY eval_shared.py "runs_shared90e/*/policy.pt" results_shared90e_nolook.jsonl "$NOLOOK" >> logs_shared90e/eval.log 2>&1
st "ALLDONE"
