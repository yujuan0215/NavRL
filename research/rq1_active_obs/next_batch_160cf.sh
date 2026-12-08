#!/usr/bin/env bash
# 160 deg counterfactual evaluations (no training; existing checkpoints, same 2048 paired episodes as
# results_shared.jsonl / results_shared90.jsonl):
#   no_side : drop sightings that a ray from the aisle centreline (same x, y=0) would not get
#             (teammate's Isaac definition) -> does the converged policy use side-step information?
#   no_look : drop sightings that need the head turned away from the goal (160 deg not done before)
cd "$(dirname "$0")"
PY=${PY:-~/miniforge3/bin/python}
mkdir -p logs_shared160cf
st() { echo "$(date '+%F %T') $*" >> logs_shared160cf/STATUS; }
st "160cf start ($(ls runs_shared/*/policy.pt | wc -l) checkpoints at 160 deg)"
$PY eval_shared.py "runs_shared/*/policy.pt" results_shared_noside.jsonl '{"no_side": true}' > logs_shared160cf/eval.log 2>&1
st "no_side 160 done"
$PY eval_shared.py "runs_shared/*/policy.pt" results_shared_nolook.jsonl '{"no_look": true}' >> logs_shared160cf/eval.log 2>&1
st "no_look 160 done"
$PY eval_shared.py "runs_shared90/*_fix_s[0-9]/policy.pt" results_shared90_noside.jsonl '{"no_side": true}' >> logs_shared160cf/eval.log 2>&1
st "no_side 90 (head locked) done"
st "ALLDONE"
