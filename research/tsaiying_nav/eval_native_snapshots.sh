#!/usr/bin/env bash
# 5070: dev-seed scoring of every snapshot in a training dir, then the best one once on 10000-10011.
#   bash eval_native_snapshots.sh OUTDIR TRAIN_RUN_DIR
set -uo pipefail
OUT=${1:?}; RUN=${2:?}; cd "$(dirname "$0")/../.."; mkdir -p "$OUT"
PY=/usr/local/bin/navrl-python
export TIMEOUT=${TIMEOUT:-5400}
dev='evaluation.seeds=[20000,20001,20002,20003,20004,20005,20006,20007,20008,20009,20010,20011]'
score() { $PY -c "import json,sys;E=json.load(open(sys.argv[1]));print(sum(bool(e['mission_success']) for e in E),len(E))" "$1"; }
best=""; bestn=-1
for ck in "$RUN"/policy_*k.pt "$RUN"/policy.pt; do
  name=dev_$(basename "$ck" .pt)
  echo "$(date -Is) DEV $name"
  bash research/tsaiying_nav/${RUN_SH:-run_native.sh} "$OUT/$name" "$ck" eval ${EVAL_ARGS:---scenario open_single --override scenario.num_scripted_obstacles=5} --override "$dev" > "$OUT/$name.log" 2>&1
  r=$(score "$OUT/$name/run/episodes.json" 2>/dev/null) || { echo "FAILED $name"; continue; }
  echo "$(date -Is) DEV_RESULT $name $r"; n=${r%% *}
  if (( n > bestn )); then bestn=$n; best=$ck; fi
done
echo "$(date -Is) BEST $best dev=$bestn"
bash research/tsaiying_nav/${RUN_SH:-run_native.sh} "$OUT/test12" "$best" eval ${EVAL_ARGS:---scenario open_single --override scenario.num_scripted_obstacles=5} \
  --override 'evaluation.seeds=[10000,10001,10002,10003,10004,10005,10006,10007,10008,10009,10010,10011]' > "$OUT/test12.log" 2>&1
echo "$(date -Is) TEST12 $(score "$OUT/test12/run/episodes.json")"
echo "$(date -Is) FINISHED"
