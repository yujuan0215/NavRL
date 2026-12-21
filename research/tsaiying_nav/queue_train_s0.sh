#!/usr/bin/env bash
# Detached stage: train on S0, evaluate every snapshot on 24 dev seeds (20000-20023, never trained on), then
# evaluate the best dev snapshot on the canonical seeds 10000-10011 once.
#   nohup setsid bash research/tsaiying_nav/queue_train_s0.sh STAGE_DIR INIT.pt [train_s0.py args...] </dev/null > STAGE_DIR.status.log 2>&1 &
set -uo pipefail
STAGE=${1:?stage dir}; INIT=${2:?init checkpoint}; shift 2
cd "$(dirname "$0")/../.."
mkdir -p "$STAGE"; exec 9>"$STAGE/queue.lock"; flock -n 9 || exit 1
echo "$(date -Is) TRAIN"
bash research/tsaiying_nav/${TRAIN_SH:-train_s0.sh} "$STAGE/train" "$INIT" "$@" > "$STAGE/train.log" 2>&1 || { echo "$(date -Is) TRAIN FAILED"; exit 1; }
dev=${DEV_SEEDS:-'evaluation.seeds=[20000,20001,20002,20003,20004,20005,20006,20007,20008,20009,20010,20011,20012,20013,20014,20015,20016,20017,20018,20019,20020,20021,20022,20023]'}
best=""; bestn=-1
for ck in "$STAGE"/train/run/policy_*k.pt "$STAGE"/train/run/policy.pt; do
  name=dev_$(basename "$ck" .pt)
  echo "$(date -Is) DEV $name"
  bash research/tsaiying_nav/${RUN_SH:-run_shared.sh} "$STAGE/$name" "$ck" eval --scenario open_single --override scenario.num_scripted_obstacles=5 --override "$dev" > "$STAGE/$name.log" 2>&1 || { echo "FAILED $name"; continue; }
  n=$(python3 -c "import json;print(sum(e['mission_success'] for e in json.load(open('$STAGE/$name/run/episodes.json'))))")
  echo "$(date -Is) DEV_RESULT $name $n/24"
  if (( n > bestn )); then bestn=$n; best=$ck; fi
done
echo "$(date -Is) BEST $best dev=$bestn/24"
bash research/tsaiying_nav/${RUN_SH:-run_shared.sh} "$STAGE/test12" "$best" eval --scenario open_single --override scenario.num_scripted_obstacles=5 \
  --override 'evaluation.seeds=[10000,10001,10002,10003,10004,10005,10006,10007,10008,10009,10010,10011]' > "$STAGE/test12.log" 2>&1
python3 -c "import json;E=json.load(open('$STAGE/test12/run/episodes.json'));print('TEST12',sum(e['mission_success'] for e in E),'/',len(E))"
echo "$(date -Is) FINISHED"
