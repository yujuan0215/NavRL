#!/usr/bin/env bash
# Detached S0 curriculum: crossers only -> + oncoming UAV -> all five, each stage warm-started from the previous
# one (reads only). The last stage's snapshots are scored on 12 dev seeds (20000-20011, never trained on); the best
# is run once on the canonical seeds 10000-10011.
#   nohup setsid bash research/tsaiying_nav/queue_curriculum_s0.sh DIR INIT.pt [train_s0.py args...] </dev/null > DIR.status.log 2>&1 &
set -uo pipefail
DIR=${1:?dir}; INIT=${2:?init}; shift 2
cd "$(dirname "$0")/../.."
mkdir -p "$DIR"; exec 9>"$DIR/queue.lock"; flock -n 9 || exit 1
prev=$INIT; n=0
for spec in "0,1:500000:100000" "0,1,2:500000:100000" "0,1,2,3,4:600000:100000"; do
  IFS=: read active frames snap <<< "$spec"; n=$((n+1))
  echo "$(date -Is) STAGE$n active=$active frames=$frames"
  bash research/tsaiying_nav/train_s0.sh "$DIR/stage$n" "$prev" --active "$active" --frames "$frames" --snapshot-every "$snap" --seed "$n" "$@" \
    > "$DIR/stage$n.log" 2>&1 || { echo "$(date -Is) STAGE$n FAILED"; exit 1; }
  python3 - "$DIR/stage$n/run/history.json" <<'PY'
import json,sys,statistics as S
H=[h for h in json.load(open(sys.argv[1])) if 'success' in h]; t=H[-len(H)//5:]
print('train tail: success',round(S.mean(h['success'] for h in t),2),'collision',round(S.mean(h['collision'] for h in t),2),'timeout',round(S.mean(h['timeout'] for h in t),2))
PY
  prev="$DIR/stage$n/run/policy.pt"
done
dev='evaluation.seeds=[20000,20001,20002,20003,20004,20005,20006,20007,20008,20009,20010,20011]'
best=""; bestn=-1
for ck in "$DIR"/stage3/run/policy_*k.pt "$DIR"/stage3/run/policy.pt; do
  name=dev_$(basename "$ck" .pt)
  bash research/tsaiying_nav/run_shared.sh "$DIR/$name" "$ck" eval --scenario open_single --override scenario.num_scripted_obstacles=5 --override "$dev" > "$DIR/$name.log" 2>&1 || { echo "FAILED $name"; continue; }
  k=$(python3 -c "import json;print(sum(e['mission_success'] for e in json.load(open('$DIR/$name/run/episodes.json'))))")
  echo "$(date -Is) DEV_RESULT $name $k/12"
  if (( k > bestn )); then bestn=$k; best=$ck; fi
done
echo "$(date -Is) BEST $best dev=$bestn/12"
bash research/tsaiying_nav/run_shared.sh "$DIR/test12" "$best" eval --scenario open_single --override scenario.num_scripted_obstacles=5 \
  --override 'evaluation.seeds=[10000,10001,10002,10003,10004,10005,10006,10007,10008,10009,10010,10011]' > "$DIR/test12.log" 2>&1
python3 -c "import json;E=json.load(open('$DIR/test12/run/episodes.json'));print('TEST12',sum(e['mission_success'] for e in E),'/',len(E))"
echo "$(date -Is) FINISHED"
