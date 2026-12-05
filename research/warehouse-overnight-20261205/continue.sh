#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
exec 9>continue.lock
flock -n 9 || exit 1
here=/workspace/overnight-20261205
mkdir -p followup
run(){
 local name=$1
 shift
 echo "$(date -Is) RUN $name" >> followup/status
 for attempt in 1 2; do
  docker exec -w "$here" isaac-sim-gui /isaac-sim/python.sh run.py "$@" --out "followup/$name" > "followup/$name.$attempt.log" 2>&1 && { echo "$(date -Is) DONE $name" >> followup/status; return 0; }
 done
 echo "$(date -Is) FAILED $name" >> followup/status
 return 1
}
wins(){ python3 -c 'import csv,sys;r=list(csv.DictReader(open(sys.argv[1])));assert len(r)==int(sys.argv[2]);print(sum(int(x["success"]) for x in r))' "followup/$1/episodes.csv" "$2"; }
dev=(45101 45102 45103 45104 45105 45106)
heldout=($(seq 49101 49148))
run outer_dev eval --outer-route --conditions opaque --cases "${dev[@]}" || true
selected=
for seed in 1 2 3; do
 for reward in original safety clearance; do
  n=ppo_${reward}_s${seed}
  static=/workspace/warehouse-curriculum-20261204/ppo_curr_original_static/policy.pt
  run "${n}_cross" train --method ppo --seed "$seed" --reward "$reward" --movers crossing --frames 524288 --checkpoint "$static" || continue
  run "${n}_cross_dev" eval --movers crossing --checkpoint "followup/${n}_cross/policy.pt" --conditions opaque --cases "${dev[@]}" || continue
  w=$(wins "${n}_cross_dev" 6) || continue
  echo "CROSS $n $w/6" >> followup/status
  run "$n" train --method ppo --seed "$seed" --reward "$reward" --frames 1048576 --checkpoint "followup/${n}_cross/policy.pt" || continue
  run "${n}_dev" eval --checkpoint "followup/$n/policy.pt" --conditions opaque --cases "${dev[@]}" || continue
  w=$(wins "${n}_dev" 6) || continue
  echo "DEV $n $w/6" >> followup/status
  if [[ $w == 6 ]]; then selected=$n; break 2; fi
 done
done
if [[ -n $selected ]] && run heldout eval --checkpoint "followup/$selected/policy.pt" --conditions opaque --cases "${heldout[@]}"; then
 w=$(wins heldout 48)
 echo "HELDOUT $selected $w/48" >> followup/status
 if [[ $w == 48 ]]; then run no_side eval --checkpoint "followup/$selected/policy.pt" --conditions no_side --cases "${heldout[@]}" || true; fi
fi
echo "$(date -Is) FINISHED" >> followup/status
