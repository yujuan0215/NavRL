#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
exec 9>night.lock
flock -n 9 || exit 1
base=/workspace/warehouse-curriculum-20261204
here=/workspace/overnight-20261205
mkdir -p logs
dev=(45101 45102 45103 45104 45105 45106)
testcases=($(seq 49101 49148))
run(){
 local name=$1; shift
 echo "$(date -Is) RUN $name" >> status
 for attempt in 1 2; do
 docker exec -w "$here" isaac-sim-gui /isaac-sim/python.sh run.py "$@" > "logs/$name.$attempt" 2>&1 && { echo "$(date -Is) DONE $name" >>status; return 0; }
 done
 echo "$(date -Is) FAILED $name" >>status; return 1
}
wins(){ python3 -c 'import csv,sys;r=list(csv.DictReader(open(sys.argv[1]+"/episodes.csv")));assert len(r)==int(sys.argv[2]);print(sum(int(x["success"]) for x in r))' "$1" "$2"; }
for mode in keep refuge; do
 run diag_$mode eval --aisle local --fallback "$mode" --approach-cap --out diag_$mode --conditions opaque --cases 47101 47102 47103 47104 47105 47106 47201 47202 47203 47204 47205 47206 || true
done
best=-1
for method in ppo gr2po grpo a2c; do
 for reward in clearance original safety; do
 n=${method}_$reward
 run "$n" train --method "$method" --reward "$reward" --frames 262144 --checkpoint "$base/ppo_curr_original_static/policy.pt" --out "$n" || continue
 run dev_$n eval --checkpoint "$n/policy.pt" --out dev_$n --conditions opaque --cases "${dev[@]}" || continue
 w=$(wins dev_$n 6) || continue
 echo "DEV $n $w/6" >>status
 if ((w>best)); then best=$w; selected=$n; fi
 if ((best==6)); then break 2; fi
 done
done
if ((best==6)); then
 run heldout eval --checkpoint "$selected/policy.pt" --out heldout --conditions opaque --cases "${testcases[@]}" && { w=$(wins heldout 48); echo "HELDOUT $selected $w/48" >>status; if [[ $w == 48 ]]; then run no_side eval --checkpoint "$selected/policy.pt" --out no_side --conditions no_side --cases "${testcases[@]}"; fi; }
fi
echo "$(date -Is) FINISHED best_dev=$best" >>status
