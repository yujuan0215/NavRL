#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
exec 9>run.lock
flock -n 9 || exit 1
work=/workspace/shared-benchmark-v2-ppo
initial=/workspace/shared-benchmark-junction-r1/shared2d_phase307/policy.pt
run(){ docker exec -w "$work" isaac-sim-gui /isaac-sim/python.sh run.py "$@"; }
mkdir -p logs
cases=($(seq 50401 50448))
holdout=($(seq 50501 50548))
for reward in shared2d shared2d_ttc shared2d_terminal; do
 name=smoke_$reward
 echo "$(date -Is) SMOKE $reward"
 if ! run train --intersection --reward "$reward" --seed 701 --frames 1024 --checkpoint "$initial" --out "$name" >"logs/$name.log" 2>&1; then
  echo "$(date -Is) SMOKE_FAILED $reward"; exit 1
 fi
done
for reward in shared2d shared2d_ttc shared2d_terminal; do
 for seed in 701 809 907; do
  name=${reward}_s${seed}
  echo "$(date -Is) TRAIN $name"
  run train --intersection --reward "$reward" --seed "$seed" --frames 196608 --checkpoint "$initial" --out "$name" >"logs/$name.log" 2>&1 || { echo "FAILED $name"; continue; }
  echo "$(date -Is) EVAL $name"
  run eval --intersection --checkpoint "$name/policy.pt" --out "${name}_eval" --conditions opaque --cases "${cases[@]}" >"logs/${name}_eval.log" 2>&1 || echo "FAILED ${name}_eval"
 done
done
python3 - <<'PY' > selection.txt
import csv,glob,pathlib
r=[]
for p in glob.glob('*_eval/episodes.csv'):
 rows=list(csv.DictReader(open(p)))
 if len(rows)==48:r.append((sum(int(x['success']) for x in rows),pathlib.Path(p).parent.name[:-5]))
if len(r)==9:
 n,name=max(r)
 if n>=44:print(name)
PY
if [[ -s selection.txt ]]; then
 name=$(cat selection.txt)
 echo "$(date -Is) HOLDOUT $name"
 run eval --intersection --checkpoint "$name/policy.pt" --out "${name}_holdout" --conditions opaque --cases "${holdout[@]}" >"logs/${name}_holdout.log" 2>&1 || echo "FAILED ${name}_holdout"
fi
echo "$(date -Is) FINISHED"
