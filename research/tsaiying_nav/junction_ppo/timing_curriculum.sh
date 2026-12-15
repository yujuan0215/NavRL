#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p timing_curriculum
exec 9>run.lock
flock -n 9
work=/workspace/shared-benchmark-v2-ppo
run(){ docker exec -w "$work" isaac-sim-gui /isaac-sim/python.sh run.py "$@"; }
initial=shared2d_ttc_s907/policy.pt
checkpoint=$initial
for seed in 60101 60102 60103 60104 60105 60106 60107 60108; do
 out=timing_curriculum/train_$seed
 echo "$(date -Is) TRAIN $seed"
 run train --intersection --reward shared2d_ttc --seed "$seed" --frames 65536 --checkpoint "$checkpoint" --out "$out" > "$out.log" 2>&1
 checkpoint="$out/policy.pt"
done
cases=($(seq 50601 50648))
for name in before after; do
 if [[ $name == before ]]; then model=$initial; else model=$checkpoint; fi
 out=timing_curriculum/$name
 echo "$(date -Is) EVAL $name"
 run eval --intersection --checkpoint "$model" --out "$out" --conditions opaque --cases "${cases[@]}" > "$out.log" 2>&1
done
echo "$(date -Is) FINISHED"
