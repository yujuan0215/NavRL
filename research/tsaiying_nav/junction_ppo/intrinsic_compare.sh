#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p intrinsic_compare
exec 9>run.lock
flock -n 9
work=/workspace/shared-benchmark-v2-ppo
initial=timing_curriculum/train_60108/policy.pt
run(){ docker exec -e JUNCTION_CONFIG="${JUNCTION_CONFIG:-junction.yaml}" -w "$work" isaac-sim-gui /isaac-sim/python.sh run_intrinsic.py "$@"; }
mapfile -t cases < <(seq 50701 50748)
out=intrinsic_compare
echo "$(date -Is) EVAL no_traffic"
JUNCTION_CONFIG=junction_no_traffic.yaml run eval --intersection --checkpoint "$initial" --out "$out/no_traffic" --conditions opaque --cases "${cases[@]}" > "$out/no_traffic.log" 2>&1
echo "$(date -Is) SMOKE intrinsic"
run train --intersection --reward shared2d_intrinsic --checkpoint "$initial" --seed 61001 --frames 1024 --out "$out/smoke" > "$out/smoke.log" 2>&1
for reward in shared2d_ttc shared2d_intrinsic; do
 ckpt=$initial
 for seed in 61001 61002 61003; do
  d="$out/${reward}_$seed"
  echo "$(date -Is) TRAIN $d"
  run train --intersection --reward "$reward" --checkpoint "$ckpt" --seed "$seed" --frames 65536 --out "$d" > "$d.log" 2>&1
  ckpt="$d/policy.pt"
 done
 echo "$(date -Is) EVAL $reward"
 run eval --intersection --reward shared2d_intrinsic --checkpoint "$ckpt" --out "$out/${reward}_eval" --conditions opaque --cases "${cases[@]}" > "$out/${reward}_eval.log" 2>&1
done
echo "$(date -Is) FINISHED"
