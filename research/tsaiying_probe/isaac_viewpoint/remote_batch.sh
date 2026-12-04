#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
exec 9>batch.lock
flock -n 9 || exit 1
mkdir -p logs
printf 'START\t%s\n' "$(date -Is)" >> status.tsv
run() {
    local label=$1
    shift
    printf 'RUN\t%s\t%s\n' "$label" "$(date -Is)" >> status.tsv
    if docker exec -w /workspace/isaac-viewpoint-batch-20261204 isaac-sim-gui /isaac-sim/python.sh run.py "$@" > "logs/$label.log" 2>&1; then
        printf 'DONE\t%s\t%s\n' "$label" "$(date -Is)" >> status.tsv
        return 0
    fi
    printf 'FAILED\t%s\t%s\n' "$label" "$(date -Is)" >> status.tsv
    return 1
}
mapfile -t cases < cases.txt
old=/workspace/isaac-viewpoint-20261204
for method in grpo gr2po; do
    run "smoke_$method" train --method "$method" --intersection --frames 1024 --out "smoke_$method" || true
done
run prior_intersection eval --intersection --checkpoint "$old/intersection/policy.pt" --out prior_intersection --cases "${cases[@]}" || true
run prior_warehouse eval --checkpoint "$old/planar/policy.pt" --out prior_warehouse --cases "${cases[@]}" || true
for seed in 0 1; do
    for scene in intersection warehouse; do
        scene_args=()
        [[ $scene == intersection ]] && scene_args=(--intersection)
        for method in ppo grpo gr2po; do
            name="${scene}_${method}_s${seed}"
            if [[ $method != ppo ]] && ! grep -q TRAIN_COMPLETE "logs/smoke_$method.log"; then
                printf 'SKIPPED\t%s\t%s\n' "$name" "$(date -Is)" >> status.tsv
                continue
            fi
            if run "train_$name" train "${scene_args[@]}" --method "$method" --seed "$seed" --frames 262144 --out "$name"; then
                run "eval_$name" eval "${scene_args[@]}" --method "$method" --seed "$seed" --checkpoint "$name/policy.pt" --out "${name}_eval" --cases "${cases[@]}" || true
            fi
        done
    done
done
printf 'QUEUE_FINISHED\t%s\n' "$(date -Is)" >> status.tsv
