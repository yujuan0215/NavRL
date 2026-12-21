#!/usr/bin/env bash
# Detached: one checkpoint on S1, S2, S3 through the shared runner (S2/S3: placeholder allocator, zero durations).
#   nohup setsid bash research/tsaiying_nav/queue_one_s1_s3.sh RESULTS_DIR CKPT </dev/null > RESULTS_DIR.status.log 2>&1 &
set -uo pipefail
RES=${1:?results dir}; CK=${2:?checkpoint}; mkdir -p "$RES"
cd "$(dirname "$0")/../.."
exec 9>"$RES/queue.lock"; flock -n 9 || exit 1
export TIMEOUT=${TIMEOUT:-10800}
ZERO12='[0,0,0,0,0,0,0,0,0,0,0,0]'
seeds12='evaluation.seeds=[10000,10001,10002,10003,10004,10005,10006,10007,10008,10009,10010,10011]'
seeds4='evaluation.seeds=[10000,10001,10002,10003]'
run() { local name=$1 scen=$2 seeds=$3; shift 3
  echo "$(date -Is) START $name"
  bash research/tsaiying_nav/run_shared.sh "$RES/$name" "$CK" eval --scenario "$scen" --override "$seeds" "$@" > "$RES/$name.log" 2>&1 \
    && echo "$(date -Is) DONE $name" || echo "$(date -Is) FAILED(or timeout) $name"; }
ALLOC=(--allocator research.tsaiying_nav.simple_allocator:create --override "scenario.station_service_durations_s=$ZERO12")
run S1 warehouse_single "$seeds12"
run S2 open_multi "$seeds4" "${ALLOC[@]}"
run S3 warehouse_multi "$seeds4" "${ALLOC[@]}"
echo "$(date -Is) FINISHED"
