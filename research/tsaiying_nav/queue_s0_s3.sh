#!/usr/bin/env bash
# Detached queue (5060): each policy on S0..S3 through the shared runner. Run from a staged full checkout:
#   nohup setsid bash research/tsaiying_nav/queue_s0_s3.sh RESULTS_DIR </dev/null > RESULTS_DIR.status.log 2>&1 &
# S2/S3 use a placeholder modulo allocator and zero service durations (arrival only): NOT canonical durations.
set -uo pipefail
RES=${1:?results dir}; mkdir -p "$RES"
cd "$(dirname "$0")/../.."
exec 9>"$RES/queue.lock"; flock -n 9 || exit 1
W=/home/r14922114/Desktop/isaacsim-workspace/shared-benchmark-v2-ppo
declare -A CK=(
  [shared2d_s907]="$W/shared2d_s907/policy.pt"
  [shared2d_ttc_s907]="$W/shared2d_ttc_s907/policy.pt"
  [shared2d_terminal_s907]="$W/shared2d_terminal_s907/policy.pt"
  [timing_after_60108]="$W/timing_curriculum/train_60108/policy.pt"
)
S12=12; ZERO12='[0,0,0,0,0,0,0,0,0,0,0,0]'
seeds12='evaluation.seeds=[10000,10001,10002,10003,10004,10005,10006,10007,10008,10009,10010,10011]'
seeds4='evaluation.seeds=[10000,10001,10002,10003]'
run() {  # name scenario ckpt seeds extra...
  local name=$1 scen=$2 ck=$3 seeds=$4; shift 4
  echo "$(date -Is) START $name"
  bash research/tsaiying_nav/run_shared.sh "$RES/$name" "$ck" eval --scenario "$scen" --override "$seeds" "$@" > "$RES/$name.log" 2>&1 \
    && echo "$(date -Is) DONE $name" || echo "$(date -Is) FAILED $name"
}
ALLOC=(--allocator research.tsaiying_nav.simple_allocator:create --override "scenario.station_service_durations_s=$ZERO12")
for pol in shared2d_ttc_s907 timing_after_60108 shared2d_s907 shared2d_terminal_s907; do
  ck=${CK[$pol]}
  run "S0_$pol" open_single "$ck" "$seeds12" --override scenario.num_scripted_obstacles=5
  run "S1_$pol" warehouse_single "$ck" "$seeds12"
  run "S2_$pol" open_multi "$ck" "$seeds4" "${ALLOC[@]}"
  run "S3_$pol" warehouse_multi "$ck" "$seeds4" "${ALLOC[@]}"
done
# shared historical PPO adapter, zero-shot reference
ck=$PWD/quick-demos/ckpts/navrl_checkpoint.pt
export NAVRL_METHOD=ppo
run "S0_navrl_ref" open_single "$ck" "$seeds12" --override scenario.num_scripted_obstacles=5
run "S1_navrl_ref" warehouse_single "$ck" "$seeds12"
echo "$(date -Is) FINISHED"
