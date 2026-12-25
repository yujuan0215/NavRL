#!/usr/bin/env bash
# E5 closed-loop evaluation (xinti 2026-12-23). Same D / D+S conditions and
# shared settings as coordination/data_record.sh (P10 + Local), only the
# coordination.mode (and its checkpoint) changes between arms.
#   usage: e5_run.sh RUN_ROOT "arms" "seeds" "conditions"
#   arms: base cv belief priv, and cvg beliefg privg (yield gate on)
set -uo pipefail
cd /workspace/xinti-wm-fix-20261223/NavRL-l5
export PYTHONPATH=$PWD/benchmark:$PWD
export NAVRL_PUBMEM_CKPT=${NAVRL_PUBMEM_CKPT:-/workspace/xinti-wm-fix-20261223/mem/ckpt/mem_public.pt}
export NAVRL_MEM_CKPT=${NAVRL_MEM_CKPT:-/workspace/xinti-wm-fix-20261223/mem/ckpt/mem_w60_times.pt}
PY=/isaac-sim/python.sh
RUN_ROOT=$1; ARMS=($2); SEEDS=($3); CONDS=(${4:-D D+S})
CKPT=${E5_CKPT:-/workspace/xinti-wm-fix-20261223/runs/trans_v3_all_s42/best.pt}
mkdir -p "$RUN_ROOT"
COMMON=(--set method.speed=0.6 --set method.coordination.frequency_hz=62
  --set method.coordination.cost_speed_mps=0.6 --set method.coordination.distance=legacy_grid_manhattan
  --set method.coordination.stale_forecast=truncate --set method.coordination.early_return=log_only
  --set method.coordination.deadline_s=120.0 --set method.coordination.opening=partition
  --set method.coordination.partition_penalty_s=20.0 --set method.coordination.team_size=4
  --set method.coordination.plan_speed_mps=0.6 --set method.coordination.takeover=schedule
  --set method.coordination.takeover_margin_s=5.0 --set method.coordination.overdue_s=15.0
  --set method.coordination.device=cpu
  --set method.coordination.occupancy_mode=plan --set method.coordination.local_improvement=task_reassignment)
E5_ENV=${E5_ENV:-open}   # open | warehouse
if [[ $E5_ENV == warehouse ]]; then
  COMMON=(${COMMON[@]/method.coordination.distance=legacy_grid_manhattan/method.coordination.distance=nominal_astar})
  COMMON+=(--set information.map_prior=true --set method.coordination.peers=typed_peer_uav)
fi
arm_set() {
  # suffix g = same arm with the E5 yield/hold gate on
  local a=$1 g=""
  [[ $a == *g ]] && { a=${a%g}; g="--set method.coordination.yield_gate=on"; }
  # suffix e = expected-conflict takeover (xinti 2026-12-24)
  [[ $a == schede ]] && a=basee
  [[ $a == basee || $a == cve || $a == beliefe || $a == prive ]] && { a=${a%e}; g="--set method.coordination.takeover=expected_conflict"; }
  # filte / filtbe = expected-conflict claims with the lateness filter (xinti 2026-12-24)
  [[ $a == filte ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_filter"; }
  [[ $a == meme ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_mem"; }
  [[ $a == pubfe ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_pubfilt"; }
  [[ $a == schpe ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_schedpub"; }
  [[ $a == pspe ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_pubselfpriv"; }
  [[ $a == ppsf ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_filter_selfpub"; }
  [[ $a == ppsm ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_mem_selfpub"; }
  [[ $a == pvfe ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_pubveto"; }
  [[ $a == mvfe ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_mv"; }
  [[ $a == pubme ]] && { a=base; g="--set method.coordination.takeover=expected_conflict_pubmem"; }
  [[ $a == filtbe ]] && { a=belief; g="--set method.coordination.takeover=expected_conflict_filter"; }
  echo -n "$g "
  case "$a" in
    base) echo "--set method.coordination.mode=none --set method.coordination.checkpoint=null --set method.coordination.checkpoint_sha256=null" ;;
    cv) echo "--set method.coordination.mode=cv --set method.coordination.checkpoint=null --set method.coordination.checkpoint_sha256=null" ;;
    belief) echo "--set method.coordination.mode=belief_v3 --set method.coordination.checkpoint=$CKPT --set method.coordination.checkpoint_sha256=null" ;;
    priv) echo "--set method.coordination.mode=privileged --set method.coordination.checkpoint=null --set method.coordination.checkpoint_sha256=null" ;;
  esac
}
for seed in "${SEEDS[@]}"; do
  dur=$($PY -B -c "from coordination.perturb import seed_durations; print(seed_durations($seed))" 2>/dev/null | tail -n1 | tr -d ' ')
  bank=$RUN_ROOT/banks/seed$seed.json; mkdir -p $RUN_ROOT/banks
  printf '[{"seed": %s, "phase": [], "frequencies": [], "initial_obstacles": []}]\n' "$seed" > $bank
  for cond in "${CONDS[@]}"; do
    if [[ $cond == D+S ]]; then cfg=coordination_${E5_ENV}_multi_e5_perturbed; extra="--set method.perturbation.start_delay_max_s=8.0 --set method.perturbation.start_delay_uavs=all"
    elif [[ $cond == D+L ]]; then cfg=coordination_${E5_ENV}_multi_e5_perturbed; extra="--set method.perturbation.start_delay_max_s=${E5_LATE_MAX:-60.0} --set method.perturbation.start_delay_uavs=one"; export NAVRL_E5_LONG_DELAY=1
    elif [[ $cond == D+F ]]; then cfg=coordination_${E5_ENV}_multi_e5_perturbed; extra="--set method.perturbation.start_delay_max_s=0.0 --set method.perturbation.stall_max_s=${E5_STALL_MAX:-40.0}"
    else cfg=coordination_${E5_ENV}_multi_e5; extra=""; fi
    for arm in "${ARMS[@]}"; do
      out=$RUN_ROOT/$cond/$arm/seed$seed; log=$RUN_ROOT/logs/$cond/$arm/seed$seed.log
      [[ -e $out ]] && { echo "skip existing $out"; continue; }
      mkdir -p $(dirname $out) $(dirname $log)
      timeout 1800 $PY -B coordination/launch.py eval --config $cfg --record --headless --shutdown-mode fast \
        --scenario-bank $bank ${E5_PROFILE:+--profile $E5_PROFILE} ${E5_METHOD:+--method $E5_METHOD} "${COMMON[@]}" $(arm_set $arm) $extra \
        --set "scenario.station_service_durations_s=$dur" --output-dir $out > $log 2>&1
      st=$?
      ok=FAILED; grep -q NAVRL_RUN_COMPLETE $log && [[ $st -eq 0 && -s $out/traces/seed$seed.json ]] && ok=COMPLETE
      echo "$cond $arm seed=$seed exit=$st $ok"
    done
  done
done
