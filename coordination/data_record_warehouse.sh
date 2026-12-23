#!/usr/bin/env bash
# Collect paired Task 4 traces under the official D and D+S conditions.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
PYTHON="${NAVRL_PYTHON:-/isaac-sim/python.sh}"
DATA_ROOT="${TASK4_DATA_ROOT:-/workspace/task4_datasets}"

[[ -x "$PYTHON" ]] || { echo "Runtime Python unavailable at $PYTHON" >&2; exit 1; }
mkdir -p "$DATA_ROOT"
DATA_ROOT="$(cd -- "$DATA_ROOT" && pwd -P)"
case "$DATA_ROOT/" in
    "$PROJECT_ROOT/"*)
        echo "Raw data output must be outside the repository: $PROJECT_ROOT" >&2
        exit 1
        ;;
esac

STAMP="${TASK4_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="$DATA_ROOT/task4_wm_dataset_$STAMP"
mkdir -- "$RUN_ROOT" || {
    echo "Refusing to reuse output path: $RUN_ROOT" >&2
    exit 1
}

cd "$PROJECT_ROOT" || exit 1
export PYTHONPATH="$PROJECT_ROOT/benchmark:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

METHODS=(greedy p10 local)
PROFILES=(
    coordination_warehouse_multi
    coordination_warehouse_multi_occupancy
    coordination_warehouse_multi_occupancy_local
)

# Keep these shared settings aligned with runs/run_occupancy_evaluation.sh.
COMMON_SET=(
    --set method.speed=0.6
    --set method.coordination.mode=none
    --set method.coordination.checkpoint=null
    --set method.coordination.checkpoint_sha256=null
    --set method.coordination.frequency_hz=62
    # --set method.coordination.sample_period_s=0.25
    # --set method.coordination.decision_interval_s=1.0
    # --set method.coordination.hold_s=5.0
    # --set method.coordination.margin=3.5
    # --set method.coordination.conflict_cost=7.0
    # --set method.coordination.strong_threshold=1.2
    # --set method.coordination.wait_s=1.0
    # --set method.coordination.conflict_radius=1.0
    --set method.coordination.cost_speed_mps=0.6
    --set method.coordination.stale_forecast=truncate
    --set method.coordination.early_return=log_only
    --set method.coordination.deadline_s=120.0
    # --set method.coordination.return_speed_mps=0.45
    # --set method.coordination.return_margin_s=10.0
    # --set method.coordination.track_max_age_s=3.0
    # --set method.coordination.association_gate_m=0.8
    # --set method.coordination.gate_growth_mps=0.5
    # --set method.coordination.history_len=12
    # --set method.coordination.peers=all_valid_slots
    --set method.coordination.opening=partition
    --set method.coordination.partition_penalty_s=20.0
    --set method.coordination.team_size=4
    --set method.coordination.plan_speed_mps=0.6
    --set method.coordination.takeover=schedule
    --set method.coordination.takeover_margin_s=5.0
    --set method.coordination.overdue_s=15.0
    # --set method.coordination.clearance_m=0.8
    # --set method.coordination.pre_arrival_s=1.0
    # --set method.coordination.linger_s=2.0
    # --set method.coordination.occupancy_penalty_s=10.0
    # --set method.coordination.local_improvement_lambda_s=10.0
    # --set method.coordination.local_improvement_max_iterations=20
    --set method.coordination.device=cpu
    # for warehouse
    --set information.map_prior=true
    --set method.coordination.distance=nominal_astar
    --set method.coordination.peers=typed_peer_uav
)

DS_SET=(
    --set method.perturbation.start_delay_max_s=8.0
    --set method.perturbation.start_delay_uavs=all
)

method_config() {
    case "$1" in
        greedy) printf '%s\n' "${PROFILES[0]}" ;;
        p10) printf '%s\n' "${PROFILES[1]}" ;;
        local) printf '%s\n' "${PROFILES[2]}" ;;
        *) return 2 ;;
    esac
}

treatment_set() {
    case "$1" in
        greedy)
            printf '%s\n' 'method.coordination.occupancy_mode="off"' \
                          'method.coordination.local_improvement="off"'
            ;;
        p10)
            printf '%s\n' 'method.coordination.occupancy_mode=plan' \
                          'method.coordination.local_improvement="off"'
            ;;
        local)
            printf '%s\n' 'method.coordination.occupancy_mode=plan' \
                          'method.coordination.local_improvement=task_reassignment'
            ;;
        *) return 2 ;;
    esac
}

config_for() {
    if [[ "$1" == "D+S" ]]; then
        printf '%s\n' coordination_warehouse_multi_perturbed
    else
        method_config "$2"
    fi
}

validate_configs() {
    local condition method config log status
    local -a treatment_lines command
    mkdir -p "$RUN_ROOT/preflight"
    for condition in D "D+S"; do
        for method in "${METHODS[@]}"; do
            config="$(config_for "$condition" "$method")" || return 1
            mapfile -t treatment_lines < <(treatment_set "$method")
            log="$RUN_ROOT/preflight/${condition}_${method}.log"
            command=("$PYTHON" -B coordination/launch.py validate
                --config "$config" "${COMMON_SET[@]}"
                --set "${treatment_lines[0]}" --set "${treatment_lines[1]}")
            if [[ "$condition" == "D+S" ]]; then
                command+=("${DS_SET[@]}")
            fi
            "${command[@]}" > "$log" 2>&1
            status=$?
            printf '%s\n' "$status" > "$RUN_ROOT/preflight/${condition}_${method}.exit_code.txt"
            if [[ "$status" -ne 0 ]]; then
                echo "Preflight failed for $condition/$method; see $log" >&2
                return "$status"
            fi
        done
    done
}

write_banks() {
    local seed="$1"
    mkdir -p "$RUN_ROOT/banks/D" "$RUN_ROOT/banks/D+S"
    # The formal open_multi scenario has zero scripted obstacles. D is the
    # seed-specific station-duration profile; D+S adds allocator start delays.
    # Keep separate bank files/directories while preserving identical paired
    # scenario inputs; do not invent phase/frequency/obstacle perturbations.
    printf '[{"seed": %s, "phase": [], "frequencies": [], "initial_obstacles": []}]\n' \
        "$seed" > "$RUN_ROOT/banks/D/seed$seed.json"
    printf '[{"seed": %s, "phase": [], "frequencies": [], "initial_obstacles": []}]\n' \
        "$seed" > "$RUN_ROOT/banks/D+S/seed$seed.json"
    cmp -s "$RUN_ROOT/banks/D/seed$seed.json" "$RUN_ROOT/banks/D+S/seed$seed.json"
}

run_one() {
    local condition="$1" method="$2" split="$3" seed="$4" duration="$5"
    local config profile bank out log trace_json status
    local -a treatment_lines command

    config="$(config_for "$condition" "$method")" || return 1
    profile="$(method_config "$method")" || return 1
    bank="$RUN_ROOT/banks/$condition/seed$seed.json"
    out="$RUN_ROOT/raw/$condition/$split/$profile/seed$seed"
    log="$RUN_ROOT/logs/$condition/$split/$profile/seed$seed.log"
    trace_json="$out/traces/seed$seed.json"
    mkdir -p "$(dirname "$out")" "$(dirname "$log")"
    [[ ! -e "$out" ]] || { echo "Refusing to overwrite: $out" >&2; return 1; }
    mapfile -t treatment_lines < <(treatment_set "$method")

    command=(timeout 1800 "$PYTHON" -B coordination/launch.py eval
        --config "$config" --record --headless --shutdown-mode fast
        --scenario-bank "$bank" "${COMMON_SET[@]}"
        --set "${treatment_lines[0]}" --set "${treatment_lines[1]}"
        --set "scenario.station_service_durations_s=$duration")
    if [[ "$condition" == "D+S" ]]; then
        command+=("${DS_SET[@]}")
    fi
    command+=(--output-dir "$out")

    "${command[@]}" > "$log" 2>&1
    status=$?
    mkdir -p "$out"
    printf '%s\n' "$status" > "$out/process_exit_code.txt"
    if [[ "$status" -eq 0 ]] && grep -q 'NAVRL_RUN_COMPLETE' "$log" &&
       [[ -s "$out/episodes.json" && -s "$out/summary.json" &&
          -s "$out/traces/seed$seed.npz" && -s "$trace_json" ]]; then
        if [[ "$condition" == "D+S" ]]; then
            if ! grep -q '"start_delay_s"' "$trace_json"; then
                printf '%s\n' FAILED > "$out/completion.status"
                echo "D+S start delay metadata missing for $method seed $seed" >&2
                return 1
            fi
        elif grep -q '"start_delay_s"' "$trace_json"; then
            printf '%s\n' FAILED > "$out/completion.status"
            echo "Unexpected start delay metadata in D for $method seed $seed" >&2
            return 1
        fi
        printf '%s\n' COMPLETE > "$out/completion.status"
    else
        printf '%s\n' FAILED > "$out/completion.status"
        echo "Episode artifact/completion check failed for $condition/$method seed $seed; see $log" >&2
        return 1
    fi
    echo "$condition $method seed=$seed status=$(cat "$out/completion.status")"
}

mkdir -p "$RUN_ROOT/logs"
printf 'seed\tstation_service_durations_s\n' > "$RUN_ROOT/seed_durations.tsv"
validate_configs || exit 1

failed=0
for seed in $(seq 20000 20019) $(seq 10000 10011); do
    if (( seed >= 20000 )); then
        split=train_candidates
    else
        split=test
    fi

    duration="$("$PYTHON" -B -c \
        "from coordination.perturb import seed_durations; print(seed_durations($seed))" \
        2>/dev/null | tail -n 1 | tr -d ' ')"
    if [[ -z "$duration" ]]; then
        echo "Could not derive seeded service durations for $seed" >&2
        exit 1
    fi
    printf '%s\t%s\n' "$seed" "$duration" >> "$RUN_ROOT/seed_durations.tsv"
    write_banks "$seed" || exit 1

    for condition in D "D+S"; do
        for method in "${METHODS[@]}"; do
            run_one "$condition" "$method" "$split" "$seed" "$duration" || failed=1
        done
    done
done

printf '%s\n' "$RUN_ROOT" > "$RUN_ROOT/output_directory.txt"
if [[ "$failed" -ne 0 ]]; then
    echo "One or more runs failed. Artifacts and exit codes retained under $RUN_ROOT" >&2
    exit 1
fi

echo "All 192 D/D+S strategy runs passed artifact checks: $RUN_ROOT"
echo "Build dataset with:"
echo "$PYTHON -B -m coordination.trans_dataset --input \"$RUN_ROOT/raw\" --output \"$RUN_ROOT/dataset\""
