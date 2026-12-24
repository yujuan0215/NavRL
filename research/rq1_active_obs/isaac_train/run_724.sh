#!/usr/bin/env bash
# RQ1 7.24: P4L = P4 (sym_y + jitter, planar_yaw_g4, h044, rstp, N = 512) with 2400 iterations and rq1_ppo lock2400.
# Training step limit 43200 s. Outputs in runs_lock/. Evaluations are added once the 7.24 specification is recorded.
#   bash run_724.sh        # resumable: skips finished steps, sets interrupted ones aside, never overwrites
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs_lock"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
export RQ1_OUT_ROOT="$RUNS" RQ1_INPUTS="$RUNS"
mkdir -p "$LOGS"
say() { echo "[$(date '+%F %T')] $*"; }

step() {        # step TIMEOUT OUTNAME DONEFILE SCRIPT MODE args...
    local limit=$1 out=$2 done=$3; shift 3
    if [[ -f "$RUNS/$out/$done" ]]; then say "skip $out (has $done)"; return 0; fi
    if [[ -e "$RUNS/$out" ]]; then
        mkdir -p "$ASIDE"; local dst="$ASIDE/lock_$out.$(date +%Y%m%d-%H%M%S)"
        say "incomplete $out -> $dst"; mv "$RUNS/$out" "$dst"
    fi
    say "start $out"
    RQ1_TIMEOUT="$limit" bash "$HERE/run_train.sh" "$out" "$@" > "$LOGS/$out.out" 2>&1
    local rc=$?
    if [[ $rc -ne 0 || ! -f "$RUNS/$out/$done" ]]; then say "FAILED $out (exit $rc); see $LOGS/$out.out"; return 1; fi
    say "done $out"
}

n=s1_pyawg4_h044_rstp_lock2400_sym_jitter_s0
step 43200 "$n" "$n/policy.pt" train_s1.py train --action planar_yaw_g4 --obsheight h044 --train rstp --ppo lock2400 \
    --policy sym_y --layout jitter --safety none --num-envs 512 --iters 2400 --save-every 100 \
    --stop-zero-success-at 800 --seed 0
