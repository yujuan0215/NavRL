#!/usr/bin/env bash
# RQ1 7.22: P2 observation diagnosis data (diag_722.py collect, canon and mirror), then P1 (planar_yaw_g4, lock +
# canon) training seeds 1 and 2 with the same settings and evaluations as seed 0 (run_721.sh). Outputs in runs_lock/.
#   bash run_722.sh        # resumable: skips finished steps, sets interrupted ones aside, never overwrites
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

pilot() {       # pilot NAME LAYOUT SEED     (NAME = the inner cond_s<seed> directory too)
    local n=$1 layout=$2 seed=$3 c="/inputs/$1/$1/policy.pt"
    step 21600 "$n" "$n/policy.pt" train_s1.py train --action planar_yaw_g4 --obsheight h044 --train rstp --ppo lock \
        --layout "$layout" --safety none --num-envs 512 --iters 1600 --save-every 100 --stop-zero-success-at 800 \
        --seed "$seed" || return 1
    step 2400 "${n}_canon_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --no-look-too \
        --layout canon --act-diag
    step 2400 "${n}_mirror_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --no-look-too \
        --layout mirror
    step 2400 "${n}_shared" lock_summary.json run_s1_shared.py eval --checkpoint "$c"
}

P2=s1_pyawg4_h044_rstp_lock_mix_s0
for layout in canon mirror; do
    step 1800 "diag722_${P2}_$layout" diag.pt diag_722.py collect --checkpoint "/inputs/$P2/$P2/policy.pt" --layout "$layout" || exit 1
done
pilot s1_pyawg4_h044_rstp_lock_s1 canon 1
pilot s1_pyawg4_h044_rstp_lock_s2 canon 2
say "queue 722 complete"
