#!/usr/bin/env bash
# RQ1 7.23: P4 = rq1_policy sym_y + rq1_layout jitter (planar_yaw_g4, h044, rstp, rq1_ppo lock, N = 512, 1600 iterations).
# Seed 0 with every evaluation, judged by judge_723.py (rules pre-registered in RESULTS.md 7.23.4); only if it passes,
# seeds 1 and 2 with the same settings and evaluations. Before that: bob_flip / fixed middle-box y evaluations of
# P1 and P2 seed 0. Outputs in runs_lock/.
#   bash run_723.sh        # resumable: skips finished steps, sets interrupted ones aside, never overwrites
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

ev() {          # ev NAME SUFFIX eval_s1 args...   (background; at most 2 at once, the second only with >= 7 GB free)
    local n=$1 s=$2; shift 2
    while (( $(jobs -rp | wc -l) >= 2 )); do sleep 2; done
    if (( $(jobs -rp | wc -l) >= 1 )); then
        sleep 12        # let the first one allocate
        (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) >= 7000 )) || wait
    fi
    step 2400 "${n}_${s}_eval" summary.json eval_s1.py eval --checkpoint "/inputs/$n/$n/policy.pt" "$@" &
}
bob() { ev "$1" canon_bob --seeds heldout --layout canon --bob-flip; ev "$1" mirror_bob --seeds heldout --layout mirror --bob-flip; }
midy() {        # +0.1 = canon
    ev "$1" midy_m0.3 --seeds heldout --mid-y=-0.3; ev "$1" midy_m0.2 --seeds heldout --mid-y=-0.2
    ev "$1" midy_m0.1 --seeds heldout --mid-y=-0.1; ev "$1" midy_p0.0 --seeds heldout --mid-y=0.0
    ev "$1" midy_p0.2 --seeds heldout --mid-y=0.2;  ev "$1" midy_p0.3 --seeds heldout --mid-y=0.3
}
p4() {          # p4 SEED
    local n=s1_pyawg4_h044_rstp_lock_sym_jitter_s$1
    step 28800 "$n" "$n/policy.pt" train_s1.py train --action planar_yaw_g4 --obsheight h044 --train rstp --ppo lock \
        --policy sym_y --layout jitter --safety none --num-envs 512 --iters 1600 --save-every 100 \
        --stop-zero-success-at 800 --seed "$1" || return 1
    if ! grep -q '"early_stop": null' "$RUNS/$n/rq1_train.json"; then say "STOPPED $n (training success 0 through iteration 800)"; return 1; fi
    ev "$n" canon --seeds shared,heldout --no-look-too --layout canon --act-diag
    ev "$n" mirror --seeds shared,heldout --no-look-too --layout mirror
    bob "$n"; midy "$n"; wait
    step 2400 "${n}_shared" lock_summary.json run_s1_shared.py eval --checkpoint "/inputs/$n/$n/policy.pt"
}

P1=s1_pyawg4_h044_rstp_lock_s0 P2=s1_pyawg4_h044_rstp_lock_mix_s0
bob "$P1"; bob "$P2"; midy "$P1"; wait
p4 0 || { say "queue 723 stopped after P4 seed 0 training"; exit 1; }
~/miniforge3/bin/python "$HERE/judge_723.py" "$RUNS" s1_pyawg4_h044_rstp_lock_sym_jitter_s0; rc=$?
if [[ $rc -eq 0 ]]; then
    say "P4 seed 0 PASSED: seeds 1 and 2"
    p4 1; p4 2
elif [[ $rc -eq 3 ]]; then
    say "P4 seed 0 NOT PASSED: stop"
else
    say "FAILED judge (missing evaluation?): stop"
fi
say "queue 723 complete"
