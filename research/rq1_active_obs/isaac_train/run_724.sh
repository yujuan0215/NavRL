#!/usr/bin/env bash
# RQ1 7.24: P4L = rq1_policy sym_y + rq1_layout jitter, rq1_ppo lock2400, 2400 iterations (else as P4: planar_yaw_g4,
# h044, rstp, N = 512). Seed 0 + held-out evaluations -> judge_724.py seed0 (RESULTS.md 7.24.2, pre-registered); only
# if it passes: seeds 1 and 2 with the same settings and evaluations, then once the final set (30000-30399) for P4L and
# P1 seeds 0-2 -> judge_724.py final (7.24.3). Outputs in runs_lock/; state in runs_lock/STATUS_724.md.
#   bash run_724.sh        # resumable: skips finished steps, sets interrupted ones aside, never overwrites
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs_lock"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
export RQ1_OUT_ROOT="$RUNS" RQ1_INPUTS="$RUNS"
mkdir -p "$LOGS"
PY=~/miniforge3/bin/python
say() { echo "[$(date '+%F %T')] $*"; stat -; }
stat() { "$PY" "$HERE/judge_724.py" status "$RUNS" "$1" || true; }     # STATUS_724.md; "-" keeps the current step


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

try() {         # an early crash (e.g. shared GPU memory full) is retried once; a run that hit its time limit is not
    local t0=$SECONDS
    step "$@" && return 0
    (( SECONDS - t0 < $1 * 9 / 10 )) || return 1
    say "retry $2 once"; step "$@"
}
ev() {          # ev NAME SUFFIX CHECKPOINT eval_s1 args...   (background; at most 2 at once, the second with >= 7 GB free)
    local n=$1 s=$2 c=$3; shift 3
    while (( $(jobs -rp | wc -l) >= 2 )); do sleep 2; done
    if (( $(jobs -rp | wc -l) >= 1 )); then
        sleep 12        # let the first one allocate
        (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) >= 7000 )) || wait
    fi
    try 2400 "${n}_${s}_eval" summary.json eval_s1.py eval --checkpoint "/inputs/$n/$n/$c.pt" --hit-diag "$@" &
}
midy() {        # midy NAME PREFIX SEEDSET; y = +0.1 is canon
    local k
    for k in m0.3:-0.3 m0.2:-0.2 m0.1:-0.1 p0.0:0.0 p0.2:0.2 p0.3:0.3; do
        ev "$1" "$2midy_${k%%:*}" policy --seeds "$3" --mid-y="${k#*:}"
    done
}
bob() { ev "$1" "$2canon_bob" policy --seeds "$3" --layout canon --bob-flip; ev "$1" "$2mirror_bob" policy --seeds "$3" --layout mirror --bob-flip; }
p4l() {         # p4l SEED
    local n=s1_pyawg4_h044_rstp_lock2400_sym_jitter_s$1 k l
    stat "種子 $1：訓練"
    try 43200 "$n" "$n/policy.pt" train_s1.py train --action planar_yaw_g4 --obsheight h044 --train rstp --ppo lock2400 \
        --policy sym_y --layout jitter --safety none --num-envs 512 --iters 2400 --save-every 200 \
        --stop-zero-success-at 800 --seed "$1" || return 1
    if ! grep -q '"early_stop": null' "$RUNS/$n/rq1_train.json"; then say "STOPPED $n (training success 0 through iteration 800)"; return 1; fi
    "$PY" "$HERE/check_724.py" "$RUNS/$n" > "$LOGS/$n.check.out" 2>&1 || { say "FAILED check_724 $n (PPO settings)"; return 1; }
    stat "種子 $1：held-out 評估"
    ev "$n" canon policy --seeds shared,heldout --no-look-too --layout canon --act-diag
    ev "$n" mirror policy --seeds shared,heldout --no-look-too --layout mirror
    midy "$n" "" heldout; bob "$n" "" heldout
    for k in 1600 2000; do for l in canon mirror; do ev "$n" "it${k}_$l" "policy_it$k" --seeds heldout --layout "$l"; done; done
    wait
    try 2400 "${n}_shared" lock_summary.json run_s1_shared.py eval --checkpoint "/inputs/$n/$n/policy.pt"
}
finals() {
    local s n
    stat "final 種子組評估（只跑一次）"
    for s in 0 1 2; do
        n=s1_pyawg4_h044_rstp_lock2400_sym_jitter_s$s
        ev "$n" final_canon policy --seeds final --layout canon; ev "$n" final_mirror policy --seeds final --layout mirror
        midy "$n" final_ final; bob "$n" final_ final
        n=s1_pyawg4_h044_rstp_lock_s$s
        ev "$n" final_canon policy --seeds final --layout canon; ev "$n" final_mirror policy --seeds final --layout mirror
        midy "$n" final_ final
    done
    wait
}
halt() { say "$1"; stat "停止：$1"; say "queue 724 ended"; exit "${2:-0}"; }

exec 9> "$RUNS/.lock_724"; flock -n 9 || { echo "run_724.sh is already running"; exit 1; }
main=$$
( exec 9>&- > /dev/null 2>&1; while kill -0 $main 2>/dev/null; do stat -; sleep 300; done; stat dead ) & disown       # heartbeat
p4l 0 || halt "seed 0 training or its check did not finish" 1
"$PY" "$HERE/judge_724.py" seed0 "$RUNS"; rc=$?
[[ $rc -eq 3 ]] && halt "seed 0 gate NOT PASSED"
[[ $rc -eq 0 ]] || halt "FAILED seed 0 judge (missing evaluation?)" 1
say "seed 0 gate PASSED: seeds 1 and 2"
p4l 1 || halt "seed 1 training or its check did not finish" 1
p4l 2 || halt "seed 2 training or its check did not finish" 1
finals
"$PY" "$HERE/judge_724.py" final "$RUNS"; rc=$?
[[ $rc -eq 0 || $rc -eq 3 ]] || halt "FAILED final judge (missing evaluation?)" 1
stat "完成"
say "final verdict $([[ $rc -eq 0 ]] && echo PASSED || echo NOT PASSED); queue 724 ended"
