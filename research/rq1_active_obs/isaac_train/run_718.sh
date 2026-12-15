#!/usr/bin/env bash
# RQ1 7.18 (scenario S1 only): box-speed stress test of the 7.17 models (evaluation only), then the training queue.
#
#   bash run_718.sh          # resumable: skips finished steps, sets interrupted ones aside, never overwrites
#
# All outputs in runs_best/. "Best setting" = 7.17: rq1_train rstp (random start + timeout penalty -10), full safety
# filter in training and evaluation, can turn (rq1_yaw, yaw lead 0.3, head_unlock (100, 200)), N=512, 1600 iterations.
# 1. Stress: 7.17 h240 models (training seeds 0-2) at rq1_speed k100 / k125 / k150 / k200, full filter:
#      stress_kXXX_<model>_eval   (eval_s1.py: 12 shared + 200 held-out)
#      stress_kXXX_<model>_shared (run_s1_shared.py: shared mission runner, 12 seeds)
# 2. Training (each: train -> eval_s1 (+ no_look) -> run_s1_shared):
#    a. h100, best setting, seeds 0-2                     s1_yaw_h100_rstp_safe_s{0,1,2}
#    b. h240, k = 1.5, best setting, seeds 0-2            s1_yaw_h240_rstp_safe_k150_s{0,1,2}
#    c. h240, best setting without any safety filter      s1_yaw_h240_rstp_nofilter_s{0,1,2}
#       (training and evaluation off; plus evaluation with the full filter: *_fs_eval, *_fs_shared)
#    d. h240, best setting without random start (tp), seed 0, early stop at 800 if success 0 throughout
#                                                          s1_yaw_h240_tp_safe_s0
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs_best"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
export RQ1_OUT_ROOT="$RUNS"
mkdir -p "$LOGS"
lock="$RUNS/.running_718"
echo $$ > "$lock"; trap 'rm -f "$lock"' EXIT
say() { echo "[$(date '+%F %T')] $*"; }

step() {        # step OUTNAME DONEFILE SCRIPT MODE args...
    local out=$1 done=$2; shift 2
    if [[ -f "$RUNS/$out/$done" ]]; then say "skip $out (has $done)"; return 0; fi
    if [[ -e "$RUNS/$out" ]]; then
        mkdir -p "$ASIDE"; local dst="$ASIDE/best_$out.$(date +%Y%m%d-%H%M%S)"
        say "incomplete $out -> $dst"; mv "$RUNS/$out" "$dst"
    fi
    say "start $out"
    bash "$HERE/run_train.sh" "$out" "$@" > "$LOGS/$out.out" 2>&1
    local rc=$?
    if [[ $rc -ne 0 || ! -f "$RUNS/$out/$done" ]]; then say "FAILED $out (exit $rc); see $LOGS/$out.out"; return 1; fi
    say "done $out"
}

# ---- 1. stress test (evaluation only)
for k in k100 k125 k150 k200; do for s in 0 1 2; do
    m="s1_yaw_h240_rstp_safe_s$s"; c="/inputs/$m/$m/policy.pt"
    step "stress_${k}_${m}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --speed "$k" \
        --full-safety || exit 1
    step "stress_${k}_${m}_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --speed "$k" --full-safety || exit 1
done; done
say "stress test complete; training queue"

# ---- 2. training queue
run() {         # run NAME INNER EVALFLAGS -- TRAINARGS...
    local name=$1 inner=$2 ev=$3; shift 4
    step "$name" "$inner/policy.pt" train_s1.py train --action rq1_yaw --num-envs 512 --iters 1600 --save-every 100 "$@" \
        || exit 1
    local c="/inputs/$name/$inner/policy.pt"
    step "${name}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --no-look-too $ev || exit 1
    step "${name}_shared" summary.json run_s1_shared.py eval --checkpoint "$c" $ev || exit 1
}
for s in 0 1 2; do
    run "s1_yaw_h100_rstp_safe_s$s" "s1_yaw_h100_rstp_safe_s$s" --full-safety -- \
        --obsheight h100 --train rstp --safety full --seed "$s"
done
for s in 0 1 2; do
    run "s1_yaw_h240_rstp_safe_k150_s$s" "s1_yaw_h240_rstp_safe_k150_s$s" --full-safety -- \
        --obsheight h240 --train rstp --safety full --speed k150 --seed "$s"
done
for s in 0 1 2; do
    n="s1_yaw_h240_rstp_nofilter_s$s"
    run "$n" "s1_yaw_h240_rstp_s$s" "" -- --obsheight h240 --train rstp --safety none --seed "$s"
    c="/inputs/$n/s1_yaw_h240_rstp_s$s/policy.pt"
    step "${n}_fs_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --full-safety || exit 1
    step "${n}_fs_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --full-safety || exit 1
done
run "s1_yaw_h240_tp_safe_s0" "s1_yaw_h240_tp_safe_s0" --full-safety -- \
    --obsheight h240 --train tp --safety full --seed 0 --stop-zero-success-at 800
say "queue 718 complete"
