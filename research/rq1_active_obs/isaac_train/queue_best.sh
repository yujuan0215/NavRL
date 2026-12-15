#!/usr/bin/env bash
# RQ1 7.17 best-policy queue: training variant rstp (random start + timeout penalty) with the full safety filter
# (altitude + walls, s1_evalopts 'full') in training and evaluation, can turn (rq1_yaw, yaw lead 0.3, head_unlock
# (100, 200)), N=512, 1600 iterations. Order: h240 s0-s2, then h044 s0-s2. Outputs in runs_best/ (never runs/).
#
#   bash queue_best.sh        # resumable: skips finished steps, sets interrupted ones aside, never overwrites
#
# Per run NAME = s1_yaw_{h240|h044}_rstp_safe_s{seed}:
#   train  -> runs_best/NAME/NAME/policy.pt
#   eval   -> runs_best/NAME_eval/summary.json   (eval_s1.py --full-safety: 12 shared + 200 held-out, + no_look)
#   shared -> runs_best/NAME_shared/summary.json (run_s1_shared.py --full-safety: shared mission runner, 12 seeds)
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs_best"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
export RQ1_OUT_ROOT="$RUNS"
mkdir -p "$LOGS"
lock="$RUNS/.running_best"
echo $$ > "$lock"; trap 'rm -f "$lock"' EXIT

say() { echo "[$(date '+%F %T')] $*"; }

set_aside() {
    local d="$RUNS/$1"
    [[ -e "$d" ]] || return 0
    mkdir -p "$ASIDE"
    local dst="$ASIDE/best_$1.$(date +%Y%m%d-%H%M%S)"
    say "incomplete $1 -> $dst"
    mv "$d" "$dst"
}

step() {        # step OUTNAME DONEFILE SCRIPT MODE args...
    local out=$1 done=$2; shift 2
    if [[ -f "$RUNS/$out/$done" ]]; then say "skip $out (has $done)"; return 0; fi
    set_aside "$out"
    say "start $out"
    bash "$HERE/run_train.sh" "$out" "$@" > "$LOGS/$out.out" 2>&1
    local rc=$?
    if [[ $rc -ne 0 || ! -f "$RUNS/$out/$done" ]]; then
        say "FAILED $out (exit $rc); see $LOGS/$out.out"; return 1
    fi
    say "done $out"
}

for h in h240 h044; do for s in 0 1 2; do
    name="s1_yaw_${h}_rstp_safe_s${s}"
    ckpt="/inputs/$name/$name/policy.pt"
    step "$name" "$name/policy.pt" train_s1.py train --action rq1_yaw --obsheight "$h" --train rstp --safety full \
        --seed "$s" --num-envs 512 --iters 1600 --save-every 100 || exit 1
    step "${name}_eval" summary.json eval_s1.py eval --checkpoint "$ckpt" --seeds shared,heldout --no-look-too \
        --full-safety || exit 1
    step "${name}_shared" summary.json run_s1_shared.py eval --checkpoint "$ckpt" --full-safety || exit 1
done; done
say "queue best complete"
