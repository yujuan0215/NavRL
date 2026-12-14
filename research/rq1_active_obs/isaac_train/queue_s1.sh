#!/usr/bin/env bash
# The formal S1 training queue (RQ1 7.16): N=512, 800 iterations per run, in a fixed order.
#
#   bash queue_s1.sh VARIANT            # the 18 runs with training variant VARIANT (base | rs | rstp)
#   bash queue_s1.sh VARIANT --pilot    # only the pilot (can turn, h240, seed 0), early stop at iteration 500
#                                       # if training success has been 0 throughout
# Resumable: re-run after any interruption. Per run NAME = s1_{yaw|fix}_{h240|h100|h044}[_VARIANT]_s{seed}
# (no suffix for base):
#   train  -> runs/NAME/NAME/policy.pt      (skipped if policy.pt exists; never overwritten)
#   eval   -> runs/NAME_eval/summary.json   (eval_s1.py: 12 shared + 200 held-out seeds, normal + no_look)
#   shared -> runs/NAME_shared/summary.json (run_s1_shared.py: the shared mission runner on the 12 seeds)
# A step whose output directory exists without its completion file (an interrupted step) is moved aside
# to runs_incomplete/ before it is redone. Logs go to runs/logs/. While running, runs/.running_VARIANT[_pilot]
# exists (gate_s1.sh waits for it).
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
VARIANT=${1:?variant: base | rs | rstp}; PILOT=${2:-}
[[ $VARIANT == base || $VARIANT == rs || $VARIANT == rstp ]] || { echo "unknown variant $VARIANT" >&2; exit 2; }
[[ -z $PILOT || $PILOT == --pilot ]] || { echo "unknown option $PILOT" >&2; exit 2; }
mkdir -p "$LOGS"
lock="$RUNS/.running_${VARIANT}${PILOT:+_pilot}"
echo $$ > "$lock"; trap 'rm -f "$lock"' EXIT

QUEUE=()
if [[ -n $PILOT ]]; then
    QUEUE=("yaw h240 0")
else
    for a in yaw fix; do for h in h240 h100 h044; do for s in 0 1 2; do QUEUE+=("$a $h $s"); done; done; done
fi
sfx=$([[ $VARIANT == base ]] && echo "" || echo "_$VARIANT")

say() { echo "[$(date '+%F %T')] $*"; }

set_aside() {   # move an interrupted output directory out of the way
    local d="$RUNS/$1"
    [[ -e "$d" ]] || return 0
    mkdir -p "$ASIDE"
    local dst="$ASIDE/$1.$(date +%Y%m%d-%H%M%S)"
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

for item in "${QUEUE[@]}"; do
    read -r a h s <<<"$item"
    action=$([[ $a == yaw ]] && echo rq1_yaw || echo shared)
    name="s1_${a}_${h}${sfx}_s${s}"
    ckpt="/inputs/$name/$name/policy.pt"
    extra=()
    [[ -n $PILOT ]] && extra=(--stop-zero-success-at 500)
    step "$name" "$name/policy.pt" train_s1.py train --action "$action" --obsheight "$h" --train "$VARIANT" \
        --seed "$s" --num-envs 512 --iters 800 --save-every 50 "${extra[@]}" || exit 1
    step "${name}_eval" summary.json eval_s1.py eval --checkpoint "$ckpt" --seeds shared,heldout --no-look-too || exit 1
    step "${name}_shared" summary.json run_s1_shared.py eval --checkpoint "$ckpt" || exit 1
done
say "queue $VARIANT${PILOT:+ (pilot)} complete"
