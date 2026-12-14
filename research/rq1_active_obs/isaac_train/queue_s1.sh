#!/usr/bin/env bash
# The formal S1 training queue (RQ1 7.16): 18 runs, N=512, 800 iterations each, in a fixed order.
#
#   bash queue_s1.sh            # resumable: re-run after any interruption
#
# Per run NAME = s1_{yaw|fix}_{h044|h100|h240}_s{seed}:
#   train  -> runs/NAME/NAME/policy.pt      (skipped if policy.pt exists; never overwritten)
#   eval   -> runs/NAME_eval/summary.json   (eval_s1.py: 12 shared + 200 held-out seeds, normal + no_look)
#   shared -> runs/NAME_shared/summary.json (run_s1_shared.py: the shared mission runner on the 12 seeds)
# A step whose output directory exists without its completion file (an interrupted step) is moved aside
# to runs_incomplete/ before it is redone. Logs go to runs/logs/.
#
# Pilot gate: after the first run (yaw, h240, seed 0) is evaluated, the queue continues only if held-out
# success (normal condition, 200 seeds) is >= 0.5; otherwise it stops with exit code 3.
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
PY=${RQ1_HOST_PY:-$HOME/miniforge3/bin/python}
mkdir -p "$LOGS"

QUEUE=()
for a in yaw fix; do for h in h240 h100 h044; do for s in 0 1 2; do QUEUE+=("$a $h $s"); done; done; done
PILOT="s1_yaw_h240_s0"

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
    name="s1_${a}_${h}_s${s}"
    ckpt="/inputs/$name/$name/policy.pt"
    step "$name" "$name/policy.pt" train_s1.py train --action "$action" --obsheight "$h" --seed "$s" \
        --num-envs 512 --iters 800 --save-every 50 || exit 1
    step "${name}_eval" summary.json eval_s1.py eval --checkpoint "$ckpt" --seeds shared,heldout --no-look-too || exit 1
    step "${name}_shared" summary.json run_s1_shared.py eval --checkpoint "$ckpt" || exit 1
    if [[ $name == "$PILOT" ]]; then
        succ=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['heldout/normal']['success'])" \
               "$RUNS/${name}_eval/summary.json") || exit 1
        if "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 0.5 else 1)" "$succ"; then
            say "pilot gate passed: held-out success $succ >= 0.5"
        else
            say "PILOT GATE FAILED: held-out success $succ < 0.5; stopping for a report"; exit 3
        fi
    fi
done
say "queue complete"
