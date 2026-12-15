#!/usr/bin/env bash
# After the 7.16 queue: (1) altitude-filter evaluation of the 18 queue models, (2) the 7.17 best-policy queue.
#
#   bash after_s1.sh
#
# 1. Waits until queue_s1.sh rstp has finished (runs/.running_rstp gone, all 18 policies present).
# 2. For each of the 18 models, evaluation only (eval_s1.py, 12 shared + 200 held-out seeds, normal condition):
#      zoff_NAME_eval  without the filter (same settings as zon, so the two are directly comparable)
#      zon_NAME_eval   --alt-safety
#      zon_NAME_shared run_s1_shared.py --alt-safety (the filter-off runner result is NAME_shared)
#    Resumable like the queues (skip finished, set aside interrupted, never overwrite).
# 3. Starts queue_best.sh (7.17).
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs"; LOGS="$RUNS/logs"; ASIDE="$HERE/runs_incomplete"
say() { echo "[$(date '+%F %T')] $*"; }

NAMES=()
for a in yaw fix; do for h in h240 h100 h044; do for s in 0 1 2; do NAMES+=("s1_${a}_${h}_rstp_s${s}"); done; done; done

while [[ -e "$RUNS/.running_rstp" ]] && kill -0 "$(cat "$RUNS/.running_rstp" 2>/dev/null)" 2>/dev/null; do sleep 60; done
for n in "${NAMES[@]}"; do
    [[ -f "$RUNS/${n}_shared/summary.json" ]] || { say "queue incomplete: $n has no shared-runner result; stopping"; exit 1; }
done
say "queue complete: altitude-filter evaluations of ${#NAMES[@]} models"

step() {        # step OUTNAME DONEFILE SCRIPT MODE args...
    local out=$1 done=$2; shift 2
    if [[ -f "$RUNS/$out/$done" ]]; then say "skip $out"; return 0; fi
    if [[ -e "$RUNS/$out" ]]; then mkdir -p "$ASIDE"; mv "$RUNS/$out" "$ASIDE/$out.$(date +%Y%m%d-%H%M%S)"; fi
    say "start $out"
    bash "$HERE/run_train.sh" "$out" "$@" > "$LOGS/$out.out" 2>&1
    local rc=$?
    if [[ $rc -ne 0 || ! -f "$RUNS/$out/$done" ]]; then say "FAILED $out (exit $rc)"; return 1; fi
    say "done $out"
}

for n in "${NAMES[@]}"; do
    c="/inputs/$n/$n/policy.pt"
    step "zoff_${n}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout || exit 1
    step "zon_${n}_eval" summary.json eval_s1.py eval --checkpoint "$c" --seeds shared,heldout --alt-safety || exit 1
    step "zon_${n}_shared" summary.json run_s1_shared.py eval --checkpoint "$c" --alt-safety || exit 1
done
say "altitude-filter evaluations complete; starting queue_best.sh"
exec bash "$HERE/queue_best.sh"
