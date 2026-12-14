#!/usr/bin/env bash
# RQ1 7.16 pilot gate between training variants rs (A) and rstp (B), then the formal queue.
#
#   bash gate_s1.sh
#
# 1. Waits while any queue_s1.sh is running (runs/.running_*), then runs any pilot that is not complete
#    (queue_s1.sh VARIANT --pilot: resumable, skips finished steps), A before B.
# 2. Gate on held-out success (200 seeds, normal condition):
#      only one >= 0.5           -> that variant
#      both >= 0.5               -> A, unless B is more than 10 points higher (then B)
#      both < 0.5                -> stop (exit 3), no queue
#    The decision is written to runs/gate_716.json.
# 3. Passed: queue_s1.sh CHOSEN (18 runs; the chosen pilot is its can-turn h240 s0 and is skipped).
set -uo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNS="$HERE/runs"
PY=${RQ1_HOST_PY:-$HOME/miniforge3/bin/python}
say() { echo "[$(date '+%F %T')] $*"; }

while compgen -G "$RUNS/.running_*" > /dev/null; do
    for f in "$RUNS"/.running_*; do kill -0 "$(cat "$f" 2>/dev/null)" 2>/dev/null || rm -f "$f"; done   # stale locks
    sleep 30
done
for v in rs rstp; do
    if [[ ! -f "$RUNS/s1_yaw_h240_${v}_s0_shared/summary.json" ]]; then
        say "pilot $v not complete: running it"
        bash "$HERE/queue_s1.sh" "$v" --pilot || { say "pilot $v FAILED"; exit 1; }
    fi
done

chosen=$("$PY" - "$RUNS" <<'EOF'
import json, sys
from pathlib import Path
runs = Path(sys.argv[1])
succ = {v: json.loads((runs / f's1_yaw_h240_{v}_s0_eval' / 'summary.json').read_text())['heldout/normal']['success']
        for v in ('rs', 'rstp')}
early = {v: json.loads((runs / f's1_yaw_h240_{v}_s0' / 'rq1_train.json').read_text()).get('early_stop') for v in succ}
a, b = succ['rs'] >= .5, succ['rstp'] >= .5
if a and b:
    chosen = 'rstp' if succ['rstp'] - succ['rs'] > .10 else 'rs'
    rule = 'both >= 0.5: A unless B > A + 10 points'
elif a or b:
    chosen = 'rs' if a else 'rstp'
    rule = 'only one >= 0.5'
else:
    chosen, rule = None, 'both < 0.5: stop and report'
(runs / 'gate_716.json').write_text(json.dumps(dict(heldout_success=succ, early_stop=early, chosen=chosen, rule=rule), indent=2))
print(chosen or 'NONE')
EOF
) || { say "gate computation failed"; exit 1; }
say "gate: $(cat "$RUNS/gate_716.json" | tr -d '\n ')"
if [[ $chosen == NONE ]]; then say "GATE FAILED: both pilots < 0.5; stopping for a report"; exit 3; fi
say "gate passed: formal queue with variant $chosen"
exec bash "$HERE/queue_s1.sh" "$chosen"
