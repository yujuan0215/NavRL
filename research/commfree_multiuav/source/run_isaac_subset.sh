#!/usr/bin/env bash
# Isaac subset: 4 methods x normal/dynamic x seeds 13000-13004
set -euo pipefail
PKG="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$PKG/source"
CKPT="${WM_CKPT:-$PKG/checkpoints/world_model.pt}"
OUT="${WM_OUT:-$PKG/runs/isaac_subset}"
mkdir -p "$OUT"
export PYTHONPATH="$SRC:${PYTHONPATH:-}"
{
  echo "{\"started\":$(date +%s),\"seeds\":[13000,13001,13002,13003,13004],\"methods\":[\"nearest\",\"position\",\"trajectory\",\"world_model\"]}"
} > "$OUT/run_config.json"
: > "$OUT/episodes.jsonl"
for seed in 13000 13001 13002 13003 13004; do
  seed_out=$OUT/seed_$seed
  mkdir -p "$seed_out"
  if [[ -f $seed_out/complete.json ]]; then
    echo "resume skip seed $seed"
    continue
  fi
  /isaac-sim/python.sh -u "$SRC/isaac_compare.py" \
    --out "$seed_out" \
    --seed "$seed" \
    --agents 4 \
    --scene open \
    --methods nearest position trajectory world_model \
    --conditions normal dynamic \
    --checkpoint "$CKPT" \
    --deadline 120
  /isaac-sim/python.sh - <<PY
import json
from pathlib import Path
rows=json.loads(Path("$seed_out/episodes.json").read_text())
with Path("$OUT/episodes.jsonl").open("a") as f:
    for r in rows:
        f.write(json.dumps(r)+"\n")
print("appended", len(rows), "from seed $seed")
PY
done
/isaac-sim/python.sh - <<PY
import json
from pathlib import Path
import numpy as np
root=Path("$OUT")
rows=[]
for line in (root/"episodes.jsonl").read_text().splitlines():
    if line.strip(): rows.append(json.loads(line))
(root/"episodes.json").write_text(json.dumps(rows, indent=2))
summary={}
for method in sorted({r["method"] for r in rows}):
  for condition in ("normal","dynamic"):
    rr=[r for r in rows if r["method"]==method and r["condition"]==condition]
    if not rr: continue
    key=f"{method}|{condition}"
    summary[key]=dict(
      n=len(rr),
      success=float(np.mean([r["success"] for r in rr])),
      completion_fraction=float(np.mean([r["completion_fraction"] for r in rr])),
      switches=float(np.mean([r["switches"] for r in rr])),
      aba_cycles_6s=float(np.mean([r.get("aba_cycles_6s",0) for r in rr])),
      safety_failure_rate=float(np.mean([r["safety_failure"] is not None for r in rr])),
      seconds=float(np.mean([r["seconds"] for r in rr])),
    )
(root/"summary.json").write_text(json.dumps(summary, indent=2))
lines=["# Isaac subset physical check","","|method|condition|n|success|completion|switches|ABA|safety|seconds|","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for key,x in summary.items():
  m,c=key.split("|")
  lines.append(f"|{m}|{c}|{x['n']}|{x['success']:.1%}|{x['completion_fraction']:.1%}|{x['switches']:.1f}|{x['aba_cycles_6s']:.1f}|{x['safety_failure_rate']:.1%}|{x['seconds']:.1f}|")
(root/"summary.md").write_text("\n".join(lines)+"\n")
(root/"complete.json").write_text(json.dumps(dict(complete=True,episodes=len(rows),physics=True,summary=summary), indent=2))
print("ISAAC SUBSET COMPLETE", len(rows))
PY
