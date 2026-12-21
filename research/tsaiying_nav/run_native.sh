#!/usr/bin/env bash
# Shared-runner evaluation of a checkpoint with the tsaiying adapter inside the 5070 team container (no docker).
#   bash research/tsaiying_nav/run_native.sh OUT CKPT MODE [run.py args...]   (OUT must not exist; results in OUT/run)
set -euo pipefail
OUT=${1:?output dir}; CKPT=$(readlink -f "${2:?checkpoint}"); MODE=${3:?smoke|eval}; shift 3
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ ! -e "$OUT" ]] || { echo "$OUT exists" >&2; exit 1; }
mkdir -p "$OUT"; cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT" PYTHONNOUSERSITE=1 NAVRL_PYTHON=/usr/local/bin/navrl-python
exec timeout --kill-after=20s "${TIMEOUT:-1800}" bash scripts/navrl_benchmark.sh "$MODE" \
    --method research.tsaiying_nav.adapter:create --override "method.checkpoint=$CKPT" \
    --headless --shutdown-mode fast --output-dir "$OUT/run" "$@"
