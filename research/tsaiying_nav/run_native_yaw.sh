#!/usr/bin/env bash
# Like run_native.sh but through run_yaw.py with the heading target applied (yaw_mode=command). 5070 container.
set -euo pipefail
OUT=${1:?output dir}; CKPT=$(readlink -f "${2:?checkpoint}"); MODE=${3:?smoke|eval}; shift 3
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ ! -e "$OUT" ]] || { echo "$OUT exists" >&2; exit 1; }
mkdir -p "$OUT"; cd "$ROOT"
OD=$(mktemp -d "${TMPDIR:-/tmp}/omnidrones.XXXXXX")
cp -a isaac-training/third_party/OmniDrones/. "$OD/"; cp -a benchmark/compat/isaac-training/third_party/OmniDrones/. "$OD/"
export PYTHONPATH="$OD:${PYTHONPATH:-}:$ROOT" PYTHONNOUSERSITE=1
exec timeout --kill-after=20s "${TIMEOUT:-1800}" /usr/local/bin/navrl-python -B research/tsaiying_nav/run_yaw.py "$MODE" \
    --method research.tsaiying_nav.adapter:create --override "method.checkpoint=$CKPT" --override method.yaw_mode=${YAW_MODE:-command} --override method.decision_ticks=${DECISION_TICKS:-1} \
    --headless --shutdown-mode fast --output-dir "$OUT/run" "$@"
