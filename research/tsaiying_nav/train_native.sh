#!/usr/bin/env bash
# Same as train_s0*.sh but inside the persistent 5070 team container (no docker): uses `navrl-python`.
#   PY_SCRIPT=train_s0_v5_gru.py bash research/tsaiying_nav/train_native.sh OUT INIT [trainer args...]
set -euo pipefail
OUT=${1:?output dir (must not exist)}; INIT=${2:?initial checkpoint}; shift 2
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ ! -e "$OUT" ]] || { echo "$OUT exists; choose a fresh directory" >&2; exit 1; }
mkdir -p "$OUT"; INIT="$(readlink -f "$INIT")"
OD=$(mktemp -d "${TMPDIR:-/tmp}/omnidrones.XXXXXX")
cp -a "$ROOT/isaac-training/third_party/OmniDrones/." "$OD/"
cp -a "$ROOT/benchmark/compat/isaac-training/third_party/OmniDrones/." "$OD/"
export PYTHONPATH="$OD:${PYTHONPATH:-}:$ROOT/benchmark:$ROOT" NAVRL_ROOT="$ROOT" PYTHONNOUSERSITE=1
cd "$ROOT"
exec timeout --kill-after=20s "${TIMEOUT:-14400}" /usr/local/bin/navrl-python -B "$ROOT/research/tsaiying_nav/${PY_SCRIPT:-train_s0_v5_gru.py}" \
    --out "$OUT/run" --checkpoint "$INIT" "$@"
