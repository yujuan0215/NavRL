#!/usr/bin/env bash
# Same runtime staging as scripts/navrl_benchmark.sh (lines kept in step with
# 384d6bcc), but runs coordination/record.py, which calls benchmark/run.py with
# trace recording installed. Validate mode needs no staging.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${NAVRL_PYTHON:-/isaac-sim/python.sh}"
[[ -x "$PYTHON" ]] || { echo "Runtime Python unavailable at $PYTHON" >&2; exit 1; }
if [[ "${1:-}" == validate ]]; then
    exec "$PYTHON" -B "$ROOT/benchmark/run.py" "$@"
fi
if [[ -n "${NAVRL_GPU:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$NAVRL_GPU"
fi
STAGING="$(mktemp -d "${TMPDIR:-/tmp}/navrl-benchmark.XXXXXXXX")"
trap 'rm -r -- "$STAGING"' EXIT
cp -a "$ROOT/isaac-training/third_party/OmniDrones" "$STAGING/"
cp -a "$ROOT/benchmark/compat/isaac-training/third_party/OmniDrones/." "$STAGING/OmniDrones/"
export PYTHONPATH="$STAGING/OmniDrones${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
"$PYTHON" -B "$ROOT/coordination/record.py" "$@"
