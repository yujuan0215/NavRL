#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_RUNTIME="$(dirname "$ROOT")/runtimes/navrl-isaac51"
if [[ "${1:-}" == --runtime ]]; then
    NAVRL_RUNTIME="${2:?missing runtime}"
    shift 2
fi
if [[ -n "${NAVRL_PYTHON:-}" ]]; then
    PYTHON="$NAVRL_PYTHON"
elif [[ -n "${NAVRL_RUNTIME:-}" ]]; then
    PYTHON="$NAVRL_RUNTIME/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
else
    PYTHON="$DEFAULT_RUNTIME/.venv/bin/python"
fi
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
"$PYTHON" -B "$ROOT/benchmark/run.py" "$@"
