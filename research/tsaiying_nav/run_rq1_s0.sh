#!/usr/bin/env bash
# 5070 container: yujuan's checkpoint on S0 (open_single + 5 cubes), seeds 10000-10011, via run_rq1_s0.py.
#   [HOLD_Z=1.2] bash run_rq1_s0.sh OUTDIR CHECKPOINT [extra run_s1_shared args]
set -euo pipefail
OUT=${1:?}; CKPT=$(readlink -f "${2:?}"); shift 2
ROOT=${NAVRL_SHARED_ROOT:-$HOME/tsaiying-nav/stage}; R=$HOME/tsaiying-nav/rq1
FLAT=$R/flat
if [[ ! -d $FLAT ]]; then mkdir -p $FLAT; cp $R/research/rq1_active_obs/isaac_train/*.py $FLAT/; cp $R/research/rq1_active_obs/train.py $FLAT/; cp $R/research/rq1_active_obs/isaac_bridge/rq1_adapter.py $R/research/rq1_active_obs/isaac_bridge/run_rq1.py $FLAT/ 2>/dev/null || true; fi
cp "$(dirname "${BASH_SOURCE[0]}")/run_rq1_s0.py" $FLAT/run_rq1_s0.py
cd "$ROOT"
OD=$(mktemp -d "${TMPDIR:-/tmp}/omnidrones.XXXXXX")
cp -a isaac-training/third_party/OmniDrones/. "$OD/"; cp -a benchmark/compat/isaac-training/third_party/OmniDrones/. "$OD/"
export PYTHONPATH="$OD:$ROOT/benchmark:$FLAT:${PYTHONPATH:-}" PYTHONNOUSERSITE=1 NAVRL_SHARED_ROOT=$ROOT RQ1_FLAT=$FLAT
exec timeout --kill-after=20s "${TIMEOUT:-5400}" /usr/local/bin/navrl-python -B $FLAT/run_rq1_s0.py eval --checkpoint "$CKPT" --output-dir "$OUT" "$@"
