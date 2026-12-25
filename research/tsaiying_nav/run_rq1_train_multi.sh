#!/usr/bin/env bash
# 5070 container: yujuan's trainer on S2/S3 approximate (fake peers).   bash run_rq1_train_s0.sh OUTDIR train --iters N ...
set -euo pipefail
OUT=${1:?}; shift
ROOT=${NAVRL_SHARED_ROOT:-$HOME/tsaiying-nav/stage}; R=$HOME/tsaiying-nav/rq1; FLAT=$R/flat
mkdir -p $FLAT; cp $R/research/rq1_active_obs/isaac_train/*.py $R/research/rq1_active_obs/train.py $FLAT/
cp $R/research/rq1_active_obs/isaac_bridge/rq1_adapter.py $R/research/rq1_active_obs/isaac_bridge/run_rq1.py $FLAT/ 2>/dev/null || true
cp "$(dirname "${BASH_SOURCE[0]}")/run_rq1_train_multi.py" $FLAT/
cd "$ROOT"
OD=$(mktemp -d "${TMPDIR:-/tmp}/omnidrones.XXXXXX")
cp -a isaac-training/third_party/OmniDrones/. "$OD/"; cp -a benchmark/compat/isaac-training/third_party/OmniDrones/. "$OD/"
export PYTHONPATH="$OD:$ROOT/benchmark:$FLAT:${PYTHONPATH:-}" PYTHONNOUSERSITE=1 NAVRL_SHARED_ROOT=$ROOT RQ1_FLAT=$FLAT HOLD_Z=${HOLD_Z:-1.2} LAYOUT=${LAYOUT:-open}
exec timeout --kill-after=20s "${TIMEOUT:-86400}" /usr/local/bin/navrl-python -B $FLAT/run_rq1_train_multi.py "$@" --output-dir "$OUT"
