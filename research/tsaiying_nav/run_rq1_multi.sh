#!/usr/bin/env bash
# 5070 container: yujuan-method checkpoint (S1 trainer format) on the 4-UAV S2/S3 with fixed assignment (UAV k -> station k).
#   [HOLD_Z=1.2] bash run_rq1_multi.sh OUTDIR CHECKPOINT SCENE(see scenes.sh) [extra run.py args]
set -euo pipefail
OUT=${1:?}; CKPT=$(readlink -f "${2:?}"); SC=${3:?open|warehouse}; shift 3
ROOT=${NAVRL_SHARED_ROOT:-$HOME/tsaiying-nav/stage}; FLAT=${RQ1_FLAT_DIR:-$HOME/tsaiying-nav/rq1/flat}
cp "$(dirname "${BASH_SOURCE[0]}")/rq1_multi.py" "$(dirname "${BASH_SOURCE[0]}")/run_rq1_multi.py" "$(dirname "${BASH_SOURCE[0]}")/shelf_layouts.py" $FLAT/
source "$(dirname "${BASH_SOURCE[0]}")/scenes.sh"
cd "$ROOT"; mkdir -p "$OUT"
OD=$(mktemp -d "${TMPDIR:-/tmp}/omnidrones.XXXXXX")
cp -a isaac-training/third_party/OmniDrones/. "$OD/"; cp -a benchmark/compat/isaac-training/third_party/OmniDrones/. "$OD/"
export PYTHONPATH="$OD:$ROOT/benchmark:$FLAT:$ROOT:${PYTHONPATH:-}" PYTHONNOUSERSITE=1 NAVRL_SHARED_ROOT=$ROOT RQ1_FLAT=$FLAT HOLD_Z=${HOLD_Z:-1.2}
exec timeout --kill-after=20s "${TIMEOUT:-3000}" /usr/local/bin/navrl-python -B $FLAT/run_rq1_multi.py eval \
  "${A[@]}" --method rq1_multi:create \
  --override "method.checkpoint=$CKPT" --override method.vmax=1.3038404810405297 --override method.vzmax=0.45 --override method.physics_hz=62 \
  --headless --shutdown-mode fast --output-dir "$OUT/run" "$@"
