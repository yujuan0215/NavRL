#!/usr/bin/env bash
# Final S0-S3 training (run_rq1_train_final.py) from $BASE = {stage/ shared checkout + rq1 configs, flat/ yujuan's 7.24 files + ours}.
#   bash run_rq1_train_final.sh OUTDIR SEED [ITERS=2400] [extra train_s1 args]
# TRAINER=run_rq1_train_layouts.py: the S1-heavy continuation (see run_layouts.sh).
# MODE=check runs check_final.py instead. Uses navrl-python where it exists (5070 team container), otherwise the 5060's Isaac Sim docker image.
set -euo pipefail
OUT=${1:?output dir}; SEED=${2:?seed}; ITERS=${3:-2400}; shift 2; [ $# -gt 0 ] && shift
BASE=${BASE:-$HOME/tsaiying-nav-final}; TRAINER=${TRAINER:-run_rq1_train_final.py}
ARGS=(${MODE:-train} --action planar_yaw_g4 --obsheight h044 --train rstp --ppo lock2400 --policy sym_y --layout jitter --speed k100
      --num-envs "${NUM_ENVS:-512}" --iters "$ITERS" --save-every 100 --seed "$SEED" "$@")
mkdir -p "$OUT"
if [ -x /usr/local/bin/navrl-python ]; then
    ROOT=$BASE/stage; OD=$(mktemp -d "${TMPDIR:-/tmp}/omnidrones.XXXXXX")
    cp -a "$ROOT/isaac-training/third_party/OmniDrones/." "$OD/"; cp -a "$ROOT/benchmark/compat/isaac-training/third_party/OmniDrones/." "$OD/"
    export PYTHONPATH="$OD:$ROOT/benchmark:$BASE/flat:${PYTHONPATH:-}" PYTHONNOUSERSITE=1 NAVRL_SHARED_ROOT=$ROOT RQ1_FLAT=$BASE/flat
    cd "$ROOT"
    exec timeout --kill-after=20s "${TIMEOUT:-172800}" /usr/local/bin/navrl-python -B "$BASE/flat/$TRAINER" "${ARGS[@]}" --output-dir "$OUT/run"
fi
IMAGE=${NAVRL_IMAGE:-sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0}
LAB=${ISAACLAB:-/home/r14922114/Desktop/isaacsim-workspace/IsaacLab}
chmod 2777 "$OUT"; lab=""
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do lab+="${lab:+:}/workspace/IsaacLab/source/$p"; done
inner='set -e; umask 0002
cp -a /workspace/NavRL/isaac-training/third_party/OmniDrones /tmp/OmniDrones
cp -a /workspace/NavRL/benchmark/compat/isaac-training/third_party/OmniDrones/. /tmp/OmniDrones/
export PYTHONPATH="/tmp/OmniDrones:$LAB_SOURCES:/workspace/NavRL/benchmark:/flat:/workspace/NavRL"
export NAVRL_SHARED_ROOT=/workspace/NavRL RQ1_FLAT=/flat PYTHONNOUSERSITE=1
cd /workspace/NavRL
exec /isaac-sim/python.sh -B /flat/$TRAINER "$@"'
exec timeout --kill-after=20s "${TIMEOUT:-172800}" docker run --rm --pull=never --name "tsaiying-final-$RANDOM$RANDOM" \
    --runtime=nvidia --gpus all --user isaac-sim --network host --shm-size=2g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json -e MIN_DRIVER_VERSION=570.169 \
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    -e "TRAINER=$TRAINER" -e "LAB_SOURCES=$lab" -e HEAD_W="${HEAD_W:-0.03}" -e RESUME="${RESUME:-}" -e RESUME_IT="${RESUME_IT:-0}" \
    --mount "type=bind,src=$LAB,dst=/workspace/IsaacLab,readonly" \
    --mount "type=bind,src=$BASE/stage,dst=/workspace/NavRL,readonly" \
    --mount "type=bind,src=$BASE/flat,dst=/flat,readonly" --mount "type=bind,src=$OUT,dst=/outputs" \
    -w /workspace/NavRL --entrypoint /bin/bash "$IMAGE" -c "$inner" _ "${ARGS[@]}" --output-dir /outputs/run
