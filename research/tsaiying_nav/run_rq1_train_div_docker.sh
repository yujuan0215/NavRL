#!/usr/bin/env bash
# 5060 (docker): yujuan-method trainer, div environment (see run_rq1_train_div.py). Run from $BASE (default ~/tsaiying-nav-div)
# containing stage/ (shared checkout + research files) and flat/ (her isaac_train files + train.py + run_rq1_train_div.py).
#   [BODY=1] [HEAD_W=0.03] bash run_rq1_train_div_docker.sh OUTDIR train --action rq1_yaw ...
set -euo pipefail
OUT=${1:?output dir}; shift
BASE=${BASE:-$HOME/tsaiying-nav-div}
IMAGE=${NAVRL_IMAGE:-sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0}
LAB=${ISAACLAB:-/home/r14922114/Desktop/isaacsim-workspace/IsaacLab}
mkdir -p "$OUT"; chmod 2777 "$OUT"; cp "$BASE/stage/research/tsaiying_nav/run_rq1_train_div.py" "$BASE/flat/"
lab=""
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
    lab+="${lab:+:}/workspace/IsaacLab/source/$p"
done
inner='set -e; umask 0002
cp -a /workspace/NavRL/isaac-training/third_party/OmniDrones /tmp/OmniDrones
cp -a /workspace/NavRL/benchmark/compat/isaac-training/third_party/OmniDrones/. /tmp/OmniDrones/
export PYTHONPATH="/tmp/OmniDrones:$LAB_SOURCES:/workspace/NavRL/benchmark:/flat:/workspace/NavRL"
export NAVRL_SHARED_ROOT=/workspace/NavRL RQ1_FLAT=/flat PYTHONNOUSERSITE=1
cd /workspace/NavRL
exec /isaac-sim/python.sh -B /flat/run_rq1_train_div.py "$@"'
exec timeout --kill-after=20s "${TIMEOUT:-86400}" docker run --rm --pull=never --name "tsaiying-div-$RANDOM" \
    --runtime=nvidia --gpus all --user isaac-sim --network host --shm-size=2g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json -e MIN_DRIVER_VERSION=570.169 \
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    -e "LAB_SOURCES=$lab" -e HOLD_Z=${HOLD_Z:-1.2} -e BODY=${BODY:-0} -e HEAD_W=${HEAD_W:-0.03} \
    --mount "type=bind,src=$LAB,dst=/workspace/IsaacLab,readonly" \
    --mount "type=bind,src=$BASE/stage,dst=/workspace/NavRL,readonly" \
    --mount "type=bind,src=$BASE/flat,dst=/flat,readonly" \
    --mount "type=bind,src=$OUT,dst=/outputs" \
    -w /workspace/NavRL --entrypoint /bin/bash "$IMAGE" -c "$inner" _ "$@" --output-dir /outputs/run
