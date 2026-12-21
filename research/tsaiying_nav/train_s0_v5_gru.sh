#!/usr/bin/env bash
# Train on S0 in a fresh container of the verified Isaac Sim 5.1 image (5060). The staged checkout is mounted
# read-only; only OUT is written. An existing checkpoint is only read.
#   bash research/tsaiying_nav/train_s0.sh OUT INIT_CHECKPOINT [train_s0_v5_gru.py args...]
set -euo pipefail
OUT=${1:?output dir (must not exist)}; INIT=${2:?initial checkpoint}; shift 2
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE=${NAVRL_IMAGE:-sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0}
LAB=${ISAACLAB:-/home/r14922114/Desktop/isaacsim-workspace/IsaacLab}
[[ ! -e "$OUT" ]] || { echo "$OUT exists; choose a fresh directory" >&2; exit 1; }
mkdir -p "$OUT"; chmod 2777 "$OUT"
INIT="$(readlink -f "$INIT")"
lab=""
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
    lab+="${lab:+:}/workspace/IsaacLab/source/$p"
done
inner='set -e; umask 0002
cp -a /workspace/NavRL/isaac-training/third_party/OmniDrones /tmp/OmniDrones
cp -a /workspace/NavRL/benchmark/compat/isaac-training/third_party/OmniDrones/. /tmp/OmniDrones/
export PYTHONPATH="/tmp/OmniDrones:$LAB_SOURCES:/workspace/NavRL/benchmark:/workspace/NavRL"
export NAVRL_ROOT=/workspace/NavRL PYTHONNOUSERSITE=1
exec /isaac-sim/python.sh -B /workspace/NavRL/research/tsaiying_nav/train_s0_v5_gru.py "$@"'
exec timeout --kill-after=20s "${TIMEOUT:-14400}" docker run --rm --pull=never --name "tsaiying-train-$RANDOM" \
    --runtime=nvidia --gpus all --user isaac-sim --network host --shm-size=2g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json -e MIN_DRIVER_VERSION=570.169 \
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    -e "LAB_SOURCES=$lab" \
    --mount "type=bind,src=$LAB,dst=/workspace/IsaacLab,readonly" \
    --mount "type=bind,src=$ROOT,dst=/workspace/NavRL,readonly" \
    --mount "type=bind,src=$INIT,dst=/inputs/init.pt,readonly" \
    --mount "type=bind,src=$OUT,dst=/outputs" \
    -w /workspace/NavRL --entrypoint /bin/bash "$IMAGE" -c "$inner" _ \
    --out /outputs/run --checkpoint /inputs/init.pt "$@"
