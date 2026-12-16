#!/usr/bin/env bash
# Run the shared benchmark runner with the tsaiying navigation adapter in a fresh container of the verified
# Isaac Sim 5.1 image (5060 host). The checkout is staged read-only; only OUT_DIR is written.
#
#   bash research/tsaiying_nav/run_shared.sh OUT_DIR CHECKPOINT MODE [run.py args...]
#   e.g. bash research/tsaiying_nav/run_shared.sh ~/tsaiying-nav-integration/runs/s1_smoke \
#            /path/policy.pt smoke --scenario warehouse_single
#        add --override scenario.num_scripted_obstacles=0 for S0.
set -euo pipefail
OUT=${1:?output dir (must not exist)}; CKPT=${2:?checkpoint}; MODE=${3:?smoke|eval|init}; shift 3
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE=${NAVRL_IMAGE:-sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0}  # isaac-sim-5.1-omnidrones:gui-navrl
LAB=${ISAACLAB:-/home/r14922114/Desktop/isaacsim-workspace/IsaacLab}
[[ ! -e "$OUT" ]] || { echo "$OUT exists; choose a fresh directory" >&2; exit 1; }
[[ -f "$ROOT/isaac-training/third_party/OmniDrones/omni_drones/__init__.py" ]] || {
    echo "stage a full checkout (OmniDrones missing under $ROOT)" >&2; exit 1; }
if [[ ${NAVRL_METHOD:-adapter} == ppo ]]; then   # the shared historical-PPO adapter (8-d state checkpoints)
    METHOD_ARGS="--method ppo --checkpoint /inputs/policy.pt"
else
    METHOD_ARGS="--method research.tsaiying_nav.adapter:create --override method.checkpoint=/inputs/policy.pt"
fi
mkdir -p "$OUT"; chmod 2777 "$OUT"   # run.py creates the fresh subdirectory run/
CKPT="$(readlink -f "$CKPT")"
lab=""
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
    lab+="${lab:+:}/workspace/IsaacLab/source/$p"
done
inner='set -e; umask 0002
export PYTHONPATH="$LAB_SOURCES:/workspace/NavRL"
NAVRL_PYTHON=/isaac-sim/python.sh exec bash scripts/navrl_benchmark.sh "$@"'
exec timeout --kill-after=20s "${TIMEOUT:-1800}" docker run --rm --pull=never --name "tsaiying-nav-$RANDOM" \
    --runtime=nvidia --gpus all --user isaac-sim --network host --shm-size=2g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json -e MIN_DRIVER_VERSION=570.169 \
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    -e "LAB_SOURCES=$lab" -e PYTHONNOUSERSITE=1 \
    --mount "type=bind,src=$LAB,dst=/workspace/IsaacLab,readonly" \
    --mount "type=bind,src=$ROOT,dst=/workspace/NavRL,readonly" \
    --mount "type=bind,src=$CKPT,dst=/inputs/policy.pt,readonly" \
    --mount "type=bind,src=$OUT,dst=/outputs" \
    -w /workspace/NavRL --entrypoint /bin/bash "$IMAGE" -c "$inner" _ \
    "$MODE" $METHOD_ARGS --headless --shutdown-mode fast --output-dir /outputs/run "$@"
