#!/usr/bin/env bash
# 5060 (docker): S2/S3 with the coordination group's allocator (branch research/tzuni-shared-coordination, GRU world model)
# choosing among all 12 stations, and a navigation checkpoint flying. CHECKPOINT must lie below $BASE/ckpt.
#   [BODY=1] [ALLOC_MODE=gru|none] bash run_alloc_docker.sh OUTDIR CKPT_NAME open|warehouse [run.py args]
set -euo pipefail
OUT=${1:?output dir}; CKPT=${2:?name below $BASE/ckpt}; SC=${3:?scene}; shift 3
BASE=${BASE:-$HOME/tsaiying-nav-alloc}
IMAGE=${NAVRL_IMAGE:-sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0}
LAB=${ISAACLAB:-/home/r14922114/Desktop/isaacsim-workspace/IsaacLab}
mkdir -p "$OUT"; chmod 2777 "$OUT"
DUR='scenario.station_service_durations_s=[7,3,5,5,3,3,7,3,7,7,5,5]'    # coordination group's candidate list (their yaml)
C=method.coordination
A=(--allocator coordination.allocator:create --override "$DUR"
   --override $C.mode=${ALLOC_MODE:-gru} --override $C.frequency_hz=62 --override $C.deadline_s=120
   --override $C.stale_forecast=truncate --override $C.early_return=log_only --override $C.opening=none
   --override $C.team_size=4 --override $C.log_dir=/outputs/allocator_logs)
if [[ ${ALLOC_MODE:-gru} == gru ]]; then
  A+=(--override $C.checkpoint=/ckpt/world_model.pt --override $C.device=cpu
      --override $C.checkpoint_sha256=b24dbca9f51086c3f7960191dcdb4485f19a5521a81da11f58c9e3e62c959577)
fi
case $SC in
  open) A+=(--scenario open_multi);;
  warehouse) A+=(--scenario warehouse_multi --override information.map_prior=true --override $C.distance=nominal_astar);;
  *) echo "scene must be open or warehouse" >&2; exit 2;;
esac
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
exec /isaac-sim/python.sh -B /flat/run_rq1_multi.py eval "$@"'
exec timeout --kill-after=20s "${TIMEOUT:-86400}" docker run --rm --pull=never --name "tsaiying-alloc-$RANDOM$RANDOM" \
    --runtime=nvidia --gpus all --user isaac-sim --network host --shm-size=2g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json -e MIN_DRIVER_VERSION=570.169 \
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    -e "LAB_SOURCES=$lab" -e HOLD_Z=${HOLD_Z:-1.2} -e BODY=${BODY:-0} -e MIRROR=${MIRROR:-} -e SHELF_MOD=${SHELF_MOD:-} \
    ${HEAD_LOG:+-e HEAD_LOG=/outputs/head.jsonl} \
    --mount "type=bind,src=$LAB,dst=/workspace/IsaacLab,readonly" \
    --mount "type=bind,src=$BASE/stage,dst=/workspace/NavRL,readonly" \
    --mount "type=bind,src=$BASE/flat,dst=/flat,readonly" \
    --mount "type=bind,src=$BASE/ckpt,dst=/ckpt,readonly" --mount "type=bind,src=$OUT,dst=/outputs" \
    -w /workspace/NavRL --entrypoint /bin/bash "$IMAGE" -c "$inner" _ "${A[@]}" --method rq1_multi:create \
    --override "method.checkpoint=/ckpt/$CKPT" --override method.vmax=1.3038404810405297 --override method.vzmax=0.45 \
    --override method.physics_hz=62 --headless --shutdown-mode fast --output-dir /outputs/run "$@"
