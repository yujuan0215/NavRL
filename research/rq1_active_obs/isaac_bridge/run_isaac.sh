#!/usr/bin/env bash
# Run run_rq1.py in a fresh, private container of the verified Isaac Sim 5.1 image.
#
#   bash run_isaac.sh NAME MODE CONFIG COND [extra run_rq1.py args...]
#     NAME    output directory name under research/rq1_active_obs/isaac_runs/ (must not exist)
#     MODE    init | smoke | eval
#     CONFIG  benchmark (shared 160 deg reference sensor) | rq1_fov90 (90 deg named variant)
#     COND    checkpoint directory under $RQ1_RUNS (default runs_3d/), e.g. s3_canon_fix_s0;
#             for batch 3D-B: RQ1_RUNS=.../runs_3d_b with COND s3p_lane_trig_fix_s0
#
# The shared code is exported with `git archive` from the pinned feat/shared-benchmark commit
# (never from a working tree), the two rq1_fov90 YAML files are added, and everything is mounted
# read-only. Checkpoints are mounted read-only. Nothing is written outside isaac_runs/NAME.
set -euo pipefail
NAME=${1:?name}; MODE=${2:?mode}; CONFIG=${3:?config}; COND=${4:?cond}; shift 4
BRIDGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RQ1="$(dirname "$BRIDGE")"
INTEG="$(git -C "$BRIDGE" rev-parse --show-toplevel)"
SHARED_COMMIT=384d6bcc4863e8d7c192d4ba9691f5e553488fbc
IMAGE=sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0   # isaac-sim-5.1-omnidrones:gui-navrl
LAB=${ISAACLAB:-/home/r14922114/Desktop/isaacsim-workspace/IsaacLab}
RUNS=${RQ1_RUNS:-/home/rpl_guest/yujuan/NavRL/research/rq1_active_obs/runs_3d}
OUT_ROOT="$RQ1/isaac_runs"
STAGE_ROOT=${RQ1_STAGE:-/tmp/claude-1001/s/114038049789/scratchpad/rq1-stage}
TIMEOUT=${RQ1_TIMEOUT:-3600}

[[ -f "$RUNS/$COND/policy.pt" ]] || { echo "missing $RUNS/$COND/policy.pt" >&2; exit 1; }
[[ ! -e "$OUT_ROOT/$NAME" ]] || { echo "$OUT_ROOT/$NAME exists; choose a fresh name" >&2; exit 1; }
[[ "$(git -C "$LAB" -c safe.directory='*' rev-parse HEAD)" == 37ddf626871758333d6ed89cf64ad702aef127d0 ]] || { echo 'unexpected Isaac Lab commit' >&2; exit 1; }

mkdir -p "$STAGE_ROOT"
stage="$(mktemp -d "$STAGE_ROOT/$NAME.XXXX")"
mkdir -p "$stage/source" "$stage/rq1"
git -C "$INTEG" archive "$SHARED_COMMIT" benchmark examples isaac-training/training/cfg \
    isaac-training/training/scripts/utils.py isaac-training/third_party/OmniDrones | tar -x -C "$stage/source"
cp "$INTEG/benchmark/config/sensor/rq1_fov90.yaml" "$stage/source/benchmark/config/sensor/"
cp "$INTEG/benchmark/config/rq1_fov90.yaml" "$stage/source/benchmark/config/"
cp "$BRIDGE/rq1_adapter.py" "$BRIDGE/run_rq1.py" "$stage/rq1/"
cp "$RQ1/train.py" "$stage/rq1/"            # read by the adapter for the Policy class source only
cp "$RQ1/shared_env3d.py" "$stage/rq1/"     # read by the adapter for alt_filter() only
chmod -R a+rX "$stage"

mkdir -p "$OUT_ROOT"
chgrp isaac-workspace "$OUT_ROOT" && chmod 2775 "$OUT_ROOT"    # container user isaac-sim is in isaac-workspace

lab_sources=""
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
    lab_sources+="${lab_sources:+:}/workspace/IsaacLab/source/$p"
done
research_commit="$(git -C "$INTEG" rev-parse HEAD)"
inner='set -e; umask 0002
cp -a /workspace/NavRL/isaac-training/third_party/OmniDrones /tmp/OmniDrones
cp -a /workspace/NavRL/benchmark/compat/isaac-training/third_party/OmniDrones/. /tmp/OmniDrones/
export PYTHONPATH="/tmp/OmniDrones:$LAB_SOURCES:/workspace/NavRL/benchmark:/workspace/rq1"
export PYTHONNOUSERSITE=1
exec /isaac-sim/python.sh -B /workspace/rq1/run_rq1.py "$@"'

echo "stage=$stage out=$OUT_ROOT/$NAME"
set -x
timeout --kill-after=20s "$TIMEOUT" docker run --rm --pull=never --name "rq1-$NAME-$RANDOM" \
    --runtime=nvidia --gpus all --user isaac-sim --network host --shm-size=1g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json -e MIN_DRIVER_VERSION=570.169 \
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    -e "LAB_SOURCES=$lab_sources" -e NAVRL_SHARED_ROOT=/workspace/NavRL \
    -e "NAVRL_SHARED_COMMIT=$SHARED_COMMIT" -e "RQ1_RESEARCH_COMMIT=$research_commit" \
    --mount "type=bind,src=$LAB,dst=/workspace/IsaacLab,readonly" \
    --mount "type=bind,src=$stage/source,dst=/workspace/NavRL,readonly" \
    --mount "type=bind,src=$stage/rq1,dst=/workspace/rq1,readonly" \
    --mount "type=bind,src=$RUNS,dst=/inputs/runs_3d,readonly" \
    --mount "type=bind,src=$OUT_ROOT,dst=/outputs" \
    -w /workspace/NavRL --entrypoint /bin/bash "$IMAGE" -c "$inner" _ \
    "$MODE" --config "$CONFIG" --scenario warehouse_single --method rq1_adapter:create \
    --override "method.checkpoint=/inputs/runs_3d/$COND/policy.pt" \
    --output-dir "/outputs/$NAME" --shutdown-mode fast --label "$NAME" "$@"
