#!/usr/bin/env bash
# Run train_s1.py (or eval_s1.py) in a fresh, private container of the verified Isaac Sim 5.1 image.
#
#   bash run_train.sh NAME SCRIPT MODE [args...]
#     NAME    output directory under research/rq1_active_obs/isaac_train/runs/ (must not exist;
#             RQ1_OUT_ROOT=<dir> writes and reads checkpoints there instead)
#     SCRIPT  train_s1.py | eval_s1.py | run_s1_shared.py | check_721.py | diag_722.py (collect) | check_723.py (collect)
#     MODE    train_s1.py: smoke | bench | check | train ; eval_s1.py, run_s1_shared.py: eval
#   e.g. bash run_train.sh bench_n256 train_s1.py bench --num-envs 256
#
# Shared code: `git archive` of the pinned feat/shared-benchmark commit (never a working tree) plus the new
# RQ1 variant YAML files from isaac_train/config/ (added to benchmark/config/; no shared file is replaced),
# mounted read-only. Research code: isaac_train/*.py, ../train.py (Policy / train() source) and the 3D-B
# adapter, read-only. Only runs/NAME is written. While the container runs, the host samples GPU memory
# (nvidia-smi, whole GPU) into runs/NAME/gpu_mem.csv.
# RQ1_TIMEOUT (s, default 36000): on timeout the container itself is stopped (docker stop), not only the CLI (7.21).
set -euo pipefail
NAME=${1:?name}; SCRIPT=${2:?script}; shift 2
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RQ1="$(dirname "$HERE")"
INTEG="$(git -C "$HERE" rev-parse --show-toplevel)"
SHARED_COMMIT=384d6bcc4863e8d7c192d4ba9691f5e553488fbc
IMAGE=sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0   # isaac-sim-5.1-omnidrones:gui-navrl
LAB=${ISAACLAB:-/home/r14922114/Desktop/isaacsim-workspace/IsaacLab}
OUT_ROOT=${RQ1_OUT_ROOT:-$HERE/runs}             # runs_best/ for queue_best.sh
INPUTS=${RQ1_INPUTS:-$OUT_ROOT}                 # checkpoints for eval_s1.py, mounted read-only at /inputs
STAGE_ROOT=${RQ1_STAGE:-${TMPDIR:-/tmp}/rq1-stage-$(id -un)}
TIMEOUT=${RQ1_TIMEOUT:-36000}

[[ "$SCRIPT" == train_s1.py || "$SCRIPT" == eval_s1.py || "$SCRIPT" == run_s1_shared.py || "$SCRIPT" == check_721.py || "$SCRIPT" == diag_722.py || "$SCRIPT" == check_723.py ]] || { echo "unknown script $SCRIPT" >&2; exit 1; }
[[ ! -e "$OUT_ROOT/$NAME" ]] || { echo "$OUT_ROOT/$NAME exists; choose a fresh name" >&2; exit 1; }
[[ "$(git -C "$LAB" -c safe.directory='*' rev-parse HEAD)" == 37ddf626871758333d6ed89cf64ad702aef127d0 ]] || { echo 'unexpected Isaac Lab commit' >&2; exit 1; }

mkdir -p "$STAGE_ROOT"
stage="$(mktemp -d "$STAGE_ROOT/$NAME.XXXX")"
mkdir -p "$stage/source" "$stage/rq1"
git -C "$INTEG" archive "$SHARED_COMMIT" benchmark examples isaac-training/training/cfg \
    isaac-training/training/scripts/utils.py isaac-training/third_party/OmniDrones | tar -x -C "$stage/source"
for f in $(cd "$HERE/config" && find . -name '*.yaml'); do
    [[ ! -e "$stage/source/benchmark/config/$f" ]] || { echo "variant file $f would replace a shared file" >&2; exit 1; }
    mkdir -p "$(dirname "$stage/source/benchmark/config/$f")"
    cp "$HERE/config/$f" "$stage/source/benchmark/config/$f"
done
cp "$HERE"/*.py "$stage/rq1/"
cp "$RQ1/train.py" "$stage/rq1/"                       # Policy / train() source only
cp "$RQ1/isaac_bridge/rq1_adapter.py" "$RQ1/isaac_bridge/run_rq1.py" "$stage/rq1/"
chmod -R a+rX "$stage"

mkdir -p "$OUT_ROOT"
chgrp isaac-workspace "$OUT_ROOT" && chmod 2775 "$OUT_ROOT"    # container user isaac-sim is in isaac-workspace

lab_sources=""
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
    lab_sources+="${lab_sources:+:}/workspace/IsaacLab/source/$p"
done
research_commit="$(git -C "$INTEG" rev-parse HEAD)"
research_dirty="$(git -C "$INTEG" status --porcelain -- research/rq1_active_obs/isaac_train research/rq1_active_obs/train.py | { grep -v '^?? .*runs/' || true; } | wc -l)"
inner='set -e; umask 0002
cp -a /workspace/NavRL/isaac-training/third_party/OmniDrones /tmp/OmniDrones
cp -a /workspace/NavRL/benchmark/compat/isaac-training/third_party/OmniDrones/. /tmp/OmniDrones/
export PYTHONPATH="/tmp/OmniDrones:$LAB_SOURCES:/workspace/NavRL/benchmark:/workspace/rq1"
export PYTHONNOUSERSITE=1
script=$1; shift
exec /isaac-sim/python.sh -B /workspace/rq1/$script "$@"'

echo "stage=$stage out=$OUT_ROOT/$NAME"
mkdir -p "$OUT_ROOT/.gpu"
gpu_log="$OUT_ROOT/.gpu/$NAME.csv"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 > "$gpu_log" &
smi=$!
cname="rq1-$NAME-$RANDOM"
trap 'kill $smi 2>/dev/null || true; docker stop -t 10 "$cname" >/dev/null 2>&1 || true; [[ -d "$OUT_ROOT/$NAME" ]] && mv "$gpu_log" "$OUT_ROOT/$NAME/gpu_mem.csv" 2>/dev/null || true' EXIT
set -x
timeout --kill-after=20s "$TIMEOUT" docker run --rm --pull=never --name "$cname" \
    --runtime=nvidia --gpus all --user isaac-sim --network host --shm-size=2g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json -e MIN_DRIVER_VERSION=570.169 \
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1 \
    -e "LAB_SOURCES=$lab_sources" -e NAVRL_SHARED_ROOT=/workspace/NavRL \
    -e "NAVRL_SHARED_COMMIT=$SHARED_COMMIT" -e "RQ1_RESEARCH_COMMIT=$research_commit" \
    -e "RQ1_RESEARCH_DIRTY=$research_dirty" \
    --mount "type=bind,src=$LAB,dst=/workspace/IsaacLab,readonly" \
    --mount "type=bind,src=$stage/source,dst=/workspace/NavRL,readonly" \
    --mount "type=bind,src=$stage/rq1,dst=/workspace/rq1,readonly" \
    --mount "type=bind,src=$INPUTS,dst=/inputs,readonly" \
    --mount "type=bind,src=$OUT_ROOT,dst=/outputs" \
    -w /workspace/NavRL --entrypoint /bin/bash "$IMAGE" -c "$inner" _ \
    "$SCRIPT" "$@" --output-dir "/outputs/$NAME" --label "$NAME"
