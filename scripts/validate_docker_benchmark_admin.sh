#!/usr/bin/env bash
# Administrator-only validation after the standalone Kit functional gate.
set -Eeuo pipefail
umask 027
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=docker_validation_common.sh
source "$root/scripts/docker_validation_common.sh"
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ $EUID == 0 ]] || die 'Run with sudo from an authenticated local administrator terminal.'
[[ $# -le 1 ]] || die 'Usage: validate_docker_benchmark_admin.sh [PINNED_ISAACLAB_PATH]'
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
unset DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG
lab="$(realpath -e -- "${1:-$root/../runtimes/navrl-isaac51/IsaacLab}")"
lab_rev="$(git -c "safe.directory=$lab" -C "$lab" rev-parse HEAD)"
[[ "$lab_rev" == 37ddf626871758333d6ed89cf64ad702aef127d0 ]] || die "Unexpected Isaac Lab commit: $lab_rev."
[[ "$(cat "$lab/VERSION")" == 2.3.2 ]] || die 'Expected Isaac Lab v2.3.2.'
lab_packages=(isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks)
lab_sources=""
for package in "${lab_packages[@]}"; do
    [[ -f "$lab/source/$package/setup.py" && -f "$lab/source/$package/$package/__init__.py" ]] ||
        die "Isaac Lab source package is missing or incomplete: $package."
    lab_sources+="${lab_sources:+:}/workspace/IsaacLab/source/$package"
done
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
validation_driver_is_supported "$driver" ||
    die 'Expected tested R580 driver 580.178.04 or 580.196.07.'
image_id="$(docker_local image inspect --format '{{.Id}}' isaac-sim-5.1-omnidrones:gui-navrl)"
expected_config=sha256:990773072059f73916ddd916803cb9ab2fa8aaa950e088e984c76de5800d014d
helper="$(sed -n '/^verify_image_config() {$/,/^}$/p' "$root/scripts/setup_docker_admin.sh")"
[[ -n "$helper" ]] || die 'Missing reviewed Docker image identity function.'
# shellcheck disable=SC1090
source /dev/stdin <<< "$helper"
verify_image_config "$image_id" || die 'The live image does not match the original archive.'
read -r -p 'Set ACCEPT_EULA=y after accepting the NVIDIA terms: ' ACCEPT_EULA </dev/tty
[[ "$ACCEPT_EULA" == y ]] || die 'Benchmark validation cancelled.'

run="$(mktemp -d "$(dirname "$root")/benchmark-docker-test.XXXXXXXX")"
prepare_validation_directory "$run" r-x
printf 'Logs and outputs: %s\n' "$run"
printf 'image_id=%s\nimage_config=%s\nisaaclab_commit=%s\ndriver=%s\n' "$image_id" "$expected_config" "$lab_rev" "$driver" > "$run/status.txt"
mkdir "$run/source" "$run/outputs"
prepare_validation_directory "$run/outputs" rwx
mkdir -p "$run/source/scripts" "$run/source/isaac-training/training" "$run/source/isaac-training/third_party"
cp -R -- "$root/benchmark" "$root/examples" "$run/source/"
cp -- "$root/scripts/navrl_benchmark.sh" "$run/source/scripts/"
cp -R -- "$root/isaac-training/training/cfg" "$run/source/isaac-training/training/"
mkdir "$run/source/isaac-training/training/scripts"
cp -- "$root/isaac-training/training/scripts/utils.py" "$run/source/isaac-training/training/scripts/"
cp -R -- "$root/isaac-training/third_party/OmniDrones" "$run/source/isaac-training/third_party/"
# Only staged copies are modified. The container accesses them read-only.
chmod -R g+rX "$run/source"
group_entry="$(getent group rpl_shared)" || die 'Missing rpl_shared group.'
IFS=: read -r _ _ workspace_gid _ <<< "$group_entry"
common=(
    --pull=never --runtime=nvidia --gpus all --user isaac-sim --group-add "$workspace_gid"
    --network host --shm-size=64m
    -e "ACCEPT_EULA=$ACCEPT_EULA"
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1
    -e MIN_DRIVER_VERSION=570.169
    -e "NAVRL_ISAACLAB_SOURCE_PATHS=$lab_sources"
    -e "NAVRL_ISAACLAB_PACKAGES=${lab_packages[*]}"
    --mount "type=bind,src=$lab,dst=/workspace/IsaacLab,readonly"
)
# Expand environment variables in the container, after Kit's image environment is available.
# shellcheck disable=SC2016
lab_env='export PYTHONPATH="$NAVRL_ISAACLAB_SOURCE_PATHS${PYTHONPATH:+:$PYTHONPATH}"; exec "$@"'
token="${run##*.}"
lab_status=0
bounded_container "navrl-lab-$token" 240 "$run/isaaclab.log" "$run/isaaclab-status.txt" \
    "${common[@]}" -i --entrypoint /bin/bash "$image_id" -c "$lab_env" _ /isaac-sim/python.sh -u - <<'PY' || lab_status=$?
import importlib.util
import json
import os
import site
import sys
import traceback
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote, urlsplit

packages = os.environ["NAVRL_ISAACLAB_PACKAGES"].split()
source_root = Path("/workspace/IsaacLab/source")


def check_source_origins(stage):
    for name in packages:
        expected = (source_root / name / name / "__init__.py").resolve()
        spec = importlib.util.find_spec(name)
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        print(f"{stage} {name}: {origin}", flush=True)
        if origin != expected:
            raise RuntimeError(f"{name} resolved to {origin}; expected {expected}")


def log_registration():
    # Report package metadata and relevant path files without running path-file
    # code manually or printing URLs that could contain credentials.
    roots = {Path(entry) for entry in site.getsitepackages() + sys.path if entry}
    print(f"Kit Python: {sys.executable}", flush=True)
    print("Isaac-related PYTHONPATH entries:", flush=True)
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry.startswith(("/isaac-sim", "/workspace/IsaacLab")):
            print(f"  {entry} exists={Path(entry).exists()}", flush=True)
    for root in sorted(roots):
        for path in sorted(root.glob("*.pth")):
            try:
                lines = path.read_text().splitlines()
            except (OSError, UnicodeError):
                continue
            relevant = [line.strip() for line in lines if "isaaclab" in line.lower()]
            if not relevant and "isaaclab" not in path.name.lower():
                continue
            print(f"Isaac Lab .pth: {path}", flush=True)
            for line in relevant:
                if line.startswith(("import ", "import\t")):
                    print("  editable import hook", flush=True)
                elif not line.startswith("#") and "://" not in line:
                    target = root / line
                    print(f"  path exists={target.exists()}: {target}", flush=True)
    for name in packages:
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            print(f"Image distribution metadata absent: {name}", flush=True)
            continue
        try:
            direct = json.loads(distribution.read_text("direct_url.json") or "{}")
            url = urlsplit(direct.get("url", ""))
        except (OSError, ValueError):
            print(f"Unreadable editable-install metadata: {name}", flush=True)
            continue
        origin = unquote(url.path) if url.scheme == "file" else None
        print(f"Image distribution {name} {distribution.version}: "
              f"editable={direct.get('dir_info', {}).get('editable', False)}, "
              f"local origin={origin}, exists={Path(origin).exists() if origin else 'n/a'}",
              flush=True)


log_registration()
check_source_origins("Before Kit")
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 960, "height": 720, "fast_shutdown": True})
try:
    check_source_origins("After Kit")
    import isaaclab
    import isaaclab_assets
    import isaaclab_contrib
    from isaaclab.sensors import RayCaster

    assert isaaclab.__version__ == "0.54.2", isaaclab.__version__
    for module in (isaaclab, isaaclab_assets, isaaclab_contrib):
        origin = Path(module.__file__).resolve()
        assert origin.is_relative_to("/workspace/IsaacLab/source"), origin
        print(f"{module.__name__}: {origin}", flush=True)
    print(f"RayCaster: {RayCaster.__module__}", flush=True)
    app.update()
    print("ISAACLAB_IMPORTS_AND_UPDATE_PASS", flush=True)
    app.close()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
PY
lab_functional=FAIL
if grep -Fxq ISAACLAB_IMPORTS_AND_UPDATE_PASS "$run/isaaclab.log"; then lab_functional=PASS; fi
printf 'isaaclab_functional=%s\nisaaclab_exit=%s\n' "$lab_functional" "$lab_status" | tee -a "$run/status.txt"
[[ "$lab_functional" == PASS ]] || die "Isaac Lab did not pass. See $run/isaaclab.log."
grep -Fxq cleanup=PASS "$run/isaaclab-status.txt" || die 'Isaac Lab container cleanup could not be verified.'

verify_results() {
    python3 - "$1" <<'PY'
import json
import math
from pathlib import Path
import sys

out = Path(sys.argv[1])
for name in ("benchmark.yaml", "resolved.yaml"):
    if not (out / name).read_text().strip():
        raise SystemExit(f"{name} is empty")
runtime = json.loads((out / "runtime.json").read_text())
episodes = json.loads((out / "episodes.json").read_text())
bank = json.loads((out / "scenario_bank.json").read_text())
if runtime["shutdown_mode"] != "fast" or len(episodes) != 1 or len(bank) != 1:
    raise SystemExit("Unexpected runtime or smoke result shape")
row = episodes[0]
if row["seed"] != bank[0]["seed"] or not 1 <= row["steps"] <= 64:
    raise SystemExit("Unexpected scenario or rollout length")
if not all(math.isfinite(row[key]) for key in ("duration_s", "path_length")):
    raise SystemExit("Nonfinite metrics")
print(f"Saved outputs verified: {out}")
PY
}

run_case() {
    local name="$1" code=0 functional=FAIL termination=FAIL artifact_status=FAIL
    shift
    local -a checkpoint=()
    if [[ "$name" == ppo-* ]]; then
        checkpoint=(--mount "type=bind,src=$root/quick-demos/ckpts/navrl_checkpoint.pt,dst=/inputs/policy.pt,readonly")
    fi
    printf 'Running %s (300-second limit including Kit shutdown)\n' "$name"
    bounded_container "navrl-$name-$token" 300 "$run/$name.log" "$run/$name-status.txt" \
        "${common[@]}" "${checkpoint[@]}" \
        --mount "type=bind,src=$run/source,dst=/workspace/NavRL,readonly" \
        --mount "type=bind,src=$run/outputs,dst=/outputs" \
        -e NAVRL_PYTHON=/isaac-sim/python.sh -w /workspace/NavRL \
        --entrypoint /bin/bash "$image_id" -c "$lab_env" _ \
        bash scripts/navrl_benchmark.sh smoke --headless --shutdown-mode fast --output-dir "/outputs/$name" "$@" ||
        code=$?
    if grep -Fxq NAVRL_RUN_COMPLETE "$run/$name.log"; then functional=PASS; fi
    if verify_results "$run/outputs/$name" >> "$run/$name-status.txt" 2>&1; then artifact_status=PASS; fi
    if (( code == 0 )); then termination=PASS; fi
    printf '%s functional=%s artifacts=%s termination=%s exit=%s\n' \
        "$name" "$functional" "$artifact_status" "$termination" "$code" | tee -a "$run/status.txt"
    grep -Fxq cleanup=PASS "$run/$name-status.txt" ||
        die "Container cleanup could not be verified for $name. Inspect $run/$name-status.txt before continuing."
    [[ "$functional" == PASS && "$artifact_status" == PASS && "$termination" == PASS ]]
}
failed=0
if (( lab_status != 0 )); then failed=1; fi
run_case canonical-rule || failed=1
run_case custom --method examples.benchmark_controller:create || failed=1
run_case ppo-canonical --method ppo --checkpoint /inputs/policy.pt || failed=1
run_case ppo-historical --method ppo --checkpoint /inputs/policy.pt --override protocol=historical || failed=1
run_case transparent --override sensor.condition=transparent_dynamic || failed=1
printf 'Logs and outputs: %s\n' "$run"
exit "$failed"
