#!/usr/bin/env bash
# Administrator-only validation. Uses existing images and makes no package changes.
set -Eeuo pipefail
umask 027

readonly expected_config=sha256:990773072059f73916ddd916803cb9ab2fa8aaa950e088e984c76de5800d014d
readonly tag=isaac-sim-5.1-omnidrones:gui-navrl
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ $EUID == 0 ]] || die 'Run with sudo from an authenticated local administrator terminal.'
mode="${1:---graceful}"
[[ $# -le 1 && ( "$mode" == --graceful || "$mode" == --fast ) ]] ||
    die 'Usage: validate_docker_kit_admin.sh [--graceful|--fast]'
# shellcheck source=docker_validation_common.sh
source "$root/scripts/docker_validation_common.sh"
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
unset DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG

gpu_line="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
printf 'Host GPU: %s\n' "$gpu_line"
expected_driver="${gpu_line##*, }"
[[ "$gpu_line" == "NVIDIA GeForce RTX 5070 Ti, $expected_driver" ]] &&
    validation_driver_is_supported "$expected_driver" ||
    die 'Expected the RTX 5070 Ti on tested driver 580.178.04 or 580.196.07.'
[[ "$(modinfo -F version nvidia)" == "$expected_driver" &&
   "$(modinfo -F license nvidia)" == 'Dual MIT/GPL' ]] || die 'Unexpected on-disk NVIDIA module.'
dkms_status="$(dkms status -m nvidia -v "$expected_driver" -k "$(uname -r)")"
printf '%s\n' "$dkms_status"
[[ "$dkms_status" == *': installed' ]] || die 'Expected the R580 DKMS module for the running kernel.'
systemctl is-active docker.service containerd.service
home_device="$(findmnt -nr -T /home -o MAJ:MIN)"
for tool in docker containerd; do
    target="/var/lib/$tool"
    [[ "$(findmnt -nr -M "$target" -o MAJ:MIN)" == "$home_device" &&
       "$(findmnt -nr -M "$target" -o FSROOT)" == "/navrl-container-storage/$tool" ]] ||
        die "Unexpected Docker or containerd storage at $target."
    findmnt -M "$target" -o TARGET,SOURCE,FSROOT
done

[[ "$(docker_local info --format '{{.DockerRootDir}}')" == /var/lib/docker ]] ||
    die 'Unexpected Docker data-root.'
image_id="$(docker_local image inspect --format '{{.Id}}' "$tag")"
printf 'Existing original image tag: %s (%s)\n' "$tag" "$image_id"

group_entry="$(getent group rpl_shared)" || die 'Missing rpl_shared group.'
IFS=: read -r _ _ workspace_gid _ <<< "$group_entry"
run="$(mktemp -d "$(dirname "$root")/kit-docker-test.XXXXXXXX")"
prepare_validation_directory "$run" r-x
printf 'Logs: %s\n' "$run"
printf 'image_id=%s\ndriver=%s\n' "$image_id" "$expected_driver" > "$run/status.txt"

run_token="${run##*.}"
if bounded_container "navrl-gpu-$run_token" 45 "$run/gpu-passthrough.log" "$run/gpu-status.txt" \
    --pull=never --runtime=nvidia --gpus all ubuntu:24.04 \
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader &&
    grep -Fxq "$gpu_line" "$run/gpu-passthrough.log"; then
    printf 'gpu_passthrough=PASS\n' >> "$run/status.txt"
else
    printf 'gpu_passthrough=FAIL\n' >> "$run/status.txt"
    die 'Docker GPU passthrough failed.'
fi

helper="$(sed -n '/^verify_image_config() {$/,/^}$/p' "$root/scripts/setup_docker_admin.sh")"
[[ -n "$helper" ]] || die 'Missing reviewed Docker image identity function.'
# Load only the read-only image identity function from the reviewed setup script.
# shellcheck disable=SC1090
source /dev/stdin <<< "$helper"
if ! verify_image_config "$image_id"; then
    printf 'image_identity=FAIL\n' >> "$run/status.txt"
    die 'The existing image could not be verified against the archive config digest.'
fi
printf 'image_identity=PASS\nimage_config=%s\n' "$expected_config" | tee -a "$run/status.txt"

read -r -p 'Set ACCEPT_EULA=y after accepting the NVIDIA terms: ' ACCEPT_EULA </dev/tty
[[ "$ACCEPT_EULA" == y ]] || die 'Kit smoke cancelled.'
common=(
    --pull=never --runtime=nvidia --gpus all --user isaac-sim
    --group-add "$workspace_gid"
    --network host --shm-size=64m
    -e "ACCEPT_EULA=$ACCEPT_EULA"
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all
    -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
    -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1
    -e MIN_DRIVER_VERSION=570.169
)
fast_shutdown=0
if [[ "$mode" == --fast ]]; then fast_shutdown=1; fi
printf 'shutdown_mode=%s\n' "${mode#--}" >> "$run/status.txt"
standalone_exit=0
bounded_container "navrl-kit-$run_token" 240 "$run/standalone-headless.log" "$run/status.txt" \
    "${common[@]}" -i -e "NAVRL_KIT_FAST_SHUTDOWN=$fast_shutdown" \
    --entrypoint /isaac-sim/python.sh "$image_id" -u - <<'PY' || standalone_exit=$?
import atexit
import os
from isaacsim import SimulationApp

print("KIT_START", flush=True)
app = SimulationApp({"headless": True, "anti_aliasing": 1, "width": 960,
                     "height": 720, "fast_shutdown": os.environ["NAVRL_KIT_FAST_SHUTDOWN"] == "1"})
try:
    print("KIT_INITIALIZED", flush=True)
    for _ in range(10):
        app.update()
    print("KIT_UPDATES_DONE", flush=True)
finally:
    print("KIT_CLOSING", flush=True)
    app.close()
print("KIT_CLOSED", flush=True)
atexit.register(lambda: print("KIT_PYTHON_ATEXIT", flush=True))
PY
printf 'standalone_exit=%s\n' "$standalone_exit" | tee -a "$run/status.txt"
functional=PASS
for marker in KIT_INITIALIZED KIT_UPDATES_DONE KIT_CLOSING KIT_CLOSED; do
    if grep -Fxq "$marker" "$run/standalone-headless.log"; then
        printf '%s=PASS\n' "$marker" | tee -a "$run/status.txt"
    elif [[ "$marker" == KIT_CLOSED && "$mode" == --fast ]]; then
        printf '%s=NOT_REQUIRED_FAST_MODE\n' "$marker" | tee -a "$run/status.txt"
    else
        printf '%s=FAIL\n' "$marker" | tee -a "$run/status.txt"
        if [[ "$marker" == KIT_INITIALIZED || "$marker" == KIT_UPDATES_DONE ]]; then functional=FAIL; fi
    fi
done
termination=PASS
if (( standalone_exit != 0 )); then termination=FAIL; fi
printf 'functional_kit=%s\nprocess_termination=%s\n' "$functional" "$termination" | tee -a "$run/status.txt"
printf 'Logs: %s\n' "$run"
if [[ "$functional" != PASS || "$termination" != PASS ]] ||
    grep -q '^KIT_.*=FAIL$' "$run/status.txt"; then
    die 'Kit validation did not pass all required checks. See the separate functional and termination results.'
fi
