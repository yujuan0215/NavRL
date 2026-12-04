#!/usr/bin/env bash
# Review before running in an administrator terminal. No automatic reboot.
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=rollback_nvidia_r615_admin.sh
source "$root/rollback_nvidia_r615_admin.sh"
trap 'printf "Migration stopped at line %s. If packages changed, do not reboot until the module is verified or R615 is restored.\n" "$LINENO" >&2' ERR

case "${1:-}" in
    --help|-h) echo "Usage: sudo bash $0 --verify-image | --check | --apply"; exit 0 ;;
    --verify-image|--check|--apply) [[ $# == 1 ]] || die 'Unexpected arguments.' ;;
    *) die 'Choose --verify-image, --check, or --apply.' ;;
esac
(( EUID == 0 )) || die 'Use a trusted administrator terminal and authenticate sudo there.'
unset DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG

check_original_image() {
    local image_id helper script="$root/setup_docker_admin.sh"
    local expected_config=sha256:990773072059f73916ddd916803cb9ab2fa8aaa950e088e984c76de5800d014d
    helper="$(sed -n '/^verify_image_config() {$/,/^}$/p' "$script")"
    [[ -n "$helper" ]] || die 'The existing Docker identity helper was not found.'
    # Source only the reviewed, read-only identity function, not the installer.
    # shellcheck disable=SC1090
    source /dev/stdin <<< "$helper"
    image_id="$(docker --host unix:///run/docker.sock image inspect \
        --format '{{.Id}}' isaac-sim-5.1-omnidrones:gui-navrl)"
    verify_image_config "$image_id" || die 'The loaded image did not match the recorded archive config.'
    printf 'PASS: Docker image %s references %s\n' "$image_id" "$expected_config"
}

check_original_image
if [[ "$1" == --verify-image ]]; then exit 0; fi
host_preflight
lock_recovery
[[ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)" == 615.71.09 ]] ||
    die 'Expected the currently working R615 driver baseline.'
verify_module 615.71.09
verify_staged 615
verify_staged 580
review_transaction 580
if [[ "$1" == --check ]]; then echo 'Preflight passed. No packages were changed.'; exit 0; fi

[[ -z "$(dpkg --audit)" ]] || die 'dpkg reports unfinished package operations. Resolve them before migration.'
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)" ]] ||
    die 'GPU compute processes are active. Stop them before changing the driver.'
read -r -p 'With local console recovery available, type INSTALL-580 to proceed: ' answer </dev/tty
[[ "$answer" == INSTALL-580 ]] || die 'Migration cancelled.'

snapshot="$(mktemp -d "$recovery/pre-migration.XXXXXXXX")"
printf 'Pre-migration snapshot: %s\n' "$snapshot"
dpkg-query -W > "$snapshot/packages.tsv"
apt-mark showmanual > "$snapshot/manual-packages.txt"
apt-mark showhold > "$snapshot/holds.txt"
dkms status > "$snapshot/dkms.txt"
uname -r > "$snapshot/kernel.txt"
nvidia-smi --query-gpu=name,driver_version,pci.device_id --format=csv > "$snapshot/nvidia.csv"
mokutil --sb-state > "$snapshot/secure-boot.txt"
systemctl show display-manager -p Id -p ActiveState > "$snapshot/display-manager.txt"
for path in /etc/modprobe.d /etc/X11 /etc/default/grub; do
    if [[ -e "$path" ]]; then cp -a --parents -- "$path" "$snapshot/"; fi
done

install_set 580
verify_module 580.178.04
update-initramfs -u -k "$kernel"
echo 'R580 is installed on disk and the initramfs update completed. Reboot manually when ready.'
