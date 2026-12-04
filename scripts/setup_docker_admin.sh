#!/usr/bin/env bash
# Review before running from an administrator terminal.
set -Eeuo pipefail
umask 022

usage() {
    echo "Usage: sudo bash $0 [--sha256 SENDER_DIGEST]"
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
log() { printf '\n==> %s\n' "$*"; }
trap 'printf "Setup stopped at line %s (exit %s). Fix the reported issue and rerun.\n" "$LINENO" "$?" >&2' ERR

sender_hash=""
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --sha256)
        [[ $# == 2 && "$2" =~ ^[[:xdigit:]]{64}$ ]] || die 'Expected a 64-character SHA-256.'
        sender_hash="${2,,}"
        ;;
    '') [[ $# == 0 ]] || die 'Unexpected arguments.' ;;
    *) usage; exit 2 ;;
esac
[[ $EUID == 0 ]] || die 'Run this script with sudo from your local administrator terminal.'
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
unset DOCKER_HOST DOCKER_CONTEXT DOCKER_CONFIG

readonly store=/home/navrl-container-storage
readonly archive_name=isaac-sim-5.1-omnidrones-gui-navrl.tar
guest_entry="$(getent passwd rpl_guest)" || die 'Missing rpl_guest account.'
IFS=: read -r _ _ _ _ _ guest_home _ <<< "$guest_entry"
[[ "$guest_home" == /* ]] || die 'Expected an absolute rpl_guest home directory.'
readonly source_archive="$guest_home/$archive_name"
readonly archive="$store/archives/$archive_name"
readonly tag=isaac-sim-5.1-omnidrones:gui-navrl
readonly expected_driver=615.71.09
readonly gib=$((1024 ** 3))
readonly docker_socket=unix:///run/docker.sock
docker_local() { docker --host "$docker_socket" "$@"; }
driver_version() { nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u; }
installed_version() {
    dpkg-query -W -f='${db:Status-Status} ${Version}\n' "$1" 2>/dev/null |
        awk '$1 == "installed" { print $2 }' || true
}

exec 9>/run/lock/navrl-docker-setup.lock
flock -n 9 || die 'Another setup process is already running.'
. /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 && $(dpkg --print-architecture) == amd64 ]] ||
    die 'This runbook targets Ubuntu 24.04 amd64.'
[[ "$(driver_version)" == "$expected_driver" ]] || die "Expected NVIDIA driver $expected_driver."
[[ -f "$source_archive" && ! -L "$source_archive" ]] || die "Expected regular archive at $source_archive."
guest_groups="$(id -nG rpl_guest)"
if awk '{for (i = 1; i <= NF; i++) if ($i == "docker") found=1} END {exit !found}' <<< "$guest_groups"; then
    die 'rpl_guest already has docker-group membership. Review daemon access first.'
fi
for package in docker.io podman-docker containerd runc; do
    [[ -z "$(installed_version "$package")" ]] || die "Conflicting installed package: $package. Review manually."
done
for tool in curl gpg python3 file tar findmnt sha256sum systemctl apt-get; do
    command -v "$tool" >/dev/null || die "Required command missing: $tool."
done

home_target="$(findmnt -nr -T /home -o TARGET)"
home_fstype="$(findmnt -nr -T /home -o FSTYPE)"
home_device="$(findmnt -nr -T /home -o MAJ:MIN)"
root_device="$(findmnt -nr -T / -o MAJ:MIN)"
[[ "$home_target" == /home && "$home_fstype" == ext4 &&
   "$home_device" =~ ^[0-9]+:[0-9]+$ && "$root_device" =~ ^[0-9]+:[0-9]+$ &&
   "$home_device" != "$root_device" ]] ||
    die 'Expected a separate ext4 filesystem at /home.'
log 'Preflight and disk capacity'
df -h / /home
root_free="$(df -B1 --output=avail / | tail -1)"
(( root_free >= 4 * gib )) || die 'Reserve at least 4 GiB on / for packages and system metadata.'
archive_bytes="$(stat -c %s "$source_archive")"
[[ "$archive_bytes" -gt 0 ]] || die 'The source archive is empty.'
if [[ -e "$store" || -L "$store" ]]; then
    [[ -d "$store" && ! -L "$store" && $(stat -c '%u:%g' "$store") == 0:0 &&
       -z "$(find "$store" -maxdepth 0 -perm /022 -print)" ]] ||
        die "Review ownership and permissions on $store."
fi
for dir in docker containerd archives apt-cache; do
    dest="$store/$dir"
    if [[ -e "$dest" || -L "$dest" ]]; then
        [[ -d "$dest" && ! -L "$dest" && $(stat -c '%u:%g' "$dest") == 0:0 &&
           -z "$(find "$dest" -maxdepth 0 -perm /022 -print)" ]] ||
            die "Review ownership and permissions on $dest."
    fi
done
[[ ! -L "$archive" ]] || die 'The staged archive must not be a symlink.'
[[ ! -e "$archive" || ( -f "$archive" && $(stat -c '%u:%g:%a' "$archive") == 0:0:600 ) ]] ||
    die 'Review ownership and mode of the existing staged archive.'

backup_dir=""
work="$(mktemp -d /tmp/navrl-docker-admin.XXXXXXXX)"
staged_tmp=""
cleanup() {
    if [[ -n "$staged_tmp" ]]; then rm -f -- "$staged_tmp"; fi
    rm -rf -- "$work"
}
trap cleanup EXIT
mkdir "$work/docker-client"
export DOCKER_CONFIG="$work/docker-client"
backup() {
    [[ ! -e "$1" ]] || {
        if [[ -z "$backup_dir" ]]; then
            backup_dir="$(mktemp -d "$store/backups.XXXXXXXX")"
            printf 'Configuration backups: %s\n' "$backup_dir"
        fi
        cp -a --parents -- "$1" "$backup_dir/"
    }
}
put_config() {
    local input="$1" target="$2" mode="$3"
    [[ ! -L "$target" ]] || die "Review symlinked config: $target."
    if [[ -f "$target" ]] && cmp -s "$input" "$target"; then return; fi
    backup "$target"
    install -m "$mode" "$input" "$target"
}

verify_mount() {
    local tool="$1" target="/var/lib/$1"
    [[ "$(findmnt -nr -M "$target" -o FSROOT)" == "/navrl-container-storage/$tool" &&
       "$(findmnt -nr -M "$target" -o MAJ:MIN)" == "$home_device" ]]
}
log 'Inspect archive and calculate SHA-256'
file -- "$source_archive"
received="$(sha256sum -- "$source_archive")"
received="${received%% *}"
printf 'Received SHA-256: %s\n' "$received"
if [[ -n "$sender_hash" ]]; then
    [[ "$received" == "$sender_hash" ]] || die 'Sender SHA-256 does not match.'
    echo 'Sender SHA-256 matches.'
else
    echo 'No sender SHA-256 supplied. Only the received bytes are identified.'
fi

# Check staging space before copying. Check the separate import allowance below.
if [[ ! -e "$archive" ]]; then
    home_free="$(df -B1 --output=avail /home | tail -1)"
    (( home_free >= archive_bytes + 4 * gib )) || die 'Insufficient /home space to stage the archive.'
fi
install -d -m 0711 "$store"
install -d -m 0700 "$store/docker" "$store/containerd" "$store/archives"
install -d -m 0755 "$store/apt-cache"
if [[ ! -e "$archive" ]]; then
    staged_tmp="$(mktemp "$store/archives/.navrl-image.XXXXXXXX")"
    cp --reflink=auto -- "$source_archive" "$staged_tmp"
    printf '%s  %s\n' "$received" "$staged_tmp" | sha256sum --check -
    mv -T -- "$staged_tmp" "$archive"
    staged_tmp=""
fi
printf '%s  %s\n' "$received" "$archive" | sha256sum --check -
tar --extract --to-stdout --occurrence=1 --file "$archive" manifest.json > "$work/image-manifest.json"
python3 -m json.tool "$work/image-manifest.json"
image_config="$(python3 - "$work/image-manifest.json" "$tag" <<'PY'
import json
import re
import sys

with open(sys.argv[1]) as manifest:
    entries = json.load(manifest)
if len(entries) != 1 or entries[0].get("RepoTags") != [sys.argv[2]]:
    sys.exit("Expected a Docker save archive containing only the original tagged image.")
config = entries[0]["Config"]
if not re.fullmatch(r"(?:\./)?(?:[a-f0-9]{64}\.json|blobs/sha256/[a-f0-9]{64})", config):
    sys.exit("Unexpected image config path in the manifest.")
print(config)
PY
)"
config_digest="$(tar --extract --to-stdout --occurrence=1 --file "$archive" -- "$image_config" | sha256sum)"
expected_config="sha256:${config_digest%% *}"
printf 'Expected image config digest: %s\n' "$expected_config"

# Check existing daemon configs before an APT post-install hook can start them.
python3 - <<'PY_CONFIG'
import json
from pathlib import Path
import tomllib

docker = Path("/etc/docker/daemon.json")
containerd = Path("/etc/containerd/config.toml")
for path in (docker, containerd):
    if path.is_symlink():
        raise SystemExit(f"Review symlinked daemon configuration: {path}")
if docker.exists() and json.loads(docker.read_text()).get("data-root", "/var/lib/docker") != "/var/lib/docker":
    raise SystemExit("Existing Docker configuration uses a different data-root.")
if containerd.exists():
    config = tomllib.loads(containerd.read_text())
    if config.get("root", "/var/lib/containerd") != "/var/lib/containerd" or config.get("imports"):
        raise SystemExit("Review the existing containerd root or imported configuration.")
PY_CONFIG
for tool in docker containerd; do
    launch="$(systemctl show "$tool.service" -p ExecStart --value)"
    if [[ "$launch" =~ --(data-root|root|config(-file)?)([=[:space:]]|$) ]]; then
        die "Review the custom $tool service arguments before installing."
    fi
done

log 'Configure persistent Docker and containerd storage on /home'
[[ ! -L /etc/fstab ]] || die 'Review the symlinked /etc/fstab.'
cp /etc/fstab "$work/fstab"
for tool in docker containerd; do
    target="/var/lib/$tool"
    [[ ! -L "$target" ]] || die "Review symlinked storage path $target."
    entry="$store/$tool $target none bind,x-systemd.requires-mounts-for=/home 0 0"
    existing="$(awk -v path="$target" '
        $1 !~ /^#/ && $2 == path {
            $1 = $1
            print
        }
    ' /etc/fstab)"
    [[ -z "$existing" || "$existing" == "$entry" ]] || die "Review existing fstab entry for $target."
    if findmnt -M "$target" >/dev/null; then
        verify_mount "$tool" || die "Unexpected mounted storage at $target."
    else
        [[ ! -d "$target" || -z "$(find "$target" -mindepth 1 -maxdepth 1 -print -quit)" ]] ||
            die "Existing data at $target requires a separate migration."
    fi
    if [[ -z "$existing" ]]; then printf '\n%s\n' "$entry" >> "$work/fstab"; fi
done
mkdir -p /var/lib/docker /var/lib/containerd
findmnt --verify --tab-file "$work/fstab"
put_config "$work/fstab" /etc/fstab 0644
install -d -m 0755 /etc/systemd/system/{docker,containerd}.service.d
printf '[Unit]\nRequiresMountsFor=/var/lib/docker /var/lib/containerd\n' > "$work/docker-storage"
printf '[Unit]\nRequiresMountsFor=/var/lib/containerd\n' > "$work/containerd-storage"
put_config "$work/docker-storage" /etc/systemd/system/docker.service.d/20-navrl-storage.conf 0644
put_config "$work/containerd-storage" /etc/systemd/system/containerd.service.d/20-navrl-storage.conf 0644
systemctl daemon-reload
for tool in docker containerd; do
    if ! verify_mount "$tool"; then mount "/var/lib/$tool"; fi
    verify_mount "$tool" || die "Storage verification failed for $tool."
    findmnt -M "/var/lib/$tool" -o TARGET,SOURCE,FSROOT,FSTYPE
done

log 'Install Docker and NVIDIA Container Toolkit from signed repositories'
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o "$work/docker.asc"
put_config "$work/docker.asc" /etc/apt/keyrings/docker.asc 0644
cat > "$work/docker.sources" <<'DOCKER_APT'
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: noble
Components: stable
Architectures: amd64
Signed-By: /etc/apt/keyrings/docker.asc
DOCKER_APT
put_config "$work/docker.sources" /etc/apt/sources.list.d/docker.sources 0644
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
    gpg --batch --dearmor > "$work/nvidia-toolkit.gpg"
put_config "$work/nvidia-toolkit.gpg" /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg 0644
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
    sed -E 's#^[[:blank:]]*deb[[:blank:]]+https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' > "$work/nvidia-toolkit.list"
put_config "$work/nvidia-toolkit.list" /etc/apt/sources.list.d/nvidia-container-toolkit.list 0644
apt-get update
candidate() { apt-cache policy "$1" | awk '/Candidate:/ && !found {print $2; found=1}'; }
docker_version="$(installed_version docker-ce)"
docker_version="${docker_version:-$(candidate docker-ce)}"
toolkit_version="$(installed_version nvidia-container-toolkit)"
toolkit_version="${toolkit_version:-$(candidate nvidia-container-toolkit)}"
[[ -n "$docker_version" && "$docker_version" != '(none)' &&
   -n "$toolkit_version" && "$toolkit_version" != '(none)' ]] || die 'No supported package candidates found.'
packages=("docker-ce=$docker_version" "docker-ce-cli=$docker_version" containerd.io
          docker-buildx-plugin docker-compose-plugin
          "nvidia-container-toolkit=$toolkit_version" "nvidia-container-toolkit-base=$toolkit_version"
          "libnvidia-container-tools=$toolkit_version" "libnvidia-container1=$toolkit_version")
apt_get=(apt-get -o "Dir::Cache::archives=$store/apt-cache" --no-remove --no-install-recommends)
"${apt_get[@]}" -s install "${packages[@]}" > "$work/apt-simulation"
cat "$work/apt-simulation"
if awk '
    $1 == "Remv" || ($1 == "Inst" && $3 ~ /^\[/) { bad=1 }
    $1 == "Inst" && $2 ~ /^(nvidia-|libnvidia-|linux-|cuda-|libcuda)/ &&
        $2 !~ /^(nvidia-container-toolkit(-base)?|libnvidia-container-tools|libnvidia-container1)(:[^ ]+)?$/ { bad=1 }
    END { exit !bad }
' "$work/apt-simulation"; then
    die 'APT proposed a removal, upgrade, or driver/kernel/CUDA package change. Review the transaction.'
fi
"${apt_get[@]}" install "${packages[@]}"
[[ "$(driver_version)" == "$expected_driver" ]] || die 'Host driver version changed unexpectedly.'

log 'Configure NVIDIA runtime and verify services and mounts'
install -d -m 0755 /etc/docker
[[ ! -L /etc/docker/daemon.json ]] || die 'Review symlinked Docker daemon configuration.'
if [[ -f /etc/docker/daemon.json ]]; then
    cp /etc/docker/daemon.json "$work/daemon.json"
else
    printf '{}\n' > "$work/daemon.json"
fi
nvidia-ctk runtime configure --runtime=docker --config="$work/daemon.json"
dockerd --validate --config-file="$work/daemon.json"
docker_config_changed=0
if ! cmp -s "$work/daemon.json" /etc/docker/daemon.json; then
    put_config "$work/daemon.json" /etc/docker/daemon.json 0644
    docker_config_changed=1
fi
systemctl enable --now containerd.service docker.service
if (( docker_config_changed )); then systemctl restart docker.service; fi
systemctl is-active containerd.service docker.service
docker_local version --format 'Docker Engine {{.Server.Version}}'
nvidia-ctk --version
docker_local info --format 'root={{.DockerRootDir}} driver={{.Driver}} driverStatus={{json .DriverStatus}}'
[[ "$(docker_local info --format '{{.DockerRootDir}}')" == /var/lib/docker ]] || die 'Unexpected Docker data-root.'
systemctl show docker.service containerd.service -p ExecStart -p RequiresMountsFor
containerd config dump > "$work/containerd-effective.toml"
python3 - "$work/containerd-effective.toml" <<'PY'
import sys
import tomllib

with open(sys.argv[1], "rb") as config:
    if tomllib.load(config).get("root") != "/var/lib/containerd":
        sys.exit("Unexpected containerd storage root.")
PY
if ! verify_mount docker || ! verify_mount containerd; then
    die 'Storage changed during installation.'
fi
df -h / /home /var/lib/docker /var/lib/containerd
log 'Verify NVIDIA GPU passthrough with unchanged host driver'
gpu_output="$(docker_local run --rm --runtime=nvidia --gpus all ubuntu:24.04 \
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
printf '%s\n' "$gpu_output"
awk -F ',' -v driver="$expected_driver" '
    { gsub(/^[[:space:]]+|[[:space:]]+$/, "", $NF) }
    $NF == driver && $1 ~ /RTX 5070 Ti/ {found=1}
    END {exit !found}
' <<< "$gpu_output" ||
    die 'The passthrough check did not report the expected GPU and driver.'

# Docker's containerd store can report a manifest or index as the image ID.
# Verify the linux/amd64 image config through that descriptor on this backend.
verify_image_config() {
    local image_id="$1"
    [[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]] || return 1
    if [[ "$image_id" == "$expected_config" ]]; then return 0; fi
    python3 - "$image_id" "$expected_config" <<'PY_IMAGE'
import json
import re
import subprocess
import sys

image_id, expected = sys.argv[1:]
pending = [image_id]
seen = set()
while pending:
    digest = pending.pop()
    if digest in seen or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        continue
    seen.add(digest)
    raw = subprocess.check_output([
        "ctr", "--address", "/run/containerd/containerd.sock",
        "--namespace", "moby", "content", "get", digest,
    ])
    descriptor = json.loads(raw)
    if descriptor.get("config", {}).get("digest") == expected:
        sys.exit(0)
    for manifest in descriptor.get("manifests", []):
        platform = manifest.get("platform", {})
        if platform.get("os", "linux") == "linux" and platform.get("architecture", "amd64") == "amd64":
            pending.append(manifest.get("digest", ""))
sys.exit("Loaded image does not reference the archive config digest.")
PY_IMAGE
}

log 'Import the original image'
image_id="$(docker_local image inspect --format '{{.Id}}' "$tag" 2>/dev/null || true)"
if [[ -n "$image_id" ]]; then
    verify_image_config "$image_id" || die "The existing tag points to $image_id, which could not be verified against the archive. Review before importing."
    echo 'The expected image is already imported.'
else
    home_free="$(df -B1 --output=avail /home | tail -1)"
    # Budget for the expanded image, retained blobs, and initial caches/headroom.
    (( home_free >= 3 * archive_bytes + 30 * gib )) || die 'Insufficient remaining /home headroom for import.'
    docker_local load -i "$archive"
    image_id="$(docker_local image inspect --format '{{.Id}}' "$tag")"
    verify_image_config "$image_id" || die 'Imported image config does not match the archive.'
fi
docker_local image inspect --format 'id={{.Id}} expanded={{.Size}} platform={{.Os}}/{{.Architecture}}' "$tag"
[[ "$(driver_version)" == "$expected_driver" ]] || die 'Host driver version changed unexpectedly.'
df -h / /home
log 'Setup and image import completed'
printf 'Image: %s\nImage config: %s\nArchive SHA-256: %s\nDriver: %s\n' \
    "$image_id" "$expected_config" "$received" "$expected_driver"
echo 'Standalone Kit and benchmark smoke tests have not been run.'
