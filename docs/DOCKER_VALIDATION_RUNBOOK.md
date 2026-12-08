# Validate the original Isaac Sim Docker image

The group's Docker image is the recommended headless benchmark runtime. The final administrator flight smoke suite passed on the RTX 5070 Ti with driver `580.196.07-open` and actuator revision `6b761c7`. GUI, self-service from `rpl_guest`, and a benchmark run on the RTX 5060 Ti are pending. Use the original `isaac-sim-5.1-omnidrones:gui-navrl` image from the compatibility handoff at commit `19e7ced14c19c36df35328b1fb3cf465e56668b6`.

## Administrator setup script

Review [`scripts/setup_docker_admin.sh`](../scripts/setup_docker_admin.sh) and run it from a local administrator terminal. It automates the storage, installation, GPU passthrough, archive validation, and image import steps below. The script prints the received archive's SHA-256, and `--sha256` accepts a digest supplied independently by the sender. Rerun the same command to resume after a failure. The script reuses verified mounts and an existing staged archive, backs up changed configuration, and skips import if the image tag already points to the correct image. It stops on conflicting storage or package configurations and leaves standalone Kit and benchmark tests for the next validation step.

```bash
set -o pipefail
sudo bash scripts/setup_docker_admin.sh 2>&1 | tee "$HOME/navrl-docker-setup.log"
```

## Prerequisites and ownership

- A named administrator installs Docker Engine and NVIDIA Container Toolkit and runs the test containers. Keep the Docker socket with the administrator. Membership in the `docker` group effectively grants root access. Keep `rpl_guest` out of that group and use `rpl_shared` only for file access. The container runs as its own `isaac-sim` user.
- The RTX 5070 Ti currently reports driver `615.71.09`. Keep it unchanged through the initial tests. NVIDIA Container Toolkit passes the host driver into Docker. A host CUDA toolkit is unnecessary for these tests.
- Obtain the original image archive, its SHA-256, and ideally the original image ID and a known-good Kit log from the group member. Obtain their exact Isaac Lab checkout or confirm `37ddf626871758333d6ed89cf64ad702aef127d0` and any local changes needed by editable installs. Keep the official base image separate. Review and accept the NVIDIA terms before testing.
- The root filesystem has about 9.1 GiB available. The separate ext4 filesystem mounted at `/home` has about 141 GiB. Configure both Docker and containerd storage below before installing the Engine or importing the image.
- Network access is needed for the package repositories and the GPU passthrough test image. Kit may also need access to the handoff's asset endpoint. The GUI test requires an authorized local X11 session and its Xauthority file.

[Docker daemon permissions](https://docs.docker.com/engine/install/linux-postinstall/) · [Docker storage locations](https://docs.docker.com/engine/daemon/#daemon-data-directory) · [Handoff image transfer and launch](https://github.com/yujuan0215/NavRL/blob/19e7ced14c19c36df35328b1fb3cf465e56668b6/HANDOFF_UBUNTU24_ISAACSIM51.md#L89-L155)

## Put Docker and containerd storage on /home

The Docker repository is not configured on this workstation yet, so apt has no Docker CE candidate locally. The install block below reports and selects the official Noble candidate after adding the repository. Current fresh Docker Engine 29+ installs default to containerd's image store. Docker daemon data lives under `/var/lib/docker`, and compressed image blobs and extracted snapshots live under `/var/lib/containerd`. A classic image store uses Docker's data-root for its image layers. Bind-mount both default roots onto dedicated locations on the ext4 `/home` filesystem. This preserves standard service paths and covers either backend.

### Space budget

Ask the sender for the archive byte count and `docker image inspect --format '{{.Size}}' isaac-sim-5.1-omnidrones:gui-navrl`. Keep the transferred archive on `/home` and load it directly, without extracting a second copy. Use the expanded image size as a starting estimate for unpacked layers. With the containerd image store, also budget for retained compressed blobs and transient import space. The following are planning allowances until the original image is measured.

| Item | Allowance |
| --- | --- |
| Exported archive | Actual archive size, measured with `stat -c %s` |
| Imported image | Expanded image size plus retained blob size. If the blob size is unknown, budget up to another expanded-image-size allowance |
| Writable layers and logs | 5–10 GiB for the bounded validation |
| Kit, shader and asset caches | 10–25 GiB initially. Cached assets can grow with later runs |
| Import and free-space reserve | At least 15 GiB beyond those allowances |

For example, a 20 GiB archive and a 30 GiB expanded image give a conservative **110–130 GiB** initial budget when reserving another 30 GiB for blobs. These are examples, not measurements of the group's image. A later rootless daemon will have **its own image store**. Budget another imported copy before retaining both. Cap or clean up approved cache directories as part of deployment, and recalculate before adding more images or users.

### Fresh-host storage commands

Use this block **before installing Docker Engine**. It assumes both default storage paths are empty and have no existing mounts or custom service configuration. If either contains data or already has a mount, stop and plan a migration. Mounting over existing data would hide it. The backing directories below are root-owned and outside the shared user's workspace.

```bash
sudo bash <<'ROOT_STORAGE'
set -euo pipefail
store=/home/navrl-container-storage
[[ "$(findmnt -n -o TARGET -T /home)" == /home ]]
for tool in docker containerd; do
    target="/var/lib/$tool"
    if findmnt -M "$target" >/dev/null || awk -v path="$target" '
        $1 !~ /^#/ && $2 == path { found=1 }
        END { exit !found }
    ' /etc/fstab; then
        echo "Existing mount configuration at $target; stop and inspect." >&2
        exit 1
    fi
    if [[ -d "$target" && -n "$(find "$target" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "Existing data at $target; stop and plan a migration." >&2
        exit 1
    fi
done

install -d -o root -g root -m 0700 "$store" "$store/docker" "$store/containerd" "$store/archives"
install -d -m 0755 /var/lib/docker /var/lib/containerd
cp -a /etc/fstab "/etc/fstab.pre-navrl-docker.$(date +%Y%m%d-%H%M%S)"
printf '\n# NavRL container storage on /home\n%s\n%s\n' \
    "$store/docker /var/lib/docker none bind,x-systemd.requires-mounts-for=/home 0 0" \
    "$store/containerd /var/lib/containerd none bind,x-systemd.requires-mounts-for=/home 0 0" >> /etc/fstab
findmnt --verify
install -d -m 0755 /etc/systemd/system/{docker,containerd}.service.d
printf '[Unit]\nRequiresMountsFor=/var/lib/docker /var/lib/containerd\n' \
    > /etc/systemd/system/docker.service.d/20-navrl-storage.conf
printf '[Unit]\nRequiresMountsFor=/var/lib/containerd\n' \
    > /etc/systemd/system/containerd.service.d/20-navrl-storage.conf
systemctl daemon-reload
mount /var/lib/docker
mount /var/lib/containerd
findmnt -M /var/lib/docker -o TARGET,SOURCE,FSROOT,FSTYPE
findmnt -M /var/lib/containerd -o TARGET,SOURCE,FSROOT,FSTYPE
ROOT_STORAGE
```

These are persistent bind mounts. The service dependencies require the mounts before either daemon can write to its default storage directory. Store the incoming archive in the administrator-owned `/home/navrl-container-storage/archives`, or in another approved directory on the same filesystem. A named administrator can use `sudo` to inspect or read the root-owned archive directory.

[Docker daemon storage](https://docs.docker.com/engine/daemon/#daemon-data-directory) · [Containerd image store and disk usage](https://docs.docker.com/engine/storage/containerd/#disk-space-usage)

## Administrator commands for Ubuntu 24.04

Run the installation blocks from an administrator account. First check for an existing Engine or conflicting distribution packages. If any are present, review their workloads and the official migration instructions before installing a second package set. The commands below are for a fresh Engine installation.

```bash
dpkg-query -W docker.io docker-ce docker-ce-cli podman-docker containerd containerd.io runc 2>/dev/null || true
nvidia-smi --query-gpu=name,driver_version --format=csv
df -h /var/lib /home
sudo apt-get update
sudo apt-get install ca-certificates curl gnupg
sudo install -d -m 0755 /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF_APT
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: noble
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF_APT
sudo apt-get update
apt-cache policy docker-ce docker-ce-cli containerd.io
DOCKER_CE_VERSION="$(apt-cache policy docker-ce | awk '/Candidate:/ {print $2; exit}')"
[[ -n "$DOCKER_CE_VERSION" && "$DOCKER_CE_VERSION" != '(none)' ]] || exit 1
sudo apt-get install "docker-ce=$DOCKER_CE_VERSION" "docker-ce-cli=$DOCKER_CE_VERSION" \
  containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
```

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
sudo chmod a+r /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
sudo apt-get update
NCT_VERSION=1.20.2-1
apt-cache policy nvidia-container-toolkit
sudo apt-get install \
  "nvidia-container-toolkit=$NCT_VERSION" "nvidia-container-toolkit-base=$NCT_VERSION" \
  "libnvidia-container-tools=$NCT_VERSION" "libnvidia-container1=$NCT_VERSION"
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker version
nvidia-ctk --version
sudo docker run --rm --runtime=nvidia --gpus all ubuntu:24.04 \
  nvidia-smi --query-gpu=name,driver_version --format=csv
```

The toolkit version above is from NVIDIA's installation guide. If it is unavailable, select a single stable version available for all four packages and record it. `nvidia-ctk` updates `/etc/docker/daemon.json`, and the restart affects existing Docker workloads. Review the apt transaction for graphics driver changes before confirming. The passthrough check should show the host's unchanged R615 driver.

[Docker Engine installation](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA Container Toolkit installation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) · [GPU passthrough check](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)

### Verify actual storage before loading the image

Run after both services are active. The preflight stops if the active Engine uses a different Docker root or if either default directory is missing its expected mount. The Engine's `DriverStatus` identifies the backend. With the containerd image store it should include `io.containerd.snapshotter.v1`, and the active containerd service should use root `/var/lib/containerd`. If the service has custom arguments or a config path, inspect that effective configuration before proceeding.

```bash
sudo docker version --format '{{.Server.Version}}'
sudo docker info --format 'root={{.DockerRootDir}} driver={{.Driver}} driverStatus={{json .DriverStatus}}'
sudo systemctl show docker.service containerd.service -p ExecStart -p RequiresMountsFor
sudo containerd config dump | sed -n '1,14p'
[[ "$(sudo docker info --format '{{.DockerRootDir}}')" == /var/lib/docker ]] || exit 1
[[ "$(findmnt -n -M /var/lib/docker -o FSROOT)" == /navrl-container-storage/docker ]] || exit 1
[[ "$(findmnt -n -M /var/lib/containerd -o FSROOT)" == /navrl-container-storage/containerd ]] || exit 1
HOME_DEVICE="$(findmnt -n -T /home -o MAJ:MIN)"
for target in /var/lib/docker /var/lib/containerd; do
  [[ "$(findmnt -n -M "$target" -o MAJ:MIN)" == "$HOME_DEVICE" ]] || exit 1
done
findmnt -M /var/lib/docker -o TARGET,SOURCE,FSROOT,FSTYPE
findmnt -M /var/lib/containerd -o TARGET,SOURCE,FSROOT,FSTYPE
df -h /var/lib/docker /var/lib/containerd /home /var/lib
```

Both mount rows must use the same source filesystem as `findmnt -T /home`, with the two distinct backing directories shown above. Check the remaining capacity against the budget before import.

## Test 1. Standalone Kit inside the original image

The transferred file is at `~rpl_guest/isaac-sim-5.1-omnidrones-gui-navrl.tar` and is readable only by `rpl_guest` and root. No checksum file accompanied it. Run this first from an SSH login as `rpl_guest`. The commands only read the archive.

```bash
set -o pipefail
ARCHIVE=~rpl_guest/isaac-sim-5.1-omnidrones-gui-navrl.tar
stat -c '%s bytes %A %U %n' "$ARCHIVE"
file "$ARCHIVE"
tar --extract --to-stdout --occurrence=1 --file "$ARCHIVE" manifest.json |
  python3 -m json.tool
sha256sum "$ARCHIVE"
```

Check that the Docker save manifest includes `isaac-sim-5.1-omnidrones:gui-navrl`. Ask the sender to run `sha256sum isaac-sim-5.1-omnidrones-gui-navrl.tar` on their original archive and send the 64-character digest. Compare hashes before importing. A receiver-side hash alone records which bytes arrived.

After the storage and GPU passthrough preflight passes, run this in an administrator Bash session. The staging copy takes another 8.58 GiB for this archive. Check that the approved space budget still fits. The copy gives the administrator a fixed, root-owned input for checksum verification and Docker import while preserving the transferred original. Inspect any existing image with the same tag before loading.

```bash
SOURCE_ARCHIVE=~rpl_guest/isaac-sim-5.1-omnidrones-gui-navrl.tar
IMPORT_ARCHIVE=/home/navrl-container-storage/archives/isaac-sim-5.1-omnidrones-gui-navrl.tar
[[ "$(sudo docker info --format '{{.DockerRootDir}}')" == /var/lib/docker ]] || exit 1
HOME_DEVICE="$(findmnt -n -T /home -o MAJ:MIN)"
for store in docker containerd; do
  [[ "$(findmnt -n -M "/var/lib/$store" -o MAJ:MIN)" == "$HOME_DEVICE" ]] || exit 1
  [[ "$(findmnt -n -M "/var/lib/$store" -o FSROOT)" == "/navrl-container-storage/$store" ]] || exit 1
done
df -h /home /var/lib/docker /var/lib/containerd
read -r -p 'SHA-256 from the sender: ' EXPECTED_SHA256
[[ "$EXPECTED_SHA256" =~ ^[0-9a-fA-F]{64}$ ]] || exit 1
if ! sudo test -e "$IMPORT_ARCHIVE"; then
  sudo install -m 0600 -o root -g root "$SOURCE_ARCHIVE" "$IMPORT_ARCHIVE" || exit 1
fi
printf '%s  %s\n' "$EXPECTED_SHA256" "$IMPORT_ARCHIVE" | sudo sha256sum --check - || exit 1
sudo docker load -i "$IMPORT_ARCHIVE" || exit 1
IMAGE_ID="$(sudo docker image inspect --format '{{.Id}}' isaac-sim-5.1-omnidrones:gui-navrl)" || exit 1
printf '%s\n' "$IMAGE_ID"
sudo docker image inspect --format 'expanded={{.Size}} platform={{.Os}}/{{.Architecture}}' "$IMAGE_ID"
df -h /home
```

Run the following as the administrator from Bash. Use new output directories for each machine or attempt. This standalone pass has no project, checkpoint or Isaac Lab mounts. Enter `y` for `ACCEPT_EULA` only after reviewing and accepting the license. The container is disposable, and the captured log is outside the existing project and results.

```bash
set -o pipefail
read -r -p 'Set ACCEPT_EULA=y after accepting the NVIDIA terms: ' ACCEPT_EULA
[[ "$ACCEPT_EULA" == y ]] || exit 1
RUN="$(sudo mktemp -d "$(dirname "$PWD")/kit-docker-test.XXXXXXXX")" || exit 1
sudo chown "$(id -u):rpl_shared" "$RUN" || exit 1
chmod 0750 "$RUN" || exit 1
COMMON=(
  --rm --pull=never --runtime=nvidia --gpus all --user isaac-sim
  --group-add "$(getent group rpl_shared | cut -d: -f3)"
  --network host --shm-size=64m
  -e "ACCEPT_EULA=$ACCEPT_EULA"
  -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all
  -e VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
  -e OMNI_SERVER=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1
  -e MIN_DRIVER_VERSION=570.169
)
sudo docker run "${COMMON[@]}" -i --entrypoint /isaac-sim/python.sh "$IMAGE_ID" -u - \
  2>&1 <<'PY' | tee "$RUN/standalone-headless.log"
from isaacsim import SimulationApp

print("KIT_START", flush=True)
app = SimulationApp({"headless": True, "anti_aliasing": 1, "width": 960,
                     "height": 720, "fast_shutdown": False})
try:
    print("KIT_INITIALIZED", flush=True)
    for _ in range(10):
        app.update()
    print("KIT_UPDATES_DONE", flush=True)
finally:
    print("KIT_CLOSING", flush=True)
    app.close()
print("KIT_CLOSED", flush=True)
PY
STATUS=$?
printf 'standalone exit=%s\n' "$STATUS"
test "$STATUS" -eq 0 && grep -Fx KIT_CLOSED "$RUN/standalone-headless.log"
```

Require all markers and exit 0. Save the full Kit output and identify its build, GPU and driver. If it fails, run the same image ID and command on the original R580 host and compare where progress stops. A clean passthrough check alone leaves graphics initialization untested. Avoid moving on to benchmark code before this test passes.

For the R580 comparison after reboot, use the [administrator validation script](../scripts/validate_docker_kit_admin.sh). It keeps the same headless Kit payload and flags, verifies cached Docker GPU passthrough and original image identity, and writes both the process exit code and marker checks to `status.txt`. It does not pull, reload, or rebuild either image. Run it from the repository root in an authenticated terminal:

```bash
sudo bash scripts/validate_docker_kit_admin.sh
```

## Test 2. Benchmark smoke inside the same image

Use the implemented [bounded validation suite](#bounded-r580-validation-suite). It stages a reviewed copy of the current source, mounts it read-only at `/workspace/NavRL`, and mounts the pinned Lab checkout read-only at `/workspace/IsaacLab`. Only the PPO cases mount a checkpoint. Each run writes to a fresh output directory outside Git.

The launcher uses `NAVRL_PYTHON=/isaac-sim/python.sh` to obtain Kit's library and extension paths. It stages the OmniDrones overlay and prepends it to the inherited `PYTHONPATH`. The runner reads Isaac Sim distribution metadata when available and falls back to the Kit version in the original image.

For an administrator-operated GUI test, reuse the suite's image ID, Lab source registration, source and output mounts, compatibility overlay, Kit Python launcher, and bounded cleanup logic.

For GUI, run from the authorized X11 session. Prepare a dedicated, readable Xauthority file containing only the session authorization needed for the test, without widening access to the live authority file. Add the following arguments before the image ID and use `--gui --output-dir /outputs/gui-smoke` in place of the headless arguments. The handoff uses `:1`; use the actual authorized display on this workstation.

```bash
-e "DISPLAY=$DISPLAY" -e XAUTHORITY=/tmp/.Xauthority \
--mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly \
--mount "type=bind,src=$TEST_XAUTHORITY,dst=/tmp/.Xauthority,readonly"
```

### Bounded R580 validation suite

The R580 functional Kit gate and the successful suite run are recorded in the [verification report](VERIFICATION_REPORT.md). The administrator can repeat Isaac Lab validation and all five benchmark smokes without installing packages into the image:

```bash
sudo bash scripts/validate_docker_benchmark_admin.sh
```

The script uses the existing pinned Isaac Lab checkout by default. An alternate checkout path must point to the same Git revision. It registers all six pinned source packages for Kit Python ahead of inherited import paths and logs relevant path files and editable-install metadata. This covers the source packages that Step 4 of the handoff registers, while keeping the image's existing runtime dependencies. The source and optional PPO checkpoint are read-only mounts. The script makes a fresh output directory, validates the saved config and JSON artifacts for each case, and records workload completion independently from process exit. It uses the supported 5.1 fast shutdown option explicitly. Actual container exit and valid outputs are both required for a smoke pass. The standard launcher accepts the recorded R580 driver versions `580.178.04` and `580.196.07`. For the final flight evidence, including pose and motor telemetry, see the [corrected shared benchmark run](VERIFICATION_REPORT.md#corrected-shared-benchmark-gpu-flight-smokes-2026-12-07). The administrator scripts use setgid directories and default ACLs to give `rpl_shared` read access to logs and read/write access to container output mounts. Both `zoetsou` and `rpl_guest` use this group for artifact access. The scripts require `setfacl` from Ubuntu’s `acl` package.

The standalone administrator script defaults to `--graceful` and accepts `--fast` as a separate test. Both validation scripts name each container uniquely and set deadlines. On timeout they log the container state and thread wait channels before cleaning up only the test container. A timeout remains a termination failure even if the functional markers are present. The graceful standalone command requires `KIT_CLOSED`. Fast shutdown can exit inside `close()`, so its standalone test requires completed updates, the closing marker, and exit 0. The post-close `KIT_PYTHON_ATEXIT` marker helps locate a continued graceful-shutdown hang.

## Shared-account GPU execution after validation

**Recommendation: pilot rootless Docker with NVIDIA CDI for headless jobs.** It lets `rpl_guest` use its own Docker daemon and load the same verified archive without accessing the administrator's rootful socket. Rootless jobs still run with the permissions of the shared Linux account. Everyone using `rpl_guest` shares that account's files, user Docker socket, and GPU access. Use separate Linux accounts if individual isolation or attribution becomes necessary. Publish a benchmark launcher that selects the verified image ID and controlled mounts for repeatable team runs. With a user-controlled daemon, that launcher is a reproducibility aid rather than an enforced image or argument policy.

For the later pilot, install the matching Docker CE rootless extras and Ubuntu's `uidmap` package. The account already has 65,536 subordinate UIDs and GIDs. The mapping helpers were missing from the current PATH, and Ubuntu's AppArmor restriction on unprivileged user namespaces is enabled. Use the packaged RootlessKit and Ubuntu's bundled profile. Keep the system-wide AppArmor restriction in place. Start the user daemon from an SSH login. Consider user-service lingering only if jobs must survive logout and the administrator approves it. Its default image storage under `~rpl_guest/.local/share/docker` already sits on the data partition. Keep it separate from the root-owned stores and account for the extra image copy.

Use NVIDIA Toolkit's managed CDI specification and Docker Engine's native CDI support. Verify the available names with `nvidia-ctk cdi list`, then try `docker --context rootless run --rm --device nvidia.com/gpu=all ubuntu:24.04 nvidia-smi` as `rpl_guest`. For this CDI test use the normal OCI runtime, without combining `--gpus` or the NVIDIA legacy hook with CDI. For the original image, test explicitly for hook interaction if the image carries `NVIDIA_VISIBLE_DEVICES`; disable legacy injection for the CDI run, without altering the image. Check device permissions, mapped container UID/GID, read-only source and writable output mounts, Vulkan discovery, and then repeat the standalone and headless benchmark checks. CUDA passthrough is only the first gate. Rootless Kit graphics support on these machines is unverified. This CDI route also avoids applying the Toolkit legacy rootless recipe's global `no-cgroups` setting to the host's working rootful setup.

**Fallback: an administrator-owned job service.** If rootless CDI cannot start Kit reliably, or the group needs enforced resource limits and a pinned image policy, use a narrow systemd-backed queue or scheduler. A user submits a benchmark job, and a service with a fixed launch specification starts it. The specification pins the verified image, entry point and GPU policy, limits resources and duration, and mounts only validated project inputs read-only and a fresh job output directory writable. It runs controller code as a non-root container user and passes no host credentials or Docker socket. Keep privileged service files and mount-path validation outside the shared writable workspace. A generic Docker proxy, a user-editable privileged wrapper, or access to the rootful socket would defeat that restriction. Keep GUI administrator-operated during the initial self-service pilot. Consider separately authorized display access only after headless runs pass.

[Docker rootless prerequisites](https://docs.docker.com/engine/security/rootless/#prerequisites) · [Ubuntu AppArmor guidance](https://docs.docker.com/engine/security/rootless/troubleshoot/#distribution-specific-hint) · [Docker native CDI](https://docs.docker.com/reference/cli/dockerd/#configure-cdi-devices) · [NVIDIA CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

## Acceptance and documentation

Record archive hash, image ID, Docker and Toolkit versions, host driver/GPU, exact command, Kit build, resolved module origins, and exit code. Require standalone initialization, ten updates and shutdown, then the existing short benchmark rollout and sensor/reset checks in headless and available GUI sessions. Run the same checks on the second machine before calling the environment verified across both. Keep the non-Ti RTX 5060 distinct from the historical RTX 5060 Ti.

After successful verification, update the environment setup and integration guides to recommend the verified Docker image and launcher, with the existing native runtime listed as experimental. A shared-account launch policy is a separate administrator decision. Until then, `rpl_guest` can prepare input files and read approved output files while the named administrator launches containers.
