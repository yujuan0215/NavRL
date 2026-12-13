# Verification report

## RTX 5070 Ti initial audit on R615

| Check | Result |
| --- | --- |
| Operating system | Ubuntu 24.04.4 LTS, x86-64 |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16,303 MiB, compute capability 12.0 |
| Driver | 615.71.09. CUDA Driver API reports 13.4 |
| PyTorch CUDA | Pending. The disposable wheel install timed out on cuDNN. A PyPI retry stalled and was stopped |
| CUDA kernel | Passed. An in-memory Driver API `sm_120` PTX kernel returned 42 |
| Display | `xdpyinfo` connected to X11 `:1` as the operator |
| System Python | 3.12.3. No usable Isaac Sim runtime found in the locations checked |
| Installer and dependency spec | Shell syntax and 164-package resolution passed. Clean shared-prefix install pending |
| Isaac Sim and Isaac Lab startup | Pending shared runtime provisioning |
| Hummingbird reset and sensor initialization | Pending shared runtime provisioning |
| Headless and GUI warehouse rollout | Pending shared runtime provisioning and an authorized GUI session |
| Historical PPO checkpoint | Strict load and synthetic canonical-adapter CPU inference passed. Simulator inference pending |
| Custom controller | CPU observation-to-action test passed. Simulator smoke pending |
| Runtime access as `rpl_guest` | Confirmed group memberships and workspace ownership. Execution from that login pending |
| RTX 5060 | Expected to share CUDA binaries. Simulator capacity and execution pending. Historical warehouse results were on RTX 5060 Ti |

## Commands executed

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
timeout 5 xdpyinfo
id rpl_guest
getent group rpl_shared
getfacl -p "$(dirname "$PWD")" "$PWD"
bash -n scripts/setup_benchmark_env.sh scripts/navrl_benchmark.sh
git diff --check
PYTHONPATH="/tmp/navrl-cpu-tests:$PWD/benchmark:$PWD" python3 -B benchmark/test_policy.py
PYTHONPATH="/tmp/navrl-cpu-tests:$PWD/benchmark:$PWD" python3 -B benchmark/test_protocol.py
bash scripts/navrl_benchmark.sh check
```

Seven CPU tests passed, covering ray shape and order, yaw rotation, full visibility, static and dynamic occlusion, partial visibility, transparency, FOV and range boundaries, a between-beam miss, legacy padding, speed limits, seeded motion replay, terminal precedence, and example-controller output. All added Python sources parsed. The default launcher check stopped before Python startup because the shared interpreter path does not exist.

## Initial shared runtime checklist

Run these in an SSH session as `rpl_guest`. The workspace parent is owned by that account. The repository ACL is distinct from the runtime directory permissions. No administrator change is needed for the owner to provision it. Install uv for the owning account and add it to PATH first.

```bash
WORKSPACE="$(dirname "$PWD")"
RUNTIME="$WORKSPACE/runtimes/navrl-isaac51"
install -d -m 2750 -g rpl_shared "$WORKSPACE/runtimes"
NAVRL_SHARED_GROUP=rpl_shared bash scripts/setup_benchmark_env.sh --workspace "$WORKSPACE" --runtime "$RUNTIME"
source "$RUNTIME/.venv/bin/activate"
id
namei -l "$RUNTIME/.venv/bin/python"
bash scripts/navrl_benchmark.sh check
bash scripts/navrl_benchmark.sh smoke --headless
bash scripts/navrl_benchmark.sh smoke --headless --method examples.benchmark_controller:create
bash scripts/navrl_benchmark.sh smoke --headless --checkpoint quick-demos/ckpts/navrl_checkpoint.pt --method ppo
bash scripts/navrl_benchmark.sh smoke --headless --method ppo --checkpoint quick-demos/ckpts/navrl_checkpoint.pt --override protocol=historical
bash scripts/navrl_benchmark.sh smoke --headless --override sensor.condition=transparent_dynamic
bash scripts/navrl_benchmark.sh smoke --gui
```

Run the GUI command from a display session accessible to the account. The final sample size and held-out seed banks remain group decisions. No training or full evaluation sweep was launched.

## Dependency resolution notes

The first metadata pass found that Warp 1.8.2 is bundled with Isaac Sim but has no published `warp-lang` wheel on the checked indexes. The installer pins the published 1.8.1 wheel for Isaac Lab's package dependency. The simulator may load its bundled extension at startup. The check command records the actual Warp version and import path. Isaac Sim kernel metadata also requires NumPy 1.26.0, which the installer pins.

The earlier container's TorchRL and TensorDict 0.10.0 pins conflict with the pip distribution of Isaac Sim 5.1. Isaac Sim pins `packaging==23.0`, while those releases require `pyvers`, which requires `packaging>=25`. TorchRL 0.9.1 and TensorDict 0.9.0 resolve that conflict and passed the strict PPO CPU check. The installer also keeps Isaac Sim's HTTP stack and exposes Lab from its pinned source to omit conflicting optional livestream dependencies.

```bash
PYTHONPATH="/tmp/navrl-contract-09:/tmp/navrl-cpu-tests:$PWD/benchmark:$PWD" python3 -B benchmark/test_policy.py
```

The resulting Linux x86-64 dependency resolution is saved as `benchmark/constraints-linux-x86_64.txt` and is applied by the installer. A pinned build constraint retains `pkg_resources` while building flatdict. Resolution is distinct from executing the installed simulator.

```bash
uv pip compile --python-version 3.11 --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.nvidia.com --build-constraints benchmark/build-constraints.txt \
  --no-annotate --no-header benchmark/requirements.txt
```

The temporary CUDA wheel check failed to install its dependencies. The first attempt timed out fetching `nvidia-cudnn-cu12==9.7.1.26` from the NVIDIA index. A PyPI retry stalled on large CUDA dependency downloads and was stopped. These attempts used a disposable target under `/tmp` and did not install the shared runtime.

```bash
uv pip install --target /tmp/navrl-cu128-tests --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.0+cu128'
UV_HTTP_TIMEOUT=120 uv pip install --target /tmp/navrl-cu128-tests --index-url https://pypi.org/simple nvidia-cudnn-cu12==9.7.1.26
```

### Seeded wheel conflict and resume

`isaacsim-core==5.1.0.0` requires `packaging==23.0`. The old uv bootstrap added an independent runtime copy of `wheel==0.48.0`, which requires `packaging>=24.0`. A disposable environment reproduced the exact failing `pip check`. Removing wheel fixed it, and the second repair pass also passed. The installer now creates unseeded environments and reuses existing interpreters and the pinned Isaac Lab checkout.

An isolated Python process in the existing shared prefix imported Isaac Lab and located `isaaclab_assets` through the expected source checkout. The checkout revision matched `37ddf626871758333d6ed89cf64ad702aef127d0`. The shared prefix had no ready marker. Full resume and the final dependency check remain to be run by `rpl_guest`. Some distribution metadata in that prefix is unreadable to the operator, so a check from that account cannot validate the installed package set.

## Original Docker image intake, 2026-12-03

| Check | Observed result |
| --- | --- |
| Transferred archive | Located at `~rpl_guest/isaac-sim-5.1-omnidrones-gui-navrl.tar`. Regular file, 9,216,800,768 bytes (8.58 GiB), mode `0600` |
| Archive format and SHA-256 | The administrator later inspected the Docker save manifest and hashed the archive. The independently supplied sender digest matches exactly. See the verified archive digest below |
| Free space | 9.1 GiB on the root filesystem and 132 GiB on the separate ext4 `/home` filesystem, with the transferred archive already present |
| Docker Engine, containerd, Toolkit | No matching executable or installed package found. Docker and containerd systemd units reported `LoadState=not-found` |
| Container storage | Neither expected bind mount exists. `/home/navrl-container-storage/archives` is absent. Storage placement is pending administrator setup |
| Host GPU | RTX 5070 Ti, NVIDIA driver `615.71.09`, confirmed by `nvidia-smi` |
| Original image import and GPU passthrough | Pending checksum comparison, storage provisioning, and administrator installation |
| Standalone Kit and benchmark smoke | Pending image import and GPU passthrough. No Docker test executed |

Read-only checks used `stat`, `file`, `df -h /var/lib /home`, `findmnt -M /var/lib/docker`, `findmnt -M /var/lib/containerd`, `command -v docker nvidia-ctk containerd`, `dpkg -l`, `systemctl show -p LoadState -p ActiveState docker.service containerd.service`, and `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`. The [Docker validation runbook](DOCKER_VALIDATION_RUNBOOK.md) gives the archive-owner commands, storage and installation steps, checksum-gated image import, and bounded Kit test. No sudo or host configuration changes were performed.

### Docker deployment attempt

The administrator-authorized deployment stopped at OS authentication. Both `sudo -n true` and `sudo -n -l` returned `sudo: a password is required` in the operator execution session. At that attempt, Docker and containerd service units were absent and neither storage mount existed. The archive remains mode `0600` under `rpl_guest`. No privileged operation ran. The archive format, manifest, and checksum, image import, and all container smoke tests remain pending. The read-only GPU check still reports RTX 5070 Ti with NVIDIA `615.71.09`. Benchmark launcher changes were deferred until standalone Kit passes, as requested.

### Known-good RTX 5060 Ti reference and RTX 5070 Ti follow-up

The group member confirmed the following on her working RTX **5060 Ti** workstation. This is a teammate-provided observation. Kit was actively running on her GPU. She reported that an earlier, unspecified NVIDIA driver failed and that changing the driver resolved the issue.

| Reference item | Observed on the working workstation |
| --- | --- |
| NVIDIA driver | `580.178.04` |
| CUDA reported by `nvidia-smi` | `13.0`, the CUDA capability advertised by the driver |
| Kernel module | NVIDIA open kernel module |
| DKMS package | `nvidia-dkms-580-open=580.178.04-0ubuntu0.24.04.1` |
| Driver package | `nvidia-driver-580-open=580.178.04-0ubuntu0.24.04.1` |
| Isaac Sim Kit | Running on the GPU |

This is the known-good reference for that machine. It does not establish a driver result for the RTX 5070 Ti or identify the earlier failing driver.

On the **RTX 5070 Ti**, the administrator setup log records Docker Engine 29.10.1, NVIDIA Container Toolkit 1.20.2, Docker's containerd image store, and successful GPU passthrough with driver `615.71.09`. Read-only host checks confirmed both services active, both storage paths backed by `/home`, and `containerd.io 2.4.2-4~ubuntu.24.04~noble`. The received archive SHA-256 was `92b6d91fb404bc2be07484e4fcd551b1d4f0a7c9cf6ca99bd74807862e40a9a2`. The sender independently supplied the same SHA-256. It exactly matches the received archive digest. Docker reported that the original tag loaded. The setup then stopped at a post-import identity check that compared the reported image ID directly to the archive config digest `sha256:990773072059f73916ddd916803cb9ab2fa8aaa950e088e984c76de5800d014d`. The script now checks the referenced config when the containerd store reports a manifest or index digest. The new check still needs to run against the imported image.

Live identity verification remains pending because this session has neither access to the rootful Docker socket nor noninteractive sudo. The subsequent standalone Docker Kit result is recorded below.

### Original Docker image standalone Kit result, 2026-12-03

The original Docker image on RTX 5070 Ti with host driver `615.71.09` reported Vulkan active and Kit `5.1.0-rc.19`, build hash `9c81211`. It printed Kit's internal `app ready` at 7.988 s, then segfaulted from a native thread before the Python `KIT_INITIALIZED` marker. No test update or normal close was recorded. The backtrace contains `librtx.scenedb.plugin.so`, `libcarb.scenerenderer-rtx.plugin.so`, and `libomni.hydra.rtx.plugin.so`. GLFW and X11 authorization warnings also occurred during headless startup. The full console trace is preserved at `workspace/kit-docker-test.qPG6J7z7/standalone-headless.log`. Kit reported a minidump inside the disposable container. Host persistence of that dump is unverified.

This reproduces a standalone RTX renderer crash with the original image and no NavRL or Isaac Lab mounts. It is consistent with the previously reported native renderer crash. The available native `isaac_sim_test.out` is empty, so the two stacks cannot be matched frame for frame. The result does not establish that R615 alone caused the crash. Benchmark smoke and launcher changes were stopped.

### R580 migration review before approval

NVIDIA lists RTX 5070 Ti PCI ID `2C05` for `580.178.04`. This host currently runs the open `615.71.09` module with Ubuntu kernel `7.0.0-31-generic`, matching headers, and Secure Boot disabled. APT indexes offer exact Noble packages `580.178.04-0ubuntu0.24.04.1` and newer candidate `580.196.07-0ubuntu0.24.04.1`. The exact-version two-package dry run failed because APT selected newer companion packages. Pinning the coherent package set and today's installed `linux-base` in the command below resolved to 16 installs, 15 R615 removals, and zero upgrades. No install or removal was performed. The prebuilt module alternative in the tested transaction pulled additional 6.17 NVIDIA kernel modules, so the DKMS route is the narrower trial. DKMS build success under the current kernel remains an execution gate before reboot.

```bash
v=580.178.04-0ubuntu0.24.04.1
packages=(
  nvidia-driver-580-open nvidia-dkms-580-open nvidia-kernel-source-580-open
  nvidia-kernel-common-580 nvidia-firmware-580-580.178.04
  nvidia-compute-utils-580 nvidia-utils-580 xserver-xorg-video-nvidia-580
  libnvidia-cfg1-580 libnvidia-common-580 libnvidia-compute-580
  libnvidia-decode-580 libnvidia-encode-580 libnvidia-extra-580
  libnvidia-fbc1-580 libnvidia-gl-580
)
args=()
for package in "${packages[@]}"; do args+=("$package=$v"); done
apt-get -s --no-install-recommends install "${args[@]}" linux-base=4.5ubuntu9+24.04.1
```

The native shared runtime still passes a CUDA tensor calculation with PyTorch `2.7.0+cu128`, CUDA `12.8`, and runtime wheel `12.8.57` on R615. CUDA 12.8 is expected to work on the newer R580 driver. No packaged system CUDA toolkit or `nvcc` on PATH was found in this check. For other research environments, record the interpreter, CUDA build, selected GPU, and a representative CUDA operation before switching. For CUDA 13.x, verify workload-specific minimum driver, PTX JIT and feature requirements. Minor-version compatibility has limits. Do not update framework wheels or toolkits during the driver comparison.

Proposed trial and rollback gates, after explicit approval:

1. Arrange a local console or administrator recovery path because an NVIDIA module failure can leave the display unusable. Pause GPU jobs. Record kernel, GPU, installed NVIDIA package versions, holds, NVIDIA-related APT sources, and baseline PyTorch results. Preserve the current kernel and headers. Back up configuration that will be changed and save rollback files on `/home`.
2. Download and verify the 16 currently installed R615 driver-stack packages at their exact versions into a recovery directory on `/home`. APT provided download URIs for all 16 at review time. The indexes alone are insufficient for rollback. Confirm all files are locally readable and APT can resolve an offline reinstall before permitting the branch swap. Keep the original Docker image, native runtime, and experiment files in place.
3. Recheck the exact R580 dry run above. Proceed only with the reviewed transaction and no kernel, Toolkit, or unrelated upgrades. Before reboot, require successful DKMS status for `580.178.04` on `7.0.0-31-generic` and check the on-disk module version with `modinfo -k 7.0.0-31-generic -F version nvidia`. If either check fails, reinstall R615 from the saved package set before reboot.
4. After reboot, verify `nvidia-smi`, the open module, local display, the same PyTorch CUDA calculation, and Docker GPU passthrough. Rerun the same original image and standalone command. If graphics, compute, or Kit still fails, recover from the local console by using APT to install the saved exact R615 packages in one transaction. Review removals, verify the R615 module for the unchanged kernel, refresh the initramfs if needed, reboot, and repeat baseline checks. Avoid purge and autoremove during the trial.

Sources: [NVIDIA supported GPUs for 580.178.04](https://download.nvidia.com/XFree86/Linux-x86_64/580.178.04/README/supportedchips.html), [Ubuntu Noble R580 open package](https://packages.ubuntu.com/noble/nvidia-driver-580-open), [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html).

### Controlled migration preparation handoff

See the [R580 migration runbook](NVIDIA_R580_MIGRATION.md) for the host inventory, package and simulated rollback evidence, exact administrator commands, and ordered post-reboot checks. Preparations were explicitly approved. The live image identity check and protected administrator staging remain pending. No privileged operation, installation, reboot, or change to the Docker image, native runtime, or benchmark was performed.

### R580 pre-reboot installation result

The administrator reported successful completion of the migration script and initramfs update. Read-only checks confirmed that both `nvidia-driver-580-open` and `nvidia-dkms-580-open` are installed at `580.178.04-0ubuntu0.24.04.1`, DKMS reports R580 installed for `7.0.0-31-generic`, and the on-disk module is `580.178.04` with license `Dual MIT/GPL`. The initramfs exists and has a 2026-12-03 16:33:48 +0800 modification time. `linux-base` remains at `4.5ubuntu9+24.04.1`.

Before reboot, `nvidia-smi` reports `Failed to initialize NVML: Driver/library version mismatch` with NVML library version `580.178`. The old R615 kernel module is still loaded. Post-reboot validation starts with the host driver and DKMS status. The final apply message was provided by the administrator. The underlying live image verification passed as a gate in the migration script, but its exact reported image ID has not been supplied here. No post-reboot smoke test has run yet.

### R580 post-reboot validation

| Check | Status | Evidence |
| --- | --- | --- |
| Host driver, kernel module, DKMS and basic GPU health | PASS | RTX 5070 Ti on active open `580.178.04`; DKMS installed for the unchanged `7.0.0-31-generic` kernel. NVML responded with 16,303 MiB total VRAM, 15 MiB used, and 33 °C at idle. |
| Docker and containerd services | PASS | Both service units loaded and active. |
| Persistent storage | PASS | Both `/var/lib/docker` and `/var/lib/containerd` are mounted on the `/home` device `259:6` after reboot. Free space was 11 GiB on root and 95 GiB on `/home`. |
| Imported image inspection, Docker GPU passthrough, and live identity | BLOCKED in this session | Rootful Docker socket returns `permission denied while trying to connect to the docker API at unix:///run/docker.sock`. The original import was recorded before reboot. The administrator validation script checks the existing tag, passthrough and archive config without reloading the image. |
| Same-image standalone Kit and required markers | NOT RUN on R580 | Run `sudo bash scripts/validate_docker_kit_admin.sh` in a local administrator terminal. It records `standalone_exit`, the three completion markers, and the full console log. |
| PyTorch CUDA after reboot, Docker Isaac Lab, launcher integration and benchmark smokes | NOT RUN | Awaiting a standalone Kit pass. Benchmark source and launcher remain untouched. |

### R580 functional Kit pass and process termination failure, 2026-12-04

Both saved R580 logs show Vulkan using driver `580.178.04` and contain `KIT_INITIALIZED`, `KIT_UPDATES_DONE`, and `KIT_CLOSED` in order (lines 490, 491 and 800). Last extension shutdown was at approximately 61.409 s in `kit-current.log` and 64.870 s in `kit-previous.log`. The functional standalone test is **PASS** in both runs, including return from `SimulationApp.close()`. Graceful process termination is **FAIL** in both runs based on the operator's observation that Python stayed alive. One container lived approximately nine hours. No natural process exit code is present in the saved logs. The observed wait starts after explicit close returned, which rules out a wait inside that call as the direct blocking point. Python finalization, late native worker cleanup, and a launch wrapper waiting for a child cannot be distinguished from the saved Kit console alone.

NVIDIA documents `fast_shutdown=True` as the immediate-exit mode and `close(skip_cleanup=True)` as a separate bypass of cleanup in 5.1. The bounded fast checks use the launch flag and preserve the process status. They do not use `skip_cleanup=True` or force success from Python. NVIDIA's upstream troubleshooting describes a deadlock where `close()` itself never returns, while later release notes mention a change to an atexit shutdown wait. These are related shutdown issues with no confirmed match to this post-close hang. The revised graceful harness records a Python atexit marker if reached, and snapshots container state and thread wait channels at timeout so a live Python child can be distinguished from the launcher or Docker client.

[Isaac Sim 5.1 shutdown API](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.simulation_app/docs/index.html) · [Upstream Kit shutdown troubleshooting](https://github.com/isaac-sim/IsaacSim/blob/develop/skills/isaac-sim-troubleshooting/SKILL.md) · [Later atexit fix](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/overview/release_notes.html)

| Follow-up check | Status | Evidence |
| --- | --- | --- |
| R580 native PyTorch CUDA | PASS | Existing PyTorch `2.7.0+cu128` reported CUDA 12.8, RTX 5070 Ti, and returned the expected CUDA result 14. |
| Timeout, diagnostics and cleanup logic | PASS in mock tests | Simulated Docker success, nonzero exit and timeout. Each propagated its exit status and cleaned up its uniquely named container. Real Docker cleanup after timeout remains unverified. |
| Standalone fast shutdown | NOT RUN | Optional separate administrator test with `scripts/validate_docker_kit_admin.sh --fast`. |
| Docker benchmark integration | IMPLEMENTED, live validation BLOCKED in this session | The launcher accepts Kit Python, preserves inherited `PYTHONPATH`, and records the binary Kit version if pip metadata is absent. The existing native interpreter choices and default shutdown settings remain available. Rootful Docker socket access remains with the administrator. |
| Docker Isaac Lab imports and update | NOT RUN | Administrator suite checks the pinned v2.3.2 sources, extension 0.54.2, sensor import, update marker, and exit. |
| Canonical rule, custom controller, canonical PPO, historical PPO, transparent sensing | NOT RUN in Docker | Native CPU protocol tests and strict historical PPO checkpoint inference passed after the changes. Admin suite checks each case independently for rollout completion, readable artifacts and termination. |
| Docker benchmark output and process completion | NOT RUN | Administrator suite uses fresh outputs, requires a completion marker and validates JSON/YAML artifacts before declaring success. |

### Docker Isaac Lab package discovery follow-up

The failed bounded run at `workspace/benchmark-docker-test.zbfs7cqy` passed live original-image identity for Docker image `sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0` and archive config `sha256:990773072059f73916ddd916803cb9ab2fa8aaa950e088e984c76de5800d014d`. Isaac Lab validation **FAIL** with process exit 1 and successful log capture and cleanup. `isaaclab_assets.sensors.gelsight` imported `GelSightRenderCfg` from `isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor_cfg` and raised `ModuleNotFoundError: No module named 'isaaclab_contrib'`. The benchmark cases were **NOT RUN** because the import gate failed.

The host checkout mounted at `/workspace/IsaacLab` reports version 2.3.2 and commit `37ddf626871758333d6ed89cf64ad702aef127d0`. It contains six source packages. The earlier validator registered only `isaaclab` and `isaaclab_assets`. Handoff Step 4 links `_isaac_sim` to `/isaac-sim` and runs `isaaclab.sh --install`, which registers each `source/*` project with a `setup.py` as an editable install before handling optional extras.

The updated validator registers all six source roots from the same read-only checkout ahead of inherited `PYTHONPATH` for Kit Python, preserving the image environment and dependencies. It checks exact module origins before and after startup, imports the required core, assets, contrib, and sensor modules, and logs relevant `.pth` entries and editable-install metadata for stale-path diagnosis. Optional Lab projects are checked for discoverability, without starting task registration or installing optional learning frameworks. A host-only import resolution test **PASS** for all six checked origins, including a stale same-named contrib module and an inherited import. Image-specific path-file findings and the live rerun remain **BLOCKED** from the current session by the rootful Docker socket. The administrator rerun is `sudo bash scripts/validate_docker_benchmark_admin.sh`. On successful Lab validation it continues with the five benchmark smokes.

### Docker benchmark suite result, 2026-12-04

The administrator run at `workspace/benchmark-docker-test.jEH1Roq8` used the original verified image and pinned Isaac Lab checkout. It finished at 10:59:10 local time. Each test used a uniquely named container and recorded successful cleanup.

| Check | Status | Evidence |
| --- | --- | --- |
| Live image identity and Isaac Lab v2.3.2 registration | PASS | `status.txt` records the original image ID and archive config digest. `isaaclab.log` includes `ISAACLAB_IMPORTS_AND_UPDATE_PASS` and the Isaac Lab test exited 0. |
| Historical PPO headless smoke | PASS | `NAVRL_RUN_COMPLETE`, verified output files, process exit 0, and cleanup PASS. The recorded episode reached a boundary failure at 26 steps. The smoke verifies execution and artifact capture. |
| Canonical rule controller | FAIL | Exit 1 during LiDAR construction. |
| Custom controller | FAIL | Exit 1 during the same LiDAR construction, before the controller ran. |
| Canonical PPO | FAIL | Exit 1 during the same LiDAR construction, before policy inference. |
| Transparent dynamic sensing | FAIL | Exit 1 during the same LiDAR construction. |
| Canonical Docker rerun after the adapter fix | NOT RUN | Administrator Docker access is required. |
| Docker GUI | NOT RUN | This suite is headless. |

In this run the console paused at `NAVRL_RUN_COMPLETE` during historical PPO. The marker follows artifact writing and precedes Kit shutdown. The per-case status confirms process exit 0 and container cleanup, and the suite ran the transparent case afterward. This run showed successful termination with the explicitly selected fast shutdown mode. The graceful standalone shutdown hang remains recorded separately above.

All four canonical logs contain `RecursionError: maximum recursion depth exceeded while getting the repr of an object` in Isaac Lab's configuration validator. The canonical adapter passed an OmegaConf node containing a parent reference to the ray caster. The fix copies the angular values into scalar tuples in a dedicated Isaac Lab pattern configuration. No angles or sensing behavior changed. A host-side test reproduced the old recursion using the pinned validator and confirmed the new config can be copied and validated and still produces the same 68 ordered rays. All seven CPU protocol tests and the CPU PPO checkpoint test passed. The administrator suite now prints the next case name and its 300-second timeout before launching it.

To rerun with fresh logs and outputs:

```bash
sudo bash scripts/validate_docker_benchmark_admin.sh
```

### Docker benchmark rerun after the LiDAR adapter fix, 2026-12-04

The administrator reran `sudo bash scripts/validate_docker_benchmark_admin.sh`. Logs and artifacts are in the workspace sibling directory `benchmark-docker-test.LWHYLRvA`. The suite reverified the original image ID and archive config digest. It used the RTX 5070 Ti on R580.178.04, Kit `5.1.0-rc.19+release.26219.9c81211b.gl`, and Isaac Lab v2.3.2 at `37ddf626871758333d6ed89cf64ad702aef127d0` (core extension 0.54.2). The container recorded Python 3.11.13, PyTorch `2.7.0+cu128`, CUDA 12.8, TensorDict 0.10.0, Warp 1.8.2, and TorchRL's reported version `0.0.0+unknown`.

| Check | Status | Evidence |
| --- | --- | --- |
| Image identity | PASS | The image and archive config digests match the previously verified originals. |
| Isaac Lab imports and simulation update | PASS | `ISAACLAB_IMPORTS_AND_UPDATE_PASS`, exit 0, cleanup PASS. |
| Canonical headless rule controller | PASS | Run marker, saved artifacts, exit 0, cleanup PASS. |
| Custom controller | PASS | Run marker, saved artifacts, exit 0, cleanup PASS. |
| Canonical PPO checkpoint | PASS | Run marker, saved artifacts, exit 0, cleanup PASS. Runtime metadata labels it zero-shot transfer. |
| Historical PPO protocol | PASS | Run marker, saved artifacts, exit 0, cleanup PASS. |
| Transparent dynamic sensing | PASS | Run marker, saved artifacts, exit 0, cleanup PASS. |
| Graceful standalone process termination | FAIL in the earlier test | This suite used fast shutdown. All six suite containers exited with code 0. |
| Docker GUI, `rpl_guest` self-service, consolidated benchmark on the RTX 5060 Ti | NOT RUN | Administrator headless execution was verified on the RTX 5070 Ti. |

Each smoke saved `benchmark.yaml`, `resolved.yaml`, `runtime.json`, `scenario_bank.json`, and `episodes.json`. All five seed-10000 rollouts ended at step 26 with `boundary_failure=true` and `success=false`. The suite confirms simulator integration and result persistence. This is the pre-fix baseline. The corrected replay and final five-case smoke are documented below.

### Step-26 boundary failure investigation, 2026-12-04

All five Docker episodes for seed 10000 saved exactly 0.8693283796 m of travel and stopped at step 26. The static and moving collision flags were false. From the reset pose, the path was too short to reach either horizontal boundary or the upper altitude boundary. Only the 0.35 m lower altitude boundary was reachable. A read-only native trace on the same host and driver reproduced the Docker episode's exact step count, distance and minimum clearances. It recorded altitude 0.394211 m at step 25 and 0.330672 m at step 26, with less than 2 micrometres of horizontal displacement. The lower-bound predicate acted as specified.

The native trace confirmed a 1.1 m/s forward command and four finite Lee motor commands. The first rotor command requested 6.80458 N total and the last requested 13.39714 N. The first physics step still produced vertical velocity −0.157715 m/s, a near-gravity-only response. Both force submission calls had valid views. A separate native physics probe reset the vehicle before each case and measured the velocity after sending 13.34160 N of upward rotor force. The results below are first-step velocities in m/s.

| Force submission | Forward velocity | Vertical velocity |
| --- | ---: | ---: |
| No force | 0 | −0.157715 |
| Rotor forces only | ≈0 | +0.141856 |
| Rotor forces, then base force and yaw torque | +0.044909 | −0.157715 |
| Base force and yaw torque, then rotor forces | −0.000059 | +0.141856 |
| Rotor and base forces plus yaw torque in one articulation submission | +0.044909 | +0.141856 |

The base probe used 2 N of forward force and 0.001 N·m of yaw torque. The yaw response persisted in the single submission. A separate call-order test also showed that updating the rotor joints before force submission preserved rotor force when sent alone. Sending the base yaw torque without a force tensor also preserved rotor force. The existing two force submissions in the benchmark's staged `MultirotorBase.apply_action` overwrite the earlier force on the same articulation. The base force buffer is zero at spawn, so the later write cancels rotor thrust and leaves the drone falling. Native traces and probes were kept outside the repository. No runtime packages, renderer or driver settings, or benchmark code were changed. The same force-submission probe inside the original Docker image has not run.

Historical seed-10000 Direct and pretrained PPO trajectories are archived at `6e0d205` under `research/tsaiying_probe/warehouse_probe/results/eval_opaque/`. They save one position every four steps. At steps 24 and 28 the Direct run recorded 1.1986 and 1.1976 m, and PPO recorded 1.1387 and 1.1197 m. There is no exact step-26 sample. The earlier values 1.19106 and 1.00131 m represent sample index 26, or step 104. The snapshot links to a third-party working directory. The operator later synchronized the actuator used on the 5060 Ti in commit `6b761c7` and documented its provenance in `research/tsaiying_probe/PHYSICS_DEPENDENCY_FIX.md`.

**Earlier proposal, superseded by the member’s committed fix.** Submit per-link rotor thrust, base force, and reaction torque together in the benchmark-only Isaac Sim 5.1 overlay. Match rotor links by name and convert rotor-local force vectors into the same frame as the base wrench, preserving the lever arms. Verify simultaneous force and torque, then test hover and forward motion on the original Docker image before rerunning the paired smoke cases. Keep the approved boundaries, timing, constraints, seeds, sensing and checkpoint adapter. All benchmark methods share this actuator path. Treat any corrected runs as a separately identified dynamics revision. Re-run paired comparisons and check the historical trajectory before claiming behavioral reproduction. Keep the prior smoke artifacts as runtime evidence, and continue using the validated fast shutdown path.

[Isaac Sim 5.1 prim force API](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.core.prims/docs/index.html)

### Corrected research backend on R580.196.07, 2026-12-07

The RTX 5070 Ti booted with the open NVIDIA driver `580.196.07`. `nvidia-smi` and the kernel module agreed, and DKMS was installed for `7.0.0-31-generic`. Docker GPU passthrough returned the same GPU and driver. The run used the original image `sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0`, Isaac Lab commit `37ddf626871758333d6ed89cf64ad702aef127d0`, research commit `4dfc559f797f0be6f0d28a7944d63892f44df3c6`, and the `6b761c7` actuator with SHA-256 `a784f9c0d19fdb324eb8d462da5110df259987064692145636cc4187d6c47c51`. Saved status files, logs, and outputs were read from workspace sibling `navrl-physics-4dfc559-r580196.dJGhUSZo`. No experiment was rerun during this review.

Standalone Kit **PASS** for startup, ten updates, and fast-shutdown exit. The log contains `KIT_INITIALIZED`, `KIT_UPDATES_DONE`, and `KIT_CLOSING`, followed by `Simulation App Shutting Down` at 8.259 s. `KIT_CLOSED` was absent because fast shutdown can exit inside `close()`. Graceful shutdown was not retested. All five status files (GPU, standalone, hover, smoke, evaluation) record process exit 0, log-capture exit 0, and `cleanup=PASS`.

| Corrected test | Physics steps | Altitude range (m) | Horizontal displacement (m) | Outcome |
| --- | ---: | ---: | ---: | --- |
| Zero-velocity hover | 64 | 1.195901–1.200000 | <0.000001 | PASS, completed cap |
| Original Direct smoke | 64 | 1.189053–1.200000 | 0.624716 | PASS, completed cap |
| Direct, opaque seed 10000 | 564 | 1.188817–1.200124 | 8.570340 | Sustained flight, later moving-obstacle collision |
| Pretrained PPO, opaque seed 10000 | 823 | 0.972836–1.564221 | 12.612172 | Sustained flight, goal reached |

The two evaluation episodes had no boundary failure, shelf collision, or timeout. Direct and PPO crossed step 26 at 1.198178 m and 1.126897 m respectively. Both previously ended at that step at 0.330672 m with practically no horizontal travel on the uncorrected backend. The first summed base forces in the corrected Direct and PPO rollouts were 6.80458 N and 6.36500 N upward, with motor commands, thrust and base torque saved throughout. Effective physics timestep was 1/62 s.

The original 64-step smoke matched the archived final pose exactly. The corrected Direct evaluation matched every archived sampled position and the terminal pose on the RTX 5060 Ti. PPO reached the goal at the same step as the historical run. Its terminal position differed by 4.11 mm and its maximum position difference across matched four-step samples was 3.46 cm. The historical PPO displacement was 12.608365 m and its sampled altitude range was 0.972987–1.563494 m.

The shared benchmark now stages the exact `6b761c7` actuator in its compatibility overlay. The corrected research replay above used the independent pipeline. The following shared-benchmark run verifies the integration separately.

The ACL update made every file in the replay readable to the operator. Future administrator validators set explicit `rpl_shared` group ownership and default ACLs on new run and writable output directories. A local permissions test verified group-readable logs and nested container-style artifacts with no access for other users. Docker daemon permissions were not modified.

### Corrected shared benchmark GPU flight smokes, 2026-12-07

On the RTX 5070 Ti with `580.196.07-open`, the original image `isaac-sim-5.1-omnidrones:gui-navrl` ran Isaac Sim Kit `5.1.0-rc.19+release.26219.9c81211b.gl`. The verified image ID is `sha256:edf574f84f0d1faaf2947da1613d7e8fb2085a64e4cb20d1bf8267380ae602e0`. Isaac Lab v2.3.2 was loaded from `37ddf626871758333d6ed89cf64ad702aef127d0` (core extension 0.54.2) and passed its import and update check. The container recorded Python 3.11.13, PyTorch `2.7.0+cu128`, CUDA 12.8, TensorDict 0.10.0, Warp 1.8.2, and TorchRL's reported version `0.0.0+unknown`.

Each saved `runtime.json` identifies the actual loaded actuator as `6b761c76c7950a7a19c227b30ba35e8e8222a4f1` with SHA-256 `a784f9c0d19fdb324eb8d462da5110df259987064692145636cc4187d6c47c51`. The staged overlay is byte-for-byte identical to the group member's committed fixed-axis Hummingbird actuator.

| Case | Result | Steps | Altitude range (m) | Altitude at step 26 (m) | Horizontal displacement (m) |
| --- | --- | ---: | ---: | ---: | ---: |
| Canonical rule, opaque | PASS | 64 | 1.189052–1.200000 | 1.198178 | 0.624722 |
| Custom controller, opaque | PASS | 64 | 1.193302–1.200000 | 1.197430 | 0.341585 |
| Canonical PPO, opaque zero-shot | PASS | 64 | 0.985666–1.200000 | 1.134751 | 0.683886 |
| Historical PPO, opaque | PASS | 64 | 0.990154–1.200000 | 1.127147 | 0.686843 |
| Rule, transparent dynamic sensing | PASS | 64 | 1.189052–1.200000 | 1.198178 | 0.624722 |

All cases ended at the smoke cap of 64 steps (1.032258 s of simulation time at 62 Hz). There were no goal completions, collisions, boundary failures, or episode timeouts. All five used seed 10000. Their scenario banks matched the pre-fix smokes byte-for-byte. The saved motor and pose traces confirm thrust and sustained physical motion past the previous step-26 failure. Isaac Lab and the five cases each exited 0, with complete logs, valid artifacts and `cleanup=PASS`.

**Artifacts.** The workspace sibling directory `benchmark-docker-test.Gjd1KDjh/` contains `status.txt`, `flight-summary.jsonl`, the six console logs and their per-container status files. Each `outputs/<case>/` contains `benchmark.yaml`, `resolved.yaml`, `runtime.json`, `scenario_bank.json`, and `episodes.json`. The host-local diagnostic launcher recorded one pose and motor trace per physics step for this validation. The checked-in administrator scripts run the same five smoke cases and check their results. These large artifacts remain outside Git.

**Scope.** This validates short headless execution and corrected flight, saving results, and fast shutdown. Full navigation performance under the canonical protocol, GUI execution, SSH self-service GPU execution, and the consolidated runner on the RTX 5060 Ti were not evaluated. The earlier graceful shutdown hang remains open. The former pre-fix smoke trajectories record a different dynamics revision and should not be used as performance baselines. The RTX 5070 Ti host's 16 matched R580 driver packages were confirmed held on 2026-12-09, with unrelated automatic security updates enabled.

### Documentation handoff audit, 2026-12-09

The handoff reviewed the saved final flight artifacts above without starting the simulator. Each case recorded the exact actuator hash and completed 64 steps at seed 10000. These are functional validation records. Common comparison conditions, source references, and adoption checks are in the [shared specification](BENCHMARK_SPEC.md) and [integration guide](INTEGRATION_GUIDE.md). Independent pipelines keep their own main programs.

The documentation audit identified these boundaries. The runner enforces the configured 68-ray grid and five slots. Raw custom-controller readings differ from the encoded tensors used by rules and PPO, and canonical depth includes moving returns. Shelf terrain is gridded while collision scoring uses padded nominal boxes. The historical timestep request is 0.016 s, with 1/62 s measured in the validated image. The independent native runtime audit found `tqdm` and `isaaclab_contrib` missing from the inspected environment. Native simulator compatibility and SSH self-service GPU execution remain separate from the validated administrator Docker route. No implementation or experimental setting changed during the handoff.

## Opt-in shared mission verification

| Level | Result |
| --- | --- |
| Existing Isaac-free sensor and scoring contracts | **PASS**, 7 tests. |
| Shared configuration, missions, planner, sensing and contact contracts | **PASS**, 10 tests covering all 32 axis combinations, named presets, alias conflicts, fixed placements, nominal A* clearance, service and safety precedence, timeout, slot packing, hidden-state masking, filtered contact-buffer interpretation, and a mocked four-UAV runner dispatch. |
| PPO checkpoint | **PASS**, strict CPU load through both adapters and equivalent outputs on a matched synthetic input. |
| Legacy compatibility review | The reference YAML and legacy reward, terminal, reset, and scoring method bodies match the audited revision. The five archived seed-10000 replay banks match one another, and the archived phases and frequencies reproduce the saved step-zero centers on CPU within floating-point tolerance. |
| Isaac Sim initialization and short new flight | **GPU workload checks complete** on the verified Docker environment. See [handoff smoke results](#shared-mission-handoff-smokes). |
| Complete mission execution | **Not run**. Multi-station evaluation needs the coordination group's duration list and an allocator. An end-to-end run also needs the verified GPU runtime. |

Run the CPU contract tests with the full benchmark Python from the repository root. The configuration-only environment covers the `validate` command.

```bash
NAVRL_BENCHMARK_PY="$PWD/../runtimes/navrl-isaac51/.venv/bin/python"
export PYTHONPATH="$PWD/benchmark:$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$NAVRL_BENCHMARK_PY" -B benchmark/test_protocol.py
"$NAVRL_BENCHMARK_PY" -B benchmark/test_scenarios.py
"$NAVRL_BENCHMARK_PY" -B benchmark/test_policy.py
```

To regenerate the placement figure with Matplotlib installed:

```bash
MPLBACKEND=Agg "$NAVRL_BENCHMARK_PY" -B benchmark/plot_layouts.py docs/figures/shared_layouts.png
```

## Benchmark Python dependency audit

The audited baseline `28cdd47` used Hydra and OmegaConf in the benchmark runner and pinned them at 1.3.2 and 2.3.0 in the native environment. The installed default benchmark interpreter is Python 3.11.13 and has both pins. The inspected system `/usr/bin/python3` is Python 3.12.3 and has neither. The historical Docker image carries its own versions and uses `/isaac-sim/python.sh`.

The new configuration-only requirements reuse the native config pins, including the parser pins already in the native requirements or constraints. The slim file uses the normal resolver for the remaining transitive dependencies. Matplotlib for the figure, Torch/TorchRL/TensorDict for sensing and policy tests, and OpenUSD/PhysX bindings for simulator contact reporting were already available through the declared native packages or the supplied Isaac Sim extensions. Custom policy modules may have their own dependencies.

The existing native prefix lacks the already-used `tqdm` import and the `isaaclab_contrib` registration from the pinned Lab checkout. Fresh native provisioning now declares `tqdm` explicitly and includes the source registration. Existing package pins, the installed prefix, the build constraints, and the Docker image were preserved. The setup script was syntax-checked. Fresh installation and GPU startup were outside this audit. [Python setup](INTEGRATION_GUIDE.md#choose-a-benchmark-python-environment)

Pip parsed both requirement sets and the native constraints with the existing interpreter. Direct and launcher validation of `warehouse_multi` returned the same output without loading simulator, plotting, or tensor modules. System Python reported the missing module and pointed to the setup instructions.

## Shared mission handoff smokes

The RTX 5070 Ti ran the bounded handoff checks with the verified Isaac Sim 5.1 Docker image, the pinned Isaac Lab checkout, and fast shutdown requested. Each flight smoke used seed 10000, reached 64 steps, saved the episode metrics, and recorded no collision, boundary failure, or timeout.

| Check | Saved outcome | Workspace sibling log |
| --- | --- | --- |
| Legacy reference | 0.625 m path length | `navrl-handoff.stU2ORGB/reference.log` |
| `open_single` | 0.342 m path length | `navrl-handoff.OAF0Rm4X/open-single-fast-close.log` |
| `warehouse_single` with PPO | 0.728 m path length and checkpoint hash recorded | `navrl-handoff.OAF0Rm4X/warehouse-single-ppo.log` |
| `warehouse_multi` | Four UAVs in their base regions and 4.40 m minimum sampled center separation | `navrl-handoff.tUBQIhXm/warehouse-multi-retry.log` |
| `open_multi` contact probe | Four UAVs and 12 stations initialized. A clean step and a deliberately induced terminal rotor contact produced `NAVRL_PEER_CONTACT_PASS`. | `navrl-handoff.tUBQIhXm/open-multi-contact.log` |

All five logs contain `NAVRL_RUN_COMPLETE`. The interactive logs record workload completion and omit shell exit codes. The scope is short headless flight and the authored contact probe. Complete mission execution remains unverified.

### Final handoff fixes and accepted limitations

The waypoint follower now supplies a local reentry target at the UAV's current altitude when the UAV is inside the flight bounds but outside the nominal planner clearance. A* replans once the UAV returns to its planning region. The flight bounds, collision scoring, and A* clearance are unchanged. Focused regression cases cover boundary and corner reentry, shelf clearance recovery, and replanning.

Shared headless evaluation with explicit fast shutdown now uses Kit's immediate close after writing its artifacts, matching the shared smoke path. A targeted dispatch check covered fast headless evaluation, init and smoke, and the ordinary close paths for legacy, GUI, and graceful execution. The five GPU handoff checks were not repeated after these changes.

The handoff covers configuration, the controller and allocator interfaces, short headless flight, and the authored contact probe. The coordination group's allocator and per-station service durations are pending. Full mission execution and the final fixes on GPU remain unverified.
