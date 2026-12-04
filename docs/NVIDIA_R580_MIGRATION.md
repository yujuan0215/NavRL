# NavRL controlled R580 driver trial

## Pre-migration inventory and evidence

The user approved preparations for a trial of the exact open NVIDIA driver `580.178.04-0ubuntu0.24.04.1`. The user will review and run the administrator commands from a local console. This section records the preparation state. The migration and post-reboot results are in the [verification report](VERIFICATION_REPORT.md#r580-post-reboot-validation). Keep the verified Docker image, native runtime, research environments, checkpoints, and benchmark files in place.

| Check | Recorded result |
| --- | --- |
| Archive integrity | The sender independently provided SHA-256 `92b6d91fb404bc2be07484e4fcd551b1d4f0a7c9cf6ca99bd74807862e40a9a2`. It matches the receiver's recorded digest exactly. Docker loaded the original tag. |
| Live loaded-image identity | **Pending administrator verification.** The archive config digest is `sha256:990773072059f73916ddd916803cb9ab2fa8aaa950e088e984c76de5800d014d`. The original direct image-ID comparison failed on Docker's containerd store. The descriptor-aware read-only command below can close this check. |
| Current GPU and driver | RTX 5070 Ti, PCI `10de:2c05`, open R615 `615.71.09`. The open module reports license `Dual MIT/GPL`. Kit segfaulted in both the native and Docker setups. The Docker trace reached internal `app ready`, then faulted in the native RTX scene database before Python initialization returned. |
| R615 package inventory | 16 branch packages at `615.71.09-0ubuntu0.24.04.2`, including the driver, DKMS module, kernel source, firmware, and graphics/compute libraries. Exact specifications are in `r615-packages.txt` in the preparation directory below. |
| Kernel and security | Running `7.0.0-31-generic`. Matching image, modules and headers at `7.0.0-31.31~24.04.1`. DKMS `3.0.11-1ubuntu13` reports R615 installed for that kernel. Secure Boot disabled. No APT holds were listed. |
| Display | GDM active. Local X11 session on seat0/tty2. Intel integrated graphics and the NVIDIA card both enumerate. NVIDIA reports display inactive on the RTX 5070 Ti. Local recovery-console access still needs the operator's confirmation. |
| Disk | Initial check found 8.7 GiB free on the filesystem containing `/` and `/boot`, and 97 GiB on the separate `/home` filesystem before staging. Driver archives and offline APT data belong on `/home`. The scripts require at least 4 GiB free on root for the package and DKMS work. |
| Research CUDA baseline | The native shared runtime's PyTorch `2.7.0+cu128` identified the RTX 5070 Ti and returned `14` from the CUDA arithmetic check below. CUDA 12.8 is expected to work on R580. Other research environments and custom CUDA extensions require their own before/after baseline. No `nvcc` was found on PATH during the driver review. |
| Exact R580 and rollback dependencies | Both sets of 16 exact `.deb` files were downloaded and matched against the Ubuntu APT SHA-256 metadata. Isolated offline APT simulations passed in both directions with `linux-base` held at its installed version. Each plan reported 16 installs, 15 removals, and zero upgrades. The rollback simulation used a copy of dpkg status modeling the expected R580 state. It did not install or restore any package. DKMS on R580 remains untested. |

The operator’s local package preparation directory held about 337 MiB of R615 packages and 309 MiB of R580 packages on `/home`, along with package manifests, checksums and the two simulation logs. The temporary APT list files and the simulated dpkg status in that directory are evidence only. The administrator staging command regenerates the local repository metadata from the authenticated packages under the root-owned `/home/navrl-driver-recovery-615.71.09` directory.

The RTX 5070 Ti appears in NVIDIA's exact R580 support list. The teammate's RTX 5060 Ti already runs Kit with this driver and remains unchanged. The migration scripts are specifically guarded for the current RTX 5070 Ti workstation and kernel.

[Original Docker crash record](VERIFICATION_REPORT.md#original-docker-image-standalone-kit-result-2026-12-03) · [RTX 5070 Ti support for R580](https://download.nvidia.com/XFree86/Linux-x86_64/580.178.04/README/supportedchips.html) · [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

## Administrator steps before reboot

Run from a local, trusted terminal. Confirm local TTY or equivalent administrator recovery access before starting. Pause GPU compute jobs, and keep the current bootable kernel and headers. Record any additional PyTorch environments you use before changing the driver.

```bash
sudo bash scripts/migrate_nvidia_r580_admin.sh --verify-image
sudo bash scripts/rollback_nvidia_r615_admin.sh --stage "${PREP_DIR:?Set PREP_DIR to the local verified package directory}"
sudo bash scripts/migrate_nvidia_r580_admin.sh --check
```

Stop if the image check fails. It reads the existing image and containerd content only. Keep the reported image ID for the post-reboot smoke. The staging command verifies the package versions and APT hashes, copies packages to root-owned storage, indexes only those local package files, and runs APT simulations. It leaves the system APT sources and package state alone. Confirm protected staging passes before running the migration.

After reviewing the preflight, change the packages only when ready for the maintenance window:

```bash
sudo bash scripts/migrate_nvidia_r580_admin.sh --apply
```

The script snapshots the package inventory and relevant configuration, requires typing `INSTALL-580`, checks the exact offline APT transaction, then checks DKMS and the on-disk open NVIDIA module for the running kernel. It updates the initramfs and leaves the reboot to the operator. Do not reboot after a failed DKMS or initramfs check. Restore R615 first. After a successful migration message, reboot manually with `sudo systemctl reboot`.

## Rollback from a local console

Use the staged exact R615 packages if the install fails before reboot, if the host loses graphics or CUDA after reboot, or if you decide to revert the trial. The rollback uses the unchanged kernel and its headers, with no Docker or Python changes.

```bash
sudo bash scripts/rollback_nvidia_r615_admin.sh --check
sudo bash scripts/rollback_nvidia_r615_admin.sh --apply
```

The apply command requires typing `RESTORE-615`. It verifies the R615 on-disk module and refreshes the initramfs before telling you to reboot manually. If the offline simulation rejects the transaction or dpkg reports an unfinished transaction that prevents APT from proceeding, keep the console available and review that error before rebooting. Do not purge or autoremove packages during the trial. After restoring and rebooting, `nvidia-smi` and `dkms status` must again report `615.71.09` for the original kernel, and the prior CUDA baseline should pass.

## Post-reboot validation order

Stop at the first failed gate and preserve the complete log.

1. **Host GPU and DKMS.** Expect `580.178.04`, the same kernel, and an installed open module. Use `nvidia-smi`, `dkms status -m nvidia -v 580.178.04 -k "$(uname -r)"`, and `modinfo -F license nvidia`. Confirm display and console access.
2. **Docker GPU passthrough.** Run `sudo docker run --rm --pull=never --runtime=nvidia --gpus all ubuntu:24.04 nvidia-smi`. Expect the RTX 5070 Ti on `580.178.04`.
3. **Standalone Kit.** Inspect the existing image tag and confirm its ID is identical to the pre-reboot identity check. Reuse the [original standalone smoke block](DOCKER_VALIDATION_RUNBOOK.md#test-1-standalone-kit-inside-the-original-image), including the ten updates and normal shutdown marker. The previous R615 log is `kit-docker-test.qPG6J7z7/standalone-headless.log in the workspace`. Keep the new log in a separate directory. If Kit segfaults again, preserve it and stop before touching the benchmark.
4. **Existing PyTorch environments.** Repeat this CUDA check using the native runtime and each research interpreter recorded before the switch. For the pinned native runtime expect `2.7.0+cu128`, CUDA `12.8`, and result `14`.

   ```bash
   "$(dirname "$PWD")/runtimes/navrl-isaac51/.venv/bin/python" -I -B -c \
     'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); assert torch.arange(4, device="cuda").square().sum().item() == 14'
   ```

5. **Isaac Lab inside Docker.** Mount the exact existing Isaac Lab checkout read-only at `/workspace/IsaacLab` and use the same image and Kit Python to check `isaaclab`, `isaaclab_assets`, and the sensor extension imports after `SimulationApp` starts. Verify the source origins and extension version `0.54.2`. Use the existing image's editable install paths. If they fail, inspect them before installing anything.
6. **Benchmark launcher.** Only after those checks pass, add the narrow Kit Python option, preserve inherited `PYTHONPATH`, and add the Kit version fallback. Keep the existing native default and stage the existing OmniDrones overlay. Use narrow read-only source and checkpoint mounts and fresh output directories. This leaves the RTX 5060 Ti workflow usable. See the [Docker benchmark integration steps](DOCKER_VALIDATION_RUNBOOK.md#test-2-benchmark-smoke-inside-the-same-image).
7. **Benchmark smokes.** Run the bounded canonical rule, custom-controller, canonical PPO, historical PPO, and transparent-dynamic smokes using unchanged protocol settings. Verify the group member's existing workflow independently on her host before calling the shared integration backward-compatible.

The driver trial completed. See the [post-reboot result](VERIFICATION_REPORT.md#r580-post-reboot-validation) and [headless benchmark suite result](VERIFICATION_REPORT.md#docker-benchmark-rerun-after-the-lidar-adapter-fix-2026-12-04).
