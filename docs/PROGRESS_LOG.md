# Shared benchmark progress

- Audited the current branch, cached compatibility and research refs, RTX 5070 Ti CUDA driver, X11 access, and shared workspace permissions.
- Ported the warehouse, rule controllers, historical PPO and sensing, and 5.1 compatibility sources into an opt-in benchmark. Added canonical nearest-hit sensing, separate dynamic slot transparency, shared speed limits, paired evaluation, and an example controller.
- Added installer, launcher, and group-facing documentation. Runtime provisioning as `rpl_guest` remains separate because the workspace parent is owned by that account and the runtime directory has not been created.
- See [verification status](VERIFICATION_REPORT.md) for executed checks and pending simulator work.
- Passed six CPU protocol checks and strict historical PPO loading and inference on synthetic canonical-adapter input. Verified structured method and sensing overrides, shell syntax, and Python parsing. These checks do not exercise Isaac Sim.

- Resolved 164 pinned runtime packages on Linux x86-64. Adjusted the historical container's TorchRL and TensorDict pins to work with the Isaac Sim pip distribution and reran strict checkpoint inference. The lockfile and installer use the revised pins.
- Seven Isaac-free protocol tests now pass, including motion replay and terminal precedence. The shared-prefix install, simulator-side rollout, and login-level accessibility test remain pending.

- A disposable CUDA PyTorch install timed out on cuDNN. A PyPI retry stalled and was stopped. CUDA driver execution remains verified. PyTorch GPU arithmetic and Isaac Sim acceptance remain pending on the shared install.
- No branch changes, commits, pushes, merges, system changes, or training runs were performed.

## Docker runtime milestone

- Verified the original archive checksum with the sender, the imported Docker image identity, the RTX 5070 Ti on R580.178.04, and the pinned Isaac Lab source checkout.
- The administrator suite passed all five headless cases and verified their artifacts and exit codes. Keep the fast Kit shutdown path. The separate graceful standalone shutdown hang is a known limitation.
- All five smoke episodes hit a boundary at step 26. Treat these runs as integration checks. Benchmark behavior awaits diagnosis and group approval.
