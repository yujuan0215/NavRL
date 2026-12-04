# 5070 reproduction: thrust dependency update (2026-12-04)

## Symptom and scope

The 5070 teammate reported both Direct and PPO descending and terminating at step 26. Their diagnosis was that the later base force submission overwrote the rotor thrust submission. We have not independently reproduced that exact failure on the 5070.

Source comparison confirmed that this branch previously used separate rotor and base force submissions, whereas the 5060 runtime already used a combined base wrench. The warehouse snapshot freezes scripts/config but links to external OmniDrones, so sharing the research scripts alone did not reproduce the runtime dependency. This update synchronizes that dependency; it is not a new policy checkpoint or a new experiment result.

## Synchronized implementation

Both `isaac-training/third_party/OmniDrones/omni_drones/robots/drone/multirotor.py` and the corresponding `package-compat/isaacsim-5.1/overlay/` file now match the 5060 runtime source.

At initialization, store rotor lever arms relative to the base in body coordinates. At each action, rotate body-Z thrusts and lever arms into world coordinates, sum thrusts and the `r cross F` moments, add rotor reaction torques and existing drag/downwash, then submit the total world-frame force/torque to the base once. The separate rotor force submission is removed. This assumes the existing fixed-axis Hummingbird rotor model; it is not a general tilting-rotor implementation.

## Update and verify on the 5070

In your repository checkout, inspect local changes first. Preserve any local rotor fix before updating; do not overwrite it blindly.

```sh
git status --short
git switch research/tsaiying-active-probe
git pull --ff-only origin research/tsaiying-active-probe
```

The warehouse runner imports `snapshot/third_party/OmniDrones`. In the Isaac container, from `research/tsaiying_probe/warehouse_probe`, confirm that this resolves to the updated checkout rather than an older external installation:

```sh
readlink -f snapshot/third_party/OmniDrones
sha256sum snapshot/third_party/OmniDrones/omni_drones/robots/drone/multirotor.py
```

Expected SHA-256 of the synchronized file:

`a784f9c0d19fdb324eb8d462da5110df259987064692145636cc4187d6c47c51`

If the link points elsewhere, first inspect that dependency and preserve any local changes. Point the snapshot dependency at this checkout's `isaac-training/third_party`, or apply the reviewed fix to the dependency actually imported. A git pull alone cannot update another directory outside the checkout. Restart the simulator/Python process after updating.

Run from a separate copy/output location so archived results are not overwritten. First check hover/height stability, then repeat the same Direct/PPO scenarios beyond step 26 while recording altitude and termination reason. The existing `run_physics.py smoke` path runs 64 steps but does not assert hover stability; inspect its position output and trajectory. A Direct obstacle collision later in the run is distinct from a shared early descent failure. Do not compare policy performance until this physical check passes.

## Distinct later altitude change

The newer `isaac_viewpoint` pilot initially allowed learned vertical velocity and recorded a descent failure. Its planar version instead holds 1.2 m altitude with the low-level loop while learning horizontal velocity/yaw. That policy/control change is separate from the thrust submission fix and cannot compensate for missing physical thrust.

## Validation boundary

This synchronization is byte-for-byte with the inspected 5060 runtime. Local syntax/source consistency checks do not constitute a fresh Isaac Sim test. The 5060 has completed physical experiment records, but no claim is made that the exact step-26 symptom has already been retested on the 5070. Please report the loaded dependency path, hash, height trace and terminal reason after updating.
