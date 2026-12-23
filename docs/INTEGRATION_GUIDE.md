# Apply the shared experiment specifications

Keep your research code, main program, algorithm, model, training and evaluation entry points. Use the [common specification table](BENCHMARK_SPEC.md#common-specification-table) to align **experimental conditions**. Reuse the validated code and configuration below wherever their dependencies and interfaces fit your pipeline. The warehouse runner is also available as a reference for checking those conditions.

## 1. Assess compatibility before changing your pipeline

- Identify your actual program, config, checkpoint, observation inputs, action interface, and physics backend. Keep a pinned source revision and put new outputs in a fresh directory.
- Mark each shared condition **matches**, **adapter or config change**, **requires retraining**, or **research variant**. Start with sensor layout, units, frames, and what the policy can observe. Then compare action authority, dynamics, realized test cases, and scoring.
- Check whether an adapter preserves the information, units, and control authority your checkpoint expects. Changes to sensor ordering, channels, latency or visibility, action scaling, and dynamics can change policy behavior even if checkpoint shapes match.
- Bring substantial retraining costs or conflicts with a research objective to the group. Keep the current implementation reproducible while discussion is pending.

## 2. Inspect both revisions in separate worktrees

Run this from your research clone after the shared branch is published. Set `RESEARCH_BASE` to the branch or exact commit you use. A local branch includes your committed local work. Choose unused sibling directories and an unused integration branch name.

```bash
git status --short --branch
REPO_ROOT="$(git rev-parse --show-toplevel)"
git fetch origin refs/heads/feat/shared-benchmark:refs/remotes/origin/feat/shared-benchmark
SHARED_COMMIT="$(git rev-parse --verify 'origin/feat/shared-benchmark^{commit}')"

RESEARCH_BASE=origin/research/tsaiying-active-probe  # example; choose your own ref
BASE_COMMIT="$(git rev-parse --verify "${RESEARCH_BASE}^{commit}")"
REFERENCE_WT="$(dirname "$REPO_ROOT")/navrl-shared-reference"
INTEGRATION_WT="$(dirname "$REPO_ROOT")/navrl-common-spec-v1"

git worktree add --detach "$REFERENCE_WT" "$SHARED_COMMIT"
git worktree add -b integrate/common-spec-v1 "$INTEGRATION_WT" "$BASE_COMMIT"
git worktree list
git -C "$REFERENCE_WT" show HEAD:docs/BENCHMARK_SPEC.md
git -C "$INTEGRATION_WT" status --short --branch
```

Your existing research checkout stays open alongside the detached reference and writable integration worktrees. Give your coding agent the two new worktree paths and both commit IDs. If you already have the shared revision locally, resolve `feat/shared-benchmark` or the exact SHA in place of the remote ref. To refresh the example research ref first, use `git fetch origin refs/heads/research/tsaiying-active-probe:refs/remotes/origin/research/tsaiying-active-probe`. A worktree starts from a commit, so save any intended research edits on your own branch before using them as an integration base.

### Selective import and a minimal example

Run these examples from the integration worktree in the same shell. Choose the imports you need. Review the existing paths first. A restore replaces any same-path file present in the shared revision, including local edits. `--overlay` preserves research files that are absent from that revision. Where paths collide, inspect the reference worktree and bring the needed code into a research-owned module deliberately.

```bash
cd "$INTEGRATION_WT"
git status --short -- benchmark/
git ls-files -- benchmark/
```

Import the actual sensor and scenario helpers for a compatible PyTorch pipeline, add the velocity implementation and its sibling dependency, or import the coordinated configuration directory. These are independent examples, and the velocity example includes `layout.py` because `controllers.py` imports it.

```bash
# Sensor and scenario helpers
git restore --source="$SHARED_COMMIT" --worktree --overlay -- \
  benchmark/sensor.py benchmark/sensor_config.py benchmark/layout.py

# Minimal velocity-envelope adoption
git restore --source="$SHARED_COMMIT" --worktree --overlay -- benchmark/controllers.py benchmark/layout.py benchmark/config/limits/reference.yaml

# Optional full set of shared configuration groups
git restore --source="$SHARED_COMMIT" --worktree --overlay -- benchmark/config/

git status --short
git diff -- benchmark/
```

For the velocity example, read the imported limits YAML using your existing config loader. Bind `limit_velocity` at your existing flight-control boundary, after converting the requested action to world-frame velocity in m/s. Ensure `controllers.py` resolves the imported sibling `layout.py` rather than another package of that name. A command of `(2.0, 0.0, 0.8)` should reach flight control as approximately `(1.303840481, 0.0, 0.45)`. Confirm the whole checklist before calling a run canonical.

Worktree-only restore can create untracked files. Review them directly, then stage only the intended paths and review `git diff --cached`. Record the source paths and `SHARED_COMMIT` for imports, along with any adaptations. Prefer this approach when keeping your own main program, policy or environment. A full merge may make sense if your team intends to maintain the entire shared runner, environment and tooling in the research branch. Agree on that scope, review the dependency and path conflicts on a separate integration branch, and check the original research workflow and checkpoints before adopting the merge.

## 3. Shared component inventory

**Direct** means the file or named helper can be reused with the stated dependencies and input contract. **Adapt** means it needs plumbing or a coupled dependency set. **Reference** means it is useful as a comparison, example or diagnostic, or can be run intact for its original purpose.

| Repository-relative paths | Purpose and dependencies | Reuse and checkpoint implications |
| --- | --- | --- |
| `benchmark/config/benchmark.yaml` | Composes the shared configuration groups. Resolving it as written uses Hydra and OmegaConf. | **Direct** as a complete config set. A different config system can consume the same resolved values through an adapter. |
| `benchmark/config/sensor/reference.yaml`, `benchmark/config/information/reference.yaml` | Geometry, range, sensing protocol and information-setting defaults. The runner validates the canonical ray grid and slot capacity. Information metadata documents assumptions, with enforcement in the applicable sensor or method. | **Direct** values, **adapt** enforcement and observation packing. Changes to visibility, ordering, features or privileges may alter behavior or require retraining even when tensor shapes stay the same. |
| `benchmark/config/limits/reference.yaml`, `benchmark/config/simulation/reference.yaml` | World-velocity envelope and simulator/timing settings used by the runner and environment. | **Direct** values, **adapt** application at the action and physics boundaries. Different command saturation or time bases can change trained behavior. |
| `benchmark/config/scenario/reference.yaml`, `benchmark/config/evaluation/reference.yaml` | Warehouse geometry, scripted motion and terminal thresholds, plus the pilot seeds and evaluation defaults. Uses the realized case bank, reset and scoring wired by the runner and warehouse. | **Direct** data, **adapt** scene creation, reset and metric mapping. Eval-only changes do not alter checkpoint structure. They can shift the task distribution and comparability. |
| `benchmark/config/rule/reference.yaml` | Settings for the reference rule policy and its candidate commands. | **Reference** for other methods. Use with the matching rule controller, without imposing its discrete candidates on learned policies. |
| `benchmark/sensor.py`, `benchmark/sensor_config.py` | LiDAR grid validation and generation, yaw rotation, AABB intersections, nearest-hit depth, dynamic visibility and PPO depth packing. `sense` expects world ray inputs, static hit distances and a batch of moving boxes with the shared width. `legacy_depth` checks the azimuth and elevation mapping against the PPO grid. | **Direct** ray and geometry helpers on matching tensors. **Adapt** input/output binding to the simulator and the actor. Compare depth encoding, feature layout and visibility before running old weights. |
| `benchmark/layout.py` | Swept segment-box tests, obstacle motion and terminal predicates. The math helpers use PyTorch tensors. `configure` populates module globals from the shared config. | **Direct** math helpers. **Adapt** configuration and imports for environment reuse. Configure before importing `warehouse_env.py` and avoid rebinding the globals to another active scene. Scenario or terminal changes affect evaluation comparisons and may affect the training distribution. |
| `benchmark/controllers.py` | PyTorch velocity clamp and reference rule policy. Imports sibling `layout`. `RuleController` also needs configured layout and matching observation fields. | **Direct** clamp with its sibling import and world-velocity contract. **Reference** rule policy unless adopting that exact method. Compare applied commands before treating a checkpoint as behaviorally compatible. |
| `benchmark/navrl_visibility.py` | Historical visibility adapter using simulator state, the legacy center-based mask, PyTorch, Isaac Lab ray casting, Warp and the NavRL `utils` module. | **Adapt** only for a matching historical environment and actor input contract. For canonical nearest-ray visibility reuse `benchmark/sensor.py`. Moving between these protocols can change policy inputs without changing tensor sizes. |
| `benchmark/reference_env.py`, `benchmark/warehouse_env.py` | Base NavRL environment and concrete warehouse with scene, reset, motion, sensing and scoring. Requires started Kit, Isaac Lab, staged OmniDrones, PyTorch, NumPy, einops, TensorDict, TorchRL, the training `utils.py` and the shared helpers/config. | **Adapt** as a coupled environment for the matching single-UAV task. A member can keep their main program and instantiate the environment with the same setup order. Multi-UAV or different simulator code can reuse the pure helpers and case data. A previously trained policy may need fine-tuning or retraining after an environment change. |
| `benchmark/run.py` | Composes benchmark/training configs, prepares imports, replays case banks, dispatches methods, writes episodes and aggregates evaluation results. Depends on the paired environment and runtime above, Hydra/OmegaConf and the matching training config and policy utilities. | **Reference** as a runnable evaluator. The evaluation loop is coupled to the simulator and CLI. For your own main, reuse `layout.episode_outcomes` and match the case and scoring/output definitions. Checkpoint loading here follows the reference policy contract. |
| `benchmark/reference_ppo.py` | Reference PPO architecture and loader-facing policy. Uses PyTorch, TorchRL, TensorDict, einops and NavRL training utilities/config. | **Reference**, directly usable with the matching architecture and inputs. An unrelated PPO checkpoint needs its original model and loader. Historical weights on canonical observations are a zero-shot transfer. |
| `examples/__init__.py`, `examples/benchmark_controller.py` | Package marker and a runnable factory/reset/action example for the shared runner. Uses the runner’s config and canonical observation dictionary. | **Reference** for an optional adapter. No checkpoint needed for the example. |
| `benchmark/test_protocol.py`, `benchmark/test_policy.py` | CPU contract checks with PyTorch and shared helpers. The policy test also uses Hydra, TorchRL, TensorDict, NavRL utilities and the bundled `quick-demos/ckpts/navrl_checkpoint.pt`. | **Direct** checks from the intact reference worktree. **Adapt** fixtures to verify your binding and actual checkpoint. The reference policy test establishes neither your loader compatibility nor physical flight. |

### Simulator and runtime dependency sets

| Repository-relative paths | Purpose and dependencies | Reuse and checkpoint implications |
| --- | --- | --- |
| `benchmark/requirements-config.txt` | Pinned Hydra, OmegaConf, and parser dependencies for CPU configuration validation. The native runtime requirements include this file. | **Direct** in an independent Python environment or an existing compatible benchmark runtime. |
| `isaac-training/training/cfg/train.yaml`, `isaac-training/training/cfg/drone.yaml`, `isaac-training/training/cfg/ppo.yaml`, `isaac-training/training/cfg/wm.yaml`, `isaac-training/training/cfg/sim.yaml`, `isaac-training/training/scripts/utils.py` | Existing Hydra composition and NavRL math/model utilities. The runner binds the intended utilities as `utils`. | **Adapt** the imports when keeping your own main. Reuse the reference policy settings only for matching weights. Preserve your existing model and training config otherwise. |
| `isaac-training/third_party/OmniDrones/` plus `benchmark/compat/isaac-training/third_party/OmniDrones/` | Vendored library and Isaac Sim 5.1 / Isaac Lab 2.3.2 overlay. The launcher stages the base and then the overlay. Directly relevant actuator, robot and controller files are listed below. | **Adapt** as a dependency set. Keep the import order, assets and verified actuator with matching simulator views. Copying just the corrected file into a different backend requires an audit of force submission and an actual flight check. Correcting dynamics can change behaviors learned with another backend. |
| `scripts/navrl_benchmark.sh` | Bash reference launcher for the benchmark, runtime selection, overlay staging and Python paths. Needs both trees above and the configured Kit or Python environment. | **Direct** for the reference runner with the full tree. Use it as a **reference** for staging if your own main already runs under Kit. Record the runtime and effective imported actuator for comparability. |
| `scripts/setup_benchmark_env.sh`, `benchmark/requirements.txt`, `benchmark/constraints-linux-x86_64.txt`, `benchmark/build-constraints.txt` | Optional native provisioning set for Linux x86_64, Python 3.11, uv, pinned packages and Isaac Lab sources. | **Direct** only for that optional setup. Use an existing working runtime when compatible. See the verification report for limits of native simulator testing. Checkpoints still need their original architecture and compatible runtime imports. |
| `scripts/docker_validation_common.sh`, `scripts/validate_docker_kit_admin.sh`, `scripts/validate_docker_benchmark_admin.sh`, `scripts/setup_docker_admin.sh`, `scripts/migrate_nvidia_r580_admin.sh`, `scripts/rollback_nvidia_r615_admin.sh`, `docs/DOCKER_VALIDATION_RUNBOOK.md` | Administrator validation and host deployment/maintenance procedures for Docker, Kit, GPU access and drivers. | **Reference** for host operators. Ordinary research programs have no dependency on these scripts. Use existing runtime permissions. Changes to the host stack call for separate runtime verification. |

<details>
<summary>Exact Hummingbird dependency and compatibility overlay paths</summary>

The base files supply the drone definition, USD and physical parameters, rotor model, Lee controller and velocity transform. The overlay supplies the verified multirotor force submission from `6b761c7`, supporting robot, view and simulator compatibility code, and shims for other OmniDrones task imports. The five warehouse smoke cases validate the Hummingbird path. Treat the other task shims as compatibility support and validate any other task separately.

```text
isaac-training/third_party/OmniDrones/omni_drones/robots/drone/hummingbird.py
isaac-training/third_party/OmniDrones/omni_drones/robots/assets/usd/hummingbird.usd
isaac-training/third_party/OmniDrones/omni_drones/robots/assets/usd/hummingbird.yaml
isaac-training/third_party/OmniDrones/omni_drones/actuators/rotor_group.py
isaac-training/third_party/OmniDrones/omni_drones/controllers/lee_position_controller.py
isaac-training/third_party/OmniDrones/omni_drones/controllers/cfg/lee_controller_hummingbird.yaml
isaac-training/third_party/OmniDrones/omni_drones/utils/torchrl/transforms.py

benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/inv_pendulum/inv_pendulum_fly_through.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/inv_pendulum/inv_pendulum_track.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/isaac_env.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/payload/payload_fly_through.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/payload/payload_hover.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/payload/payload_track.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/platform/platform_track.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/single/nav.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/single/track.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/single/trackV1.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/transport/transport_track.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/robots/config.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/robots/drone/dragon.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/robots/drone/multirotor.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/robots/robot.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/sensors/config.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/utils/torchrl/env.py
benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/views/__init__.py
```

</details>

The environment and evaluator share simulator startup, layout initialization and imports. For a different backend, reuse the tested sensor and layout functions and the shared data first.

Inspect the YAML defaults without starting Isaac Sim using an interpreter from [the Python setup instructions](#choose-a-benchmark-python-environment). This example selects the default shared native interpreter.

```bash
PYTHON=../runtimes/navrl-isaac51/.venv/bin/python
"$PYTHON" -B - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

with initialize_config_dir(config_dir=str(Path("benchmark/config").resolve()), version_base=None):
    print(OmegaConf.to_yaml(compose(config_name="benchmark"), resolve=True))
PY
```

Keep lateral movement or a fixed side-peek route in the method’s own controller. Declare any map prior or waypoint access. If the policy controls a sensor separately, record its mounting frame, degrees of freedom and limits, update timing, and which information reaches its actor. For multi-UAV or world-model work, declare agent count, per-agent limits, assignments, communication, interactions and collisions, prediction inputs, and per-agent and team success. Agree on a named comparison variant and paired conditions before combining its results with others.

## 4. Verify a minimal integration

1. Run the reference contract tests on a Python interpreter with PyTorch. From the platform checkout:

   ```bash
   PYTHON=../runtimes/navrl-isaac51/.venv/bin/python
   PYTHONPATH="$PWD/benchmark:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
     "$PYTHON" -B benchmark/test_protocol.py
   ```

2. Check the same cases in **your implementation**. At reset, log spawn, zero velocity, effective timestep, and a realized scenario. Check the 68 directions, 4 m boundary, opaque and transparent slot behavior, and velocity bounds. Include a known occlusion scene if you use the shared visibility rules. Verify terminal precedence and metric units on short synthetic episodes.
3. Use your main program’s evaluation or smoke mode with one fixed case and a short budget. Use seed 10000 or its realized bank for the canonical check. Save altitude and horizontal displacement along with commands, exits, and terminal flags. A 64-step smoke is capped independently of the 1,600-step task timeout. Full paired performance evaluation is separate.
4. Save the program and command, source commit and local diff if any, resolved config, scenario bank and train/test seeds, model/checkpoint hash, simulator and driver versions, dynamics source/hash, information settings, raw episodes, and summary. Group members should be able to rerun a specific case from those records.

For a **reference** headless smoke from an already approved, configured Kit session, use the original image’s Python launcher. Set up the pinned Isaac Lab imports for that session as described in the [Docker runbook](DOCKER_VALIDATION_RUNBOOK.md#bounded-r580-validation-suite). Set `RUNS_ROOT` to a writable persistent output directory outside the checkout.

```bash
: "${RUNS_ROOT:?Set RUNS_ROOT to a writable output directory outside the checkout}"
RUN_PARENT="$(mktemp -d "$RUNS_ROOT/navrl-smoke.XXXXXXXX")"
NAVRL_PYTHON=/isaac-sim/python.sh bash scripts/navrl_benchmark.sh smoke \
  --headless --shutdown-mode fast --output-dir "$RUN_PARENT/reference"
```

A host administrator can run the full reference validation suite from the repository root with `sudo bash scripts/validate_docker_benchmark_admin.sh`. The [verification report](VERIFICATION_REPORT.md#corrected-shared-benchmark-gpu-flight-smokes-2026-12-07) records the completed five-case run. A member’s normal workflow uses its own interpreter and main program, with existing host access.

## Checkpoint compatibility and retraining

1. Record and keep the original checkpoint and its working config. Using your existing loader, try a strict load into the unchanged architecture. Missing keys, unexpected keys, or shape mismatches identify a structural incompatibility. Record the error and affected tensors.
2. Compare what the policy receives and what the simulator applies before and after the change. Record shapes, ordering, units, frames, normalization, visibility and timing, action meaning and scaling, and the applied velocity limits. A successful load can still leave the policy with changed observations, actions, or dynamics.
3. If a conversion preserves the checkpoint’s input and output meaning, test it on a short fixed case and compare actor inputs and applied commands against the original. If the test instead changes the policy’s operating conditions, label any inference result as a **zero-shot transfer**. Report behavioral discrepancies and any cost of fine-tuning or retraining before changing the model or training it. Preserve the original pipeline for comparison.


## Optional reference controller adapter

[`examples/benchmark_controller.py`](../examples/benchmark_controller.py) implements the reference factory, per-episode `reset(seed=..., map_prior=...)`, and observation-to-world-velocity call. Import it with `--method examples.benchmark_controller:create` in the reference smoke above. The adapter accepts three finite velocity components. Set per-method keys with `--override method.<key>=<value>`. The observation shapes are in [the specification](BENCHMARK_SPEC.md#observation-interfaces-and-current-limitations).

The reference evaluator accepts `--scenario-bank <file>` and saves `benchmark.yaml`, `resolved.yaml`, `runtime.json`, `scenario_bank.json`, and `episodes.json`. Full `eval` also writes `summary.json`. The existing PPO checkpoint requires the reference policy structure. Canonical input to historical weights is a zero-shot check. Use only trusted checkpoints.

For runtime installation and portability, see the [Docker runbook](DOCKER_VALIDATION_RUNBOOK.md). The optional native installer is [`scripts/setup_benchmark_env.sh`](../scripts/setup_benchmark_env.sh). Native simulator execution has separate verification limits; check imports and simulator startup in the chosen environment before relying on it.

## Sensor ablations with YAML profiles

Run from the repository root with the configuration interpreter described below. `--config` takes the name of a top-level YAML file under `benchmark/config/`, without the extension. The default is `benchmark`. To author a research profile, inherit `benchmark` through Hydra, put `_self_` last in the defaults list, and set your sensor values in the same file. See the [360° profile](../benchmark/config/research_360.yaml). An explicit `--scenario` replaces the Hydra scenario selection. Each `--override key=value` applies after composition.

```bash
"$NAVRL_CONFIG_PY" -B benchmark/run.py validate --scenario warehouse_single
"$NAVRL_CONFIG_PY" -B benchmark/run.py validate --config research_160 --scenario warehouse_single
"$NAVRL_CONFIG_PY" -B benchmark/run.py validate --config research_360 --scenario warehouse_single
"$NAVRL_CONFIG_PY" -B benchmark/run.py validate --config research_360 --scenario warehouse_single \
  --override 'sensor.horizontal=[-180,180,5]' --override sensor.max_range=6
```

| Profile | Azimuths | Native depth and hit shape | Rays |
| --- | --- | --- | --- |
| `benchmark`, `research_160` | −80° to +80° in 10° increments | (17, 4) | 68 |
| `research_360` | −180° to +170° in 10° increments | (36, 4) | 144 |

`sensor.horizontal` takes `[start, stop, interval]` in degrees. The positive interval must divide the span, which can be up to 360°. Partial fans include the last angle. Full circles omit the final angle because it duplicates the first. `sensor.vertical` takes increasing angles strictly between −90° and +90°. `sensor.max_range` takes a positive finite distance in meters. All research profiles use opaque nearest-surface sensing and five dynamic slots.

Local controller factories use the existing interface. Research packets also include `azimuth_deg` and `elevation_deg`, one float32 tensor per depth axis in the sensor frame. The same fields reach shared mission allocators. Controllers with fixed observation sizes should validate their inputs. The reference PPO adapter supports both example profiles via its 36 × 4 input. It requires distinct azimuth samples aligned to the 10° bins and the original elevations `[-10, 0, 10, 20]` in order. For other grids, supply a compatible policy through `--method module:factory`. Running the existing checkpoint with a new ray grid is a zero-shot transfer.

`validate` prints the sensor dimensions and `evaluation_type`. Runs with an output directory save the resolved profile in `benchmark.yaml`, runtime settings in `resolved.yaml`, and the profile name, sensor metadata and evaluation type in `runtime.json`. Both example research profiles use the `custom_experiment` label. The runner labels canonical benchmark settings `canonical_benchmark` and marks the existing historical and other reference comparison variants `legacy_variant`. The protocol field describes the sensing implementation. Research profiles use `protocol: canonical`.

For bounded simulator checks, run these commands in the configured Isaac Sim container from the repository root. Set `RUNS_ROOT` to a writable directory outside the checkout.

```bash
RUN_PARENT="$(mktemp -d "$RUNS_ROOT/navrl-fov.XXXXXXXX")"
for profile in research_160 research_360; do
  NAVRL_PYTHON=/isaac-sim/python.sh bash scripts/navrl_benchmark.sh smoke \
    --config "$profile" --scenario warehouse_single --headless --shutdown-mode fast \
    --output-dir "$RUN_PARENT/$profile"
done
```

## Choose a benchmark Python environment

`validate` needs Hydra and OmegaConf and their parser dependencies. It exits before importing PyTorch or Isaac Sim. The original shared runner already used Hydra and OmegaConf for config composition. Figure generation uses Matplotlib, and the policy and scenario contract tests use the PyTorch stack. Those packages were already declared in the [native benchmark requirements](../benchmark/requirements.txt). OpenUSD and PhysX bindings used by peer sensing and contact reporting come from Isaac Sim.

**Existing native benchmark environment.** Run from the repository root. The default workspace layout puts the interpreter one level above this checkout. If your runtime is elsewhere, use its `.venv/bin/python` path.

```bash
NAVRL_CONFIG_PY="$PWD/../runtimes/navrl-isaac51/.venv/bin/python"
"$NAVRL_CONFIG_PY" -B -c 'import sys, hydra, omegaconf; print(sys.executable, hydra.__version__, omegaconf.__version__)'
"$NAVRL_CONFIG_PY" -B benchmark/run.py validate --scenario warehouse_multi
```

**Existing benchmark Docker image.** In the configured container at the repository root, use its packaged Kit Python. Keep the image's installed versions.

```bash
NAVRL_PYTHON=/isaac-sim/python.sh bash scripts/navrl_benchmark.sh validate --scenario warehouse_multi
```

**New checkout for configuration work.** Use Python 3.11 with `venv` available. These commands create a separate environment outside the checkout and install the [configuration requirements](../benchmark/requirements-config.txt) there.

```bash
NAVRL_CONFIG_VENV="$PWD/../runtimes/navrl-config"
python3.11 -m venv "$NAVRL_CONFIG_VENV"
NAVRL_CONFIG_PY="$NAVRL_CONFIG_VENV/bin/python"
"$NAVRL_CONFIG_PY" -m pip install -r benchmark/requirements-config.txt
"$NAVRL_CONFIG_PY" -B benchmark/run.py validate --scenario warehouse_multi
```

If your machine has uv and lacks Python 3.11, use uv for both steps in the separate environment.

```bash
NAVRL_CONFIG_VENV="$PWD/../runtimes/navrl-config"
uv venv --python 3.11.13 "$NAVRL_CONFIG_VENV"
uv pip install --python "$NAVRL_CONFIG_VENV/bin/python" -r benchmark/requirements-config.txt
"$NAVRL_CONFIG_VENV/bin/python" -B benchmark/run.py validate --scenario warehouse_multi
```

**New checkout for simulation.** Use the group's original Isaac Sim 5.1 image and pinned Isaac Lab source. The [Docker runbook](DOCKER_VALIDATION_RUNBOOK.md#administrator-setup-script) gives the administrator commands for importing and validating the image, and the [mission runtime commands](#run-an-opt-in-shared-mission) use that image as provisioned. For an optional native setup on Linux x86-64, install uv for your account and provision a fresh prefix. This installer installs the pinned GPU wheels and registers the pinned Isaac Lab sources. Existing prefixes marked `ready` only receive a read-only `pip check` when the setup script is rerun.

```bash
NAVRL_NATIVE_RUNTIME="$PWD/../runtimes/navrl-isaac51"
# Choose a fresh path if the default prefix is already in use.
bash scripts/setup_benchmark_env.sh --runtime "$NAVRL_NATIVE_RUNTIME"
NAVRL_PYTHON="$NAVRL_NATIVE_RUNTIME/.venv/bin/python" \
  bash scripts/navrl_benchmark.sh validate --scenario warehouse_multi
NAVRL_PYTHON="$NAVRL_NATIVE_RUNTIME/.venv/bin/python" \
  bash scripts/navrl_benchmark.sh check --headless --shutdown-mode fast
```

Native configuration validation and the Docker flight checks have separate verification records. The native bootstrap now declares the overlay's existing `tqdm` import and registers `isaaclab_contrib` alongside the other pinned sources for fresh setups. Full native simulator startup still requires a runtime smoke check. [Verification report](VERIFICATION_REPORT.md#benchmark-python-dependency-audit)

## Run an opt-in shared mission

Run from the repository root using the configuration interpreter selected [above](#choose-a-benchmark-python-environment). Set `NAVRL_CONFIG_PY` to that interpreter. These commands perform configuration checks on CPU.

```bash
for preset in open_single warehouse_single open_multi warehouse_multi; do
  "$NAVRL_CONFIG_PY" -B benchmark/run.py validate --scenario "$preset"
done

"$NAVRL_CONFIG_PY" -B benchmark/run.py validate --scenario open_single \
  --override scenario.layout=warehouse --override scenario.num_controlled_uavs=4 \
  --override scenario.num_scripted_obstacles=5 --override scenario.num_stations=8 \
  --override scenario.return_to_base=true --override scenario.max_episode_time_s=120
```

For runtime checks, use the original Isaac Sim 5.1 image with the pinned Isaac Lab imports, following the [Docker runbook](DOCKER_VALIDATION_RUNBOOK.md#bounded-r580-validation-suite). In that configured Kit session, run the following from the repository root. Use a writable results directory outside the checkout.

```bash
export NAVRL_PYTHON=/isaac-sim/python.sh
RUN_PARENT="$(mktemp -d /tmp/navrl-shared.XXXXXXXX)"
for preset in open_single warehouse_single open_multi warehouse_multi; do
  bash scripts/navrl_benchmark.sh init --scenario "$preset" --headless \
    --shutdown-mode fast --output-dir "$RUN_PARENT/${preset}-init"
  bash scripts/navrl_benchmark.sh smoke --scenario "$preset" --headless \
    --shutdown-mode fast --output-dir "$RUN_PARENT/${preset}-smoke"
done
bash scripts/navrl_benchmark.sh init --scenario open_multi --verify-peer-contact \
  --headless --shutdown-mode fast --output-dir "$RUN_PARENT/open_multi-contact"
bash scripts/navrl_benchmark.sh smoke --headless --shutdown-mode fast \
  --output-dir "$RUN_PARENT/reference"
bash scripts/navrl_benchmark.sh smoke --scenario warehouse_single --method ppo \
  --checkpoint quick-demos/ckpts/navrl_checkpoint.pt --headless --shutdown-mode fast \
  --output-dir "$RUN_PARENT/warehouse-single-ppo"
```

`init` builds the scene and verifies reset. The explicit contact probe takes one step from separated bases, then positions two UAVs so only rotor bodies overlap and checks that contact terminates the episode. Require `NAVRL_PEER_CONTACT_PASS` and a successful process exit for the probe. A plain `smoke` uses seed 10000 and at most 64 physics ticks. Single-UAV, single-station smokes exercise the example controller by default. Team smokes without an allocator hold at the bases to exercise flight control, visibility and contact reporting. A smoke cap is not a mission timeout. None of these checks establishes complete mission execution.

### Use a coordination policy

Pass `--allocator your_package.your_module:create`, where the factory accepts the method config dictionary and returns an independent instance for each UAV. Each instance has `reset(seed=..., map_prior=...)` and `__call__(view, observation)`. `view` is a `MissionView` with the 1-based UAV ID, own base, and immutable station snapshots. The observation is that UAV's opaque sensor packet. Return a station ID such as `S01`, `None` to hold, or `{"action": "return_to_base"}` to direct the UAV to its own base through the existing planner and local controller. The allocator can select a station again on a later call. Automatic return to base after the last service takes priority when the scenario requires it. Arrival at base uses a 3D distance strictly below 0.4 m between `observation['ego'][:3]` and `view.base`. Other UAVs' assigned stations and routes are absent from this interface. The allocator can use its own predictor from legal observation history.

For shared missions, both custom controllers and allocators receive `None` as `map_prior` by default. Add `--override information.map_prior=true` to pass the scenario's immutable `planner.NominalMap` to both reset hooks. Its `shelves` and `bounds` describe static geometry, with `expanded_shelves` available for clearance-aware planning. Open layouts have an empty shelf tuple. Use the same information setting across methods in a controlled comparison.

The coordination group's duration list was unavailable. When the group supplies it, set `DURATIONS_YAML` to the approved 12-number YAML list in S01–S12 order, and `ALLOCATOR` to its module and factory name. This example evaluates just one seed.

```bash
: "${DURATIONS_YAML:?Set the approved per-station YAML list}"
: "${ALLOCATOR:?Set the coordination policy module:factory}"
bash scripts/navrl_benchmark.sh eval --scenario warehouse_multi --allocator "$ALLOCATOR" \
  --override "scenario.station_service_durations_s=$DURATIONS_YAML" \
  --override 'evaluation.seeds=[10000]' --headless --shutdown-mode fast \
  --output-dir "$RUN_PARENT/warehouse-multi-mission"
```

### Use a navigation policy

The local factory and reset hook have the existing custom-controller signatures. Use `--method your_package.your_module:create` to replace the example local policy. Each call receives the policy's own `ego`, `depth`, `hit`, `dynamic`, `dynamic_valid`, and the current world XYZ `goal` or waypoint. Return three finite world-frame velocity values in m/s. The runner applies the shared velocity envelope and Lee controller. History can be kept inside the per-UAV instance. PPO inference uses `--method ppo --checkpoint PATH` with a strict checkpoint load and per-UAV feature packing. The adapter can change performance through visibility and goal geometry without changing checkpoint keys or action dimensions. The shared mission runner is an evaluator. Its TorchRL reward field is a zero placeholder, and legacy training programs retain their reward and observation contracts.

For a research policy trained to steer its heading, shared mission controllers may also return `{"velocity": velocity_xyz, "target_yaw": yaw_radians}`. The runner passes each UAV's heading target to Lee independently. Velocity-only controllers and idle UAVs use their measured heading. A heading-enabled evaluation is a named research variant. Record the policy's yaw-rate and heading-target limits with the checkpoint and include the same control authority in the compared methods.

The global planner can also be imported as `planner.GlobalPlanner` by either group. Its constructor takes a `NominalMap`, and `plan(position, destination)` returns world XYZ waypoints. For standalone use, expose the planner only to nominal static data. Plan again when the destination changes, and handle an explicit planning error if an endpoint or path falls outside nominal clearance. The local policy can use an independent predictor from its permitted sensor history. Use the [benchmark specification](BENCHMARK_SPEC.md#opt-in-shared-missions) for field meanings, coordinates, and information policy.
