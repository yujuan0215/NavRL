# Apply the shared experiment specifications

Keep your research code, main program, algorithm, model, training and evaluation entry points. Use the [common specification table](BENCHMARK_SPEC.md#common-specification-table) to align **experimental conditions**. The warehouse runner is an optional reference for checking those conditions.

## 1. Assess compatibility before changing your pipeline

- Identify your actual program, config, checkpoint, observation inputs, action interface, and physics backend. Keep a pinned source revision and put new outputs in a fresh directory.
- Mark each shared condition **matches**, **adapter or config change**, **requires retraining**, or **research variant**. Start with sensor layout, units, frames, and what the policy can observe. Then compare action authority, dynamics, realized test cases, and scoring.
- Check whether an adapter preserves the information, units, and control authority your checkpoint expects. Changes to sensor ordering, channels, latency or visibility, action scaling, and dynamics can change policy behavior even if checkpoint shapes match.
- Bring substantial retraining costs or conflicts with a research objective to the group. Keep the current implementation reproducible while discussion is pending.

## 2. Reuse definitions through your own main program

| Need | Where to look | What to carry over |
| --- | --- | --- |
| Resolved defaults | [`benchmark/config/benchmark.yaml`](../benchmark/config/benchmark.yaml) and its per-topic YAMLs | Use the YAMLs as input or mirror their resolved values in your existing config. Keep any overrides in your experiment config and log the differences. |
| Sensing | [`benchmark/sensor.py`](../benchmark/sensor.py) and [`benchmark/reference_env.py`](../benchmark/reference_env.py) | Reuse or check the ray generation, yaw transform, and depth and moving-slot semantics. Use your simulator for static intersection distances. |
| Geometry and case replay | [`benchmark/layout.py`](../benchmark/layout.py) and [`benchmark/warehouse_env.py`](../benchmark/warehouse_env.py) | Reuse the scenario YAML, motion equation, swept tests, and terminal predicates. Replay saved phases and frequencies. This reference uses one UAV and five prescribed movers. |
| Flight | Hummingbird, Lee and the [corrected actuator files](BENCHMARK_SPEC.md#common-specification-table) | Check the actuator **actually imported** by your main program. Use the horizontal norm and vertical clamp in [`benchmark/controllers.py`](../benchmark/controllers.py), or enforce equivalent bounds at your flight-control interface. |
| Evaluation | [`benchmark/run.py`](../benchmark/run.py) | Use identical terminal precedence and denominators. Export equivalent episode records, including sampled clearances and outcome flags. |

Hydra users can inspect the YAML defaults without starting Isaac Sim. From the platform checkout, choose a Python environment with Hydra and OmegaConf.

```bash
PYTHON=python3
"$PYTHON" -B - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

with initialize_config_dir(config_dir=str(Path("benchmark/config").resolve()), version_base=None):
    print(OmegaConf.to_yaml(compose(config_name="benchmark"), resolve=True))
PY
```

Keep lateral movement or a fixed side-peek route in the method’s own controller. Declare any map prior or waypoint access. If the policy controls a sensor separately, record its mounting frame, degrees of freedom and limits, update timing, and which information reaches its actor. For multi-UAV or world-model work, declare agent count, per-agent limits, assignments, communication, interactions and collisions, prediction inputs, and per-agent and team success. Agree on a named comparison variant and paired conditions before combining its results with others.

## 3. Verify a minimal integration

1. Run the reference contract tests on a Python interpreter with PyTorch. From the platform checkout:

   ```bash
   PYTHON=python3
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

## Optional reference controller adapter

[`examples/benchmark_controller.py`](../examples/benchmark_controller.py) implements the reference factory, per-episode `reset(seed=..., map_prior=...)`, and observation-to-world-velocity call. Import it with `--method examples.benchmark_controller:create` in the reference smoke above. The adapter accepts three finite velocity components. Set per-method keys with `--override method.<key>=<value>`. The observation shapes are in [the specification](BENCHMARK_SPEC.md#observation-interfaces-and-current-limitations).

The reference evaluator accepts `--scenario-bank <file>` and saves `benchmark.yaml`, `resolved.yaml`, `runtime.json`, `scenario_bank.json`, and `episodes.json`. Full `eval` also writes `summary.json`. The existing PPO checkpoint requires the reference policy structure. Canonical input to historical weights is a zero-shot check. Use only trusted checkpoints.

For runtime installation and portability, see the [Docker runbook](DOCKER_VALIDATION_RUNBOOK.md). The optional native installer is [`scripts/setup_benchmark_env.sh`](../scripts/setup_benchmark_env.sh). Native simulator execution has separate verification limits; check imports and simulator startup in the chosen environment before relying on it.
