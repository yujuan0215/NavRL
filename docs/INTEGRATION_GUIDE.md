# Integrate a navigation method

Run commands from the repository root with the native runtime activated as shown in the README. The group's original Docker image is the recommended headless validation runtime. Its administrator suite runs the built-in rule controller, the custom example, both PPO protocols, and transparent sensing. The suite is a smoke test entry point. See the [Docker runbook](DOCKER_VALIDATION_RUNBOOK.md#bounded-r580-validation-suite) for the validated launch setup and shared-account deployment status. The benchmark owns the Hummingbird, warehouse, sensing, physics clock, controller transform, seed replay, and metrics.

```bash
RUNS="$(dirname "$PWD")/runs"
bash scripts/navrl_benchmark.sh smoke --method examples.benchmark_controller:create
bash scripts/navrl_benchmark.sh eval --method examples.benchmark_controller:create \
  --override method.speed=0.7 --output-dir "$RUNS/custom-pilot"
bash scripts/navrl_benchmark.sh eval --method reactive_dwa --output-dir "$RUNS/rule-pilot"
```

The factory takes a dictionary of method settings. Return an object with `reset(seed=..., map_prior=...)` and `__call__(observation)`. The runner constructs a fresh controller and calls reset every episode. `map_prior` is either the static shelf geometry or `None`. Observation tensors are on the simulator device. See the [observation contract](BENCHMARK_SPEC.md#observations) for indices and units. Return three finite world-frame velocities. The runner applies the shared limits and converts velocity to motor commands. Port rule logic to this interface using depth and the hit mask to reconstruct returns, and dynamic rows only where valid. Keep method tuning in `method.*` overrides.

```bash
bash scripts/navrl_benchmark.sh smoke --method ppo --checkpoint quick-demos/ckpts/navrl_checkpoint.pt
bash scripts/navrl_benchmark.sh smoke --method ppo --checkpoint quick-demos/ckpts/navrl_checkpoint.pt \
  --override protocol=historical
bash scripts/navrl_benchmark.sh smoke --method peek_dwa --override information.map_prior=true
bash scripts/navrl_benchmark.sh smoke --override sensor.condition=transparent_dynamic
```

Use a method adapter for policies with a different observation representation. The bundled PPO adapter accepts checkpoints that strictly match historical PPO weights. Use only trusted checkpoints. Canonical inputs to those weights are zero-shot transfer. Additional information access must be declared under `information.additional`. The controller interface supplies approved observation data and is not an isolation boundary for arbitrary Python.

The evaluator writes `benchmark.yaml`, `resolved.yaml`, `runtime.json`, `scenario_bank.json`, `episodes.json`, and, for `eval` runs, `summary.json`. Use a new output directory each run. Pass `--scenario-bank /path/to/scenario_bank.json` to replay phases and frequencies, or supply `--override 'evaluation.seeds=[20000,20001]'` for a different pilot. Use identical scenario banks and information settings to compare methods. A smoke run uses one seed and at most 64 steps. Its outcome is a startup and integration check.

For another machine, choose a runtime path when installing and launching. Rebuild into a new prefix and run the verification commands there before switching. Install under the account intended to own the runtime. Use `NAVRL_SHARED_GROUP=rpl_shared` during setup when the runtime should be group-readable. Choose the visible GPU with `NAVRL_GPU` if needed. Keep CUDA toolkit installation separate from the runtime wheels. Isaac Sim 5.1 owns the simulator ABI, and older Torch or arbitrary Warp upgrades can break Blackwell support or sensor initialization.

The optional native stack uses Python 3.11.13, Isaac Sim 5.1.0, Isaac Lab 2.3.2 at `37ddf626871758333d6ed89cf64ad702aef127d0`, PyTorch 2.7.0 with CUDA 12.8 wheels, TorchRL 0.9.1, and TensorDict 0.9.0. The installer exposes the pinned Lab source through the environment and excludes Lab's optional livestream stack. The benchmark's local GUI uses the Isaac Sim GUI package. On the lab machine, the owner can create `runtimes/` with setgid group access as shown in the verification report.

If setup previously stopped at the final `pip check` because of `wheel 0.48.0`, rerun the same setup command with the same runtime path. The installer reuses the interpreter, packages, and Isaac Lab checkout. It removes the standalone `wheel` tool left by the old seeded bootstrap and keeps Isaac Sim's required `packaging==23.0`. New virtual environments are created without seeding and bootstrap only the pinned pip. Builds still use isolated build dependencies.

The installer checks that `navrl_isaaclab.pth` exposes the expected checkout before marking the runtime ready. Verify the source path with `"$RUNTIME/.venv/bin/python" -I -c 'import isaaclab; print(isaaclab.__version__, isaaclab.__file__)'`. `pip show isaaclab` may report no distribution because Isaac Lab is loaded directly from source.
