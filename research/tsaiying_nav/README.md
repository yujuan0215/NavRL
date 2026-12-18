# tsaiying navigation policy on the shared benchmark

Research-owned adapter and configuration for running tsaiying's NavRL PPO checkpoints through the shared
runners. Branch `integrate/tsaiying-nav-shared-v1`, based on shared commit
`384d6bcc4863e8d7c192d4ba9691f5e553488fbc`. No shared file is modified; every change is a new file.

| Path | Purpose |
| --- | --- |
| `adapter.py` | `--method research.tsaiying_nav.adapter:create` factory. One instance per UAV; per-goal state only. |
| `policy_io.py` | Observation packing and action decoding of the checkpoint contract (no Isaac imports). |
| `test_adapter.py` | CPU checks: packing/decoding equal the training formulas, goal updates, per-UAV state, strict load, configs. |
| `run_shared.sh` | Runs `scripts/navrl_benchmark.sh` in a fresh container of the verified Isaac Sim 5.1 image. |
| `junction_ppo/` | Unchanged copy of the training/evaluation code that produced the checkpoints (single junction, 160°). |
| `../../benchmark/config/method/tsaiying_nav.yaml` | Adapter defaults (also the keys accepted by `--override method.<key>=...`). |
| `../../benchmark/config/scenario/tsaiying_s0.yaml` | S0 variant: `open_single` plus the five scripted UAVs (no shelf occlusion). |
| `../../benchmark/config/tsaiying_nav_s0.yaml`, `tsaiying_nav_s1.yaml` | Experiment configs (canonical groups + method + scenario) for research pipelines. |

`run.py --scenario` only accepts the four presets, and `num_scripted_obstacles` only accepts 0 or 5, so the shared
runner reaches this S0 through an override on `open_single`. The experiment YAMLs are for research programs that compose a config by
name (`compose(config_name='tsaiying_nav_s0')`).

## Checkpoint contract and compatibility

| Item | Checkpoint (junction PPO) | Shared interface | Status |
| --- | --- | --- | --- |
| Architecture | NavRL PPO (`reference_ppo.py`, whitespace-only diff) | same class | matches |
| `state` | 8 NavRL goal-frame features + cos/sin yaw = 10 | `ppo` path packs 8 | adapter (strict load into `--method ppo` fails: size mismatch) |
| LiDAR | `legacy_depth` of canonical 17×4 depth → 36×4 | same function | matches |
| Dynamic slots | canonical opaque 5×10, goal frame | same packing (`ppo_inputs`) | matches |
| Goal frame | fixed at the assigned goal (`target_dir`) | `ppo` path recomputes per step | adapter keeps it per goal (`direction_mode`) |
| Actor/critic inputs | shared feature extractor on canonical opaque inputs | canonical opaque | matches; reward used simulator truth (allowed) |
| Action | goal-frame vx·1.2, vy·0.8, absolute heading target ·0.5·π rad, altitude hold 1.5·(1.2−z) | world XYZ m/s, Lee holds yaw | adapter for XYZ; **yaw request cannot be applied** |
| Velocity limits | horizontal norm 1.3038, vertical 0.45 | same | matches |
| Timing | 62 Hz, one action per tick | same | matches |
| Training task | start (−4.4, 0) → goal (−0.5, 0), one crossing mover, 768 ticks | full warehouse, A* waypoints, 5 movers | **re-evaluation and retraining required** |

The yaw request is logged (`controller.last_yaw_target`) and dropped (Lee holds the +x start heading). The original `fixed_yaw` condition forced a2 = 0, i.e. heading target 0, which is the same as holding the +x heading, and is the condition of the
original research evaluation. Results through this adapter are zero-shot transfer, not the trained operating point.

## Commands (5060, from a staged full checkout)

```bash
# CPU checks (pass real checkpoints to strictly load and run them once)
PYTHONPATH="$PWD:$PWD/benchmark" /isaac-sim/python.sh -B research/tsaiying_nav/test_adapter.py /path/policy.pt

# warehouse_single (S1) smoke, 64 ticks, seed 10000
bash research/tsaiying_nav/run_shared.sh ~/tsaiying-nav-integration/runs/s1_smoke /path/policy.pt smoke \
  --scenario warehouse_single

# S0 (open layout, five scripted UAVs), one-seed episode
bash research/tsaiying_nav/run_shared.sh ~/tsaiying-nav-integration/runs/s0_eval /path/policy.pt eval \
  --scenario open_single --override scenario.num_scripted_obstacles=5 --override 'evaluation.seeds=[10000]'
```

Inside an already configured Kit session the equivalent shared-runner call is

```bash
NAVRL_PYTHON=/isaac-sim/python.sh bash scripts/navrl_benchmark.sh smoke --scenario warehouse_single \
  --method research.tsaiying_nav.adapter:create --override method.checkpoint=/path/policy.pt \
  --headless --shutdown-mode fast --output-dir "$RUNS_ROOT/s1-smoke"
```

## warehouse_multi

The factory already returns an independent instance per UAV; `goal` updates from the A* waypoint follower and
the allocator reset the per-goal frame. Blockers before a meaningful multi-UAV run:

1. Yaw: all UAVs start at identity yaw and the shared interface cannot turn them. With a 160° FOV a UAV flying
   toward −x (B04, or any return leg) is blind in its direction of travel. Needs a group decision (see below).
2. Peers appear in the dynamic slots as moving boxes with peer dimensions; the checkpoint never saw peers.
3. An allocator and the approved station durations are required by `eval` for four UAVs / twelve stations.

## Proposed shared change for group discussion

An optional per-UAV yaw command in the local-method interface (for example `__call__` may return
`(velocity_xyz, target_yaw)` or a `yaw_target`), passed to the Lee controller's `target_yaw`, with a declared rate
limit. Without it, methods that steer their sensor can only be compared in a research launcher, as the RQ1
`run_s1_shared.py` already does.
