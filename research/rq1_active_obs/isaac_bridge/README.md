# RQ1 policy on the shared benchmark (Isaac Sim)

Runs the RQ1 3D recurrent checkpoints (`runs_3d/` batch 3D-A, `runs_3d_b/` batch 3D-B v2; heading-locked `_fix` models only)
as a `--method module:factory` local policy in the shared `warehouse_single` mission of
`feat/shared-benchmark` @ 384d6bc, without modifying that branch. Results and discussion: `RESULTS.md` 7.14.

| File | Purpose |
|---|---|
| `rq1_adapter.py` | `create(config)` factory: shared packet -> observation (cfg `sensor="shared"`: direct copy of depth + slots; legacy: 194-d LiDAR conversion), 10 Hz GRU policy, 4-d action -> world XYZ velocity; cfg `z_bounds` (0.9, 1.5) -> `shared_env3d.alt_filter` on every vertical command |
| `run_rq1.py` | launcher reusing the shared `run.py` / `mission_runner.run_missions`; adds the `rq1_fov90` config and evaluator-side clearance / trajectory logging |
| `run_isaac.sh` | stages `git archive 384d6bc` + the two `benchmark/config/*rq1_fov90.yaml` files and runs a private `docker run --rm` container |
| `test_adapter.py` | host-side interface tests (strict load, observation parity vs `shared_env3d.py`, action, decision schedule) |
| `test_adapter_shared.py` | interface tests for `sensor="shared"` checkpoints: strict load, same-state parity vs `observe()` (160 / 90 deg), `alt_filter`, Isaac packet vs `observe()` (`run_rq1.py --dump-packets`) |
| `summarize_isaac.py` | tables from `../isaac_runs/` |

`bash run_isaac.sh NAME {smoke,eval} {rq1_fov90,benchmark} COND [--override ...]` writes `../isaac_runs/NAME/`.
Method keys: `method.checkpoint`, `method.goal_source` (`final` = S01, default; `runner` = planner waypoint),
`method.goal`; test only: `method.test_action=[ax,ay,az,w]`, `--dump-packets STRIDE`.
Batch 3D-B checkpoints: `RQ1_RUNS=<...>/runs_3d_b bash run_isaac.sh NAME eval benchmark s3p_lane_trig_fix_s0`.
Transfer gaps per run are listed in `rq1_run.json` (`transfer_gaps`).
