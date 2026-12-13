# RQ1 policy on the shared benchmark (Isaac Sim)

Runs the RQ1 3D recurrent checkpoints (`runs_3d/<cond>_s<seed>/policy.pt`, heading-locked `_fix` models only)
as a `--method module:factory` local policy in the shared `warehouse_single` mission of
`feat/shared-benchmark` @ 384d6bc, without modifying that branch. Results and discussion: `RESULTS.md` 7.14.

| File | Purpose |
|---|---|
| `rq1_adapter.py` | `create(config)` factory: shared packet -> 194-d observation, 10 Hz GRU policy, 4-d action -> world XYZ velocity |
| `run_rq1.py` | launcher reusing the shared `run.py` / `mission_runner.run_missions`; adds the `rq1_fov90` config and evaluator-side clearance / trajectory logging |
| `run_isaac.sh` | stages `git archive 384d6bc` + the two `benchmark/config/*rq1_fov90.yaml` files and runs a private `docker run --rm` container |
| `test_adapter.py` | host-side interface tests (strict load, observation parity vs `shared_env3d.py`, action, decision schedule) |
| `summarize_isaac.py` | tables from `../isaac_runs/` |

`bash run_isaac.sh NAME {smoke,eval} {rq1_fov90,benchmark} COND [--override ...]` writes `../isaac_runs/NAME/`.
Method keys: `method.checkpoint`, `method.goal_source` (`final` = S01, default; `runner` = planner waypoint),
`method.goal`. All runs are zero-shot transfers (see `rq1_run.json` in each output).
