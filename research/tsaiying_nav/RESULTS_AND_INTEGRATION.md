# tsaiying nav (NavRL PPO) — results so far and how to plug it into the rest of the project

Branch: `integrate/tsaiying-nav-shared-v1` (based on shared commit `384d6bc`). Nothing on `feat/shared-benchmark` was changed.
yujuan's navigation results live on a different branch: `integrate/rq1-shared-v1` (see `research/rq1_active_obs/RESULTS.md`, sections 7.16–7.20).
Checkpoints are NOT in git. They are on the 5060 host under `~/tsaiying-nav-integration/train/` (best so far: `best_so_far/s0_cur_lr1e4_stage3_100k.pt`).

## Results (shared runner, seeds 10000–10011 unless noted; S0 = open_single + 5 scripted UAVs; height fixed 1.2 m, yaw held)
| Policy | S0 | S1 | S2 / S3 (4 seeds, placeholder allocator, zero service time) |
|---|---|---|---|
| single-junction checkpoints (4) | 0–1 / 12 | 0 / 12 | 0 / 4 |
| NavRL demo checkpoint (`--method ppo`, zero-shot) | 7 / 12 | 1 / 12 | not run |
| S0 curriculum, lr 1e-4 (best) | **10 / 12** | 2 / 12 | 0 / 4, 0 / 4 |
| + 5e-5 refinement | 10 / 12 | not run | not run |
| per-env UAV timing only | 9 / 12 | not run | not run |
| reward rescale + timeout penalty + per-env timing (v2) | worse (dev 6–7 / 12) | not run | not run |
Failures are almost all collisions with scripted UAVs (fast crossing UAV at ~2.5 m/s; central UAV nearly stationary at its turning point on the route).
| hard-case training (`train_s0_v4.py`: conflict crossings + parked central UAV) | 9 / 12 (dev 9 / 12) | not run | not run |
| + GRU memory control (`train_s0_v5_gru.py`, same init/reward/hard cases) | 10 / 12 (dev best 7 / 12) | not run | not run |
Every variant lands at 9–10 / 12 on 12 seeds; one seed is 8 points, so these are not distinguishable. Next step is a larger held-out evaluation, not more variants.

## Reward / training variants tried (all NavRL PPO, 3-d action; details in the scripts)
* Junction task (slides 12/14): basic `shared2d`, `+TTC` (best, mean 85.4% over 3 seeds x 48 cases), `terminal x2`, timing curriculum (38 -> 40 / 48), intrinsic reward trial.
* S0 (this branch): `shared2d_ttc` reward (time cost, collision, TTC term), warm start from the junction curriculum model; lr 5e-4 collapses to parking; lr 1e-4 + 3-stage curriculum -> 10 / 12.
* v2 (62 Hz rescale /6, gamma 0.9983, timeout -10, per-env timing, 256 envs, 4M frames): worse (dev 6-7 / 12). Per-env timing alone: 9 / 12. Hard cases: 9 / 12. GRU memory: 10 / 12.
Caveats: S2/S3 numbers use `simple_allocator.py` (a placeholder, not a coordination method); dev seeds 20000–20011/20023 were used to pick checkpoints, 10000–10011 only once per candidate.

## Plugging into the world-model / coordination side
The nav policy is a local controller behind the shared method interface; it does not allocate stations and does not see simulator truth.
* Entry point: `--method research.tsaiying_nav.adapter:create` with `method=tsaiying_nav` (`benchmark/config/method/tsaiying_nav.yaml`, set `checkpoint`).
* Per UAV the factory returns an instance with `reset(seed=, map_prior=)` and `__call__(obs)`. Inputs are only the canonical opaque observation (`ego`, `depth`, `hit`, `dynamic`, `dynamic_valid`) plus `goal` (3-vector). Output is a world-frame XYZ velocity.
* **The coordination / world-model layer's only job toward this policy is to set `obs["goal"]`**: the next waypoint or station position for each UAV. The policy re-anchors its goal frame whenever the goal changes (`goal_change_tolerance`). Allocation lives behind `--allocator module:factory`; replace `simple_allocator.py` with the real one.
* Open issues: the policy was trained on a single start→goal and S0; long routes need waypoints from the planner (A* waypoints are what the runner provides); the checkpoint also outputs a heading target that the shared XYZ interface cannot carry (proposed shared change: optional per-UAV yaw command, see README).
* Not verified: behavior with the real station allocator and canonical service durations (neither is available to me), and with the world-model side's code (I have not read it).
Commands: see `research/tsaiying_nav/README.md` (`run_shared.sh`, `queue_*.sh`).
