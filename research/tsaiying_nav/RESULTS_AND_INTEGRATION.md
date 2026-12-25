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

## yujuan's S1 policies on S0, and our yaw / S1 runs (2026-12-21)

All on the shared runner, seeds 10000-10011, S0 = `open_single` + 5 scripted cubes. Nothing in `feat/shared-benchmark` or in
yujuan's files was changed.

| policy | free altitude | altitude held at 1.2 m |
|---|---|---|
| yujuan h044 (7.19.1) seed0 | 0/12 (mean z 1.48 m) | 0/12 |
| yujuan h044 (7.19.1) seed1 | 12/12 (mean z 1.81 m) | 0/12 (5 cube hits, 7 timeouts) |
| yujuan h044 (7.19.1) seed2 | 10/12 (mean z 1.82 m) | 1/12 (5 cube hits, 6 timeouts) |
| tsaiying PPO, yaw held (fixed 1.2 m by design) | - | 10/12 |

* Free-altitude successes are flown above the cubes (top at 1.42 m): not evidence of lateral avoidance.
* The 1.2 m hold is applied by the launcher: every tick vz = clamp(1.5 (1.2 - z), +-0.45). The policy was not trained for it and was
  trained on warehouse_single, so this is a distribution shift, not a verdict on her method. A fair comparison needs her policy
  retrained at fixed height (or h240 pillars in S0) and ours retrained in the same scene.
* Launcher: `research/tsaiying_nav/run_rq1_s0.sh` / `run_rq1_s0.py` (runs her unmodified `run_s1_shared.py` source with three
  in-memory patches: scenario open_single + 5 cubes, empty-shelf clearance guard, optional `HOLD_Z`). Needs her isaac_train files.
* Not tested: her h100 / h240 checkpoints (they need her taller-box environment).

### Heading (yaw) experiments, our PPO
Spec aligned to yujuan's `rq1_yaw` (a2 = rate 0.8 rad/s integrated per tick, target within +-0.3 rad of measured yaw, unlock at
6.25-12.5 % of training, decision every 6 ticks). Launcher `run_yaw.py` passes the target to Lee (research-side; the shared
interface has no yaw). S0: from the 10/12 checkpoint dev 8/12, test 10/12; from the junction checkpoint 0/12.
S1 (warehouse_single), 0.8M decision steps from the 10/12 checkpoint: test 3/12 (best dev 4/12), training success ~6 %: not learned.
Our policy on S1 without S1 training: 0/12 (yaw held), 2/12 (yaw A).

## Update 2026-12-25: S2/S3 fixed-assignment, mixed and diverse-environment training (research side, nothing in shared files changed)

Launchers added: `run_rq1_train_{s0,multi,mix,div}.py/.sh`, `run_rq1_train_div_docker.sh` (5060 docker), `rq1_multi.py` + `run_rq1_multi.py/.sh` (yujuan-format policy as per-UAV method with a per-UAV yaw target; optional `MIRROR=x|y|xy` and `SHELF_MOD=shift|remove|wide` generalization probes, evaluation only), `fixed_assignment.py` (UAV k serves station k, no allocation). Altitude is held at 1.2 m by the method (`HOLD_Z`), not by the shared interface.

Evaluation = 12 seeds (10000-10011), hold 1.2 m, shared runner:

| Policy (training) | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| open policy (S2-like, 3 fake peers) | 5/12 | 0/12 | 12/12 | 11/12 |
| shelves policy (S3-like) | 4/12 | 0/12 | 12/12 | 0/12 |
| mixed (S0-S3 modes) | 0/12 | 0/12 (fixed-goal launcher `run_rq1_s0.py`) | 0/12 | 12/12 |
| diverse env + heading reward 0.03, world frame (3000 it) | 0/12 | 0/12 | 12/12 | 12/12 |
| same, body frame (`BODY=1`, 3000 it) | 4/12 | 5/12 | 12/12 | 12/12 |

No single policy passes all four. S2/S3 have no randomness, so 12/12 is one situation. One training seed per variant.

**Correction (2026-12-26).** Until this date `run_rq1_multi.py` dropped the yaw target from the second episode on in the single-UAV scenes (S0/S1); S2/S3 were not affected. The two diverse-env rows above are re-runs with the fixed launcher. Earlier S0/S1 numbers from `run_rq1_multi.sh` (including the `MIRROR`/`SHELF_MOD` probes on S1) are invalid.

Heading analysis (`HEAD_LOG=1`, `analyze_heading.py`; sensor FOV +-80 deg; samples with speed > 0.2 m/s):

| Version, scene | median angle (velocity, heading) | moving out of view | failures |
|---|---|---|---|
| world S0 | 30 deg | 23% | 10 timeouts, 2 cube |
| world S1 | 33 deg | 5% | 12 timeouts |
| body S0 | 16 deg | 1% | 8 cube |
| body S1 | 19 deg | 6% | 7 cube |
| world S2 / S3 | 84 / 83 deg | 53% / 53% | none |
| body S2 / S3 | 56 / 56 deg | 37% / 37% | none |

- World frame: the UAV turns to about 100 deg from +x and stops (S1 at x = -5.2, S0 mostly at x = -4 to -2). S1 without cubes still fails 12/12, so neither the shelves nor the cubes are needed for the stall.
- Body frame: S1 without cubes passes 12/12. Of the 15 cube collisions, 13 had the cube in view at impact and 10 were with the middle cube (index 2).
