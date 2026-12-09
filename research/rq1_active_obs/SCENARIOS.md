# RQ1 test scenarios — reference for the group

> **Reference only. Nothing here changes the shared benchmark or anyone else's pipeline; do not apply it unless the group agrees.**
> Owner: yujuan (RQ1, active observation). Branch `research/rq1-active-obs`, folder `research/rq1_active_obs/`.
> Written so that another member's coding agent can read it and understand what these scenarios are and why they exist.

## 1. Why these scenarios exist

RQ1 asks whether a UAV trained only on the task reward learns to *actively observe* (turn its camera or change viewpoint) before blind corners. Our main lesson: **a scenario variable only shows an effect if it changes the optimal policy**, so every scenario is first checked with rule baselines (forward-only vs. stop-and-look vs. the same stops without the extra view vs. oracle) before any RL training.

Key findings that motivated the designs below:
- With the unified **160° camera**, forward-only rules already match the oracle (99.7% vs 100%). Removing side-step or head-turn information changes nothing (30/30 trained models within ±1 point). This explains the Isaac "no_side made no difference" result: at 160° there is nothing to gain from looking.
- With a **90° camera** looking has value, but a "corner traffic" design that schedules the car from the drone's *nominal* arrival time is defused by simply arriving ~2 s late. RL learned exactly that (slow down) instead of looking.
- When the car is instead **triggered by the drone's approach** (arriving late is no longer safe), a free-head RL policy learns to look while flying: 95.1% success vs 85.8% for a head-locked policy (2D, 5 seeds each, t = 8.2); removing the head-turn information drops it to 76.9%.

## 2. Scenario ladder (same map: 12 shelves, start (−6.5, 0) → goal (6.5, 0))

| Name | Moving obstacles | Purpose | Rule baselines (2D, 90°): forward-only / oracle |
|---|---|---|---|
| `static` | none | navigation sanity check | 100% / 100% |
| `cross` | the benchmark's two junction crossers only (cubes 0, 1, sinusoidal) | value of information at junctions | 66.8% / 90.8% |
| `canon` | all five benchmark cubes (incl. cube 2 oncoming in the central aisle) | same movers as the Isaac benchmark | 30.4% / 43.4% |
| `canon_trig` | `canon`, crossers wait at a turn point and swing in when the drone is 3.5–4.5 m from the junction (p = 0.5 per junction) | make looking worthwhile | 29.3% / 42.8% |
| `hard` | `canon_trig` with all frequency multipliers U[1.2, 1.6) | hardest | 15.4% / 20.0% |
| `lane_trig` (our original) | constant-speed side-aisle patrols; armed car rests out of view and starts on the drone's approach, crossing δ ~ U(−0.5, 4) s after the drone's nominal arrival | the scenario where active observation emerged | 80.0% / 100% |

**Note on `canon`:** almost all of its difficulty comes from cube 2, which sweeps the whole central aisle at y = 0.1 at up to ~2.4 m/s. Rule oracle: 49% with cube 2 alone, 90% without it. Stopping at a junction to look gets hit by it (stop-and-look rules 7–13%). It can in principle be avoided by flying along y ≈ −0.45 (0.35 m from the shelves) or, in 3D, over it. **This may be the main reason the full-warehouse Isaac runs score 0%.**

## 3. Trigger mechanism (for anyone who wants to reproduce it)

- Lanes version (`corner_mode="trigger"`, `movers="lanes"`): an armed car is parked at the far end of its side aisle (> 4 m from the central aisle, never visible). When the drone's x passes `junction_x − trig_d` (`trig_d ~ U(3.5, 4.5)` m) the car is placed so that it crosses the central aisle `τ = trig_d / 1.104 + δ` seconds later.
- Canonical version (`movers="canonical"`): an armed crosser waits at its sinusoid turn point (zero velocity, ±3.1 m), and after the trigger waits `max(0, τ − T/4)` before swinging in, so it crosses after a quarter period at about the same time.
- Sanity check used: slowing the drone to 0.6 m/s gives the same overlap probability with the car (≈ 28%) as flying at cruise speed (≈ 26–27%), i.e. arriving late no longer helps.

## 4. Where things are

| File | Content |
|---|---|
| `shared_env.py` | 2D GPU simulator: `movers`, `mover_active`, `freq_mult`, `corner_mode`, `p_corner`, `trig_dist`, `trig_delay`, `r_coll`, `no_look`, `no_side` |
| `shared_env3d.py`, `PLAN_3D.md` | 3D version aligned with `BENCHMARK_SPEC.md` (geometry, bounds, padding, speed vector limit, ray-based detection, distance-ranked slots) with a 90° camera and optional yaw control |
| `rules_shared.py` | rule baselines (`react_mem`, `waitN`, `peek`, `sham_fwd`, `oracle`; `planner="dwa"` uses the benchmark's rule candidate velocities) |
| `train.py` | conditions: `sc_*` / `sc90_*` (2D ladder), `s3_*` (3D), `sh90_trig*` (2D batch E) |
| `RESULTS.md` 7.7–7.10, `SUMMARY_ALL.md` | numbers and interpretation |

The 3D version is a GPU kinematic model (first-order velocity lag), not Isaac physics; it is a named variant of the benchmark (`2d/3d-kinematic + steered-sensing + fov90`).
