# Belief-based coordination without communication (xinti, 2026-12-23)

Built on `research/tzuni-shared-coordination` (b2f540a). Canonical benchmark files are unchanged;
everything below is either a new file or an opt-in key whose default reproduces the old behaviour.

## What is here

| Area | Files |
|---|---|
| E3 predictor (time x agent Transformer, anonymous tracks, Sinkhorn joint assignment) | `trans_model_v3.py`, `trans_train_v3.py`, `trans_evaluate_v3.py`, `trans_assoc.py` (v2 kept for the ablation) |
| Online belief inside the allocator | `belief_online.py`, `rules.py` (`mode=belief_v3`) |
| E5 yield / hold gate (opt-in, `method.coordination.yield_gate=on`) | `rules.py`, `allocator.py`, `benchmark/config/coordination_*_multi_e5*.yaml` |
| E5 runner and analysis (paired McNemar vs base) | `e5_run.sh`, `e5_analyze.py` |
| E1 hook: `launch.py --profile research_360` | `launch.py` |
| Direction-aware local controller (see below) | `goal_controller_v2.py` |
| E4 visualisation (paper style / talk style) | `viz_paper.py`, `viz_neon.py`, `viz_belief.py`, `figures/` |

Bug fix in `rules.py`: `_return_check` crashed when no router exists (open layout), 20 CPU test errors.

## Results so far

E3, 12 held-out test seeds, best checkpoint seed 43, identity-level ADE (m):

| | visible | unseen 0-1 s | unseen 1-2 s | never tracked |
|---|---|---|---|---|
| v3 + Sinkhorn | 0.235 | 0.241 | 0.305 | 1.12 |
| constant velocity (oracle ID) | 0.148 | 0.206 | 0.306 | - |
| static prior | - | - | - | 2.33 |

At track level v3 beats CV in every bin (12/12 seeds, CIs exclude 0). It is on par with a retrained GRU.
Intent top-1 accuracy is 0.88 and top-3 is 0.99. Never-tracked teammates are over-confident (68 % / 95 % region coverage only 0.32 / 0.48).

E5 open field pilot (96 episodes): every arm succeeds in 21-22 of 24 episodes. The open field is saturated, with no significant difference.

E5 warehouse: most failures with the shared controller are not coordination failures. See the next section.

## Shared controller stall (affects every method)

`examples/benchmark_controller.py` zeroes horizontal speed whenever the ray straight ahead of the body
reads < 0.6 m, whatever direction it is commanded to fly. In the warehouse, a UAV whose nose ends up facing a
shelf while its next A* waypoint is to the side hovers until timeout. This hit 12 warehouse pilot episodes,
base included. All stations were finished in each of them, but one UAV never got home.
`goal_controller_v2.py` checks the ray nearest to the commanded direction instead. Everything else is identical.
Use it with `E5_METHOD=coordination.goal_controller_v2:create`. With it, both stalled seeds that were re-run (10001, 10003) now succeed.
