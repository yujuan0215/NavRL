# Navigation checkpoints

Local navigation policies (GRU PPO, trained with yujuan's `train_s1.py`). Altitude is held at 1.2 m by the method, not by the policy.

| File | Use | Result (shared runner, seeds 10000-10011) | sha256 |
|---|---|---|---|
| `nav_mission_20261226_seed1.pt` | **recommended for S0, S2, S3** (12 stations, service times, return to base); no `BODY` flag needed | see table below | `fc59d7e2...f1e7` |
| `nav_heading_div_20261225_seed0.pt` | older policy; S2/S3 here = simplified 4 stations, 0 s service | S0 4/12, S1 5/12, S2 12/12, S3 12/12 | `c9fed911...5f77` |
| `nav_s0_only_20261221_seed0.pt` | S0 only | S0 12/12; held-out seeds 20100-20199: 100/100 | `a1177a77...b5ce` |

`nav_mission_20261226_seed1.pt`, seeds 10000-10011 (scene names and `ALLOC` are defined in `scenes.sh`):

| S0 official | S0 + 5 cubes | S1 official | S1 without middle cube* | S2 random / partition / GRU world model | S3 random / partition / GRU world model |
|---|---|---|---|---|---|
| 12/12 | 12/12 | **1/12** | 8/12 | 12/12, 12/12, 2/12 | 2/12, 8/12, 0/12 |

On 30 new seeds (30000-30029), the better estimate: S0 + 5 cubes 24/30, S1 without middle cube* 24/30, S2 random 25/30, S3 random 8/30.
World model on top of the common schedule (`ALLOC=grupart`, seeds 10000-10011): S2 12/12, S3 8/12; the S3 episodes are identical to `partition`.

*not an official scene. S2/S3 use all 12 stations with the coordination group's candidate service times. `partition` gives the same
routes for every seed, so its 12 seeds are one situation. With `opening: none` the GRU world-model allocator can send several UAVs to
the same station (e.g. UAV 1 and 2 to S02 at t = 0). Do not use this policy for S1.

- S0/S1 failures of `nav_heading_div_20261225_seed0.pt` are all collisions with the moving cubes. S2/S3 use fixed assignment with 4 stations and no randomness, so 12/12 is one situation; crossing routes under a real allocator are untested.
- `nav_heading_div_20261225_seed0.pt` works in the heading frame: **set `BODY=1`**, otherwise it flies in the wrong directions. `nav_s0_only` uses world axes and the fixed station as goal (`run_rq1_s0.sh`, `HOLD_Z=1.2`).
- One training seed each. The mission policy was interrupted at iteration 1386 and resumed from 1300 (optimizer state restarted).

```
BODY=1 HOLD_Z=1.2 bash research/tsaiying_nav/run_rq1_multi.sh OUTDIR research/tsaiying_nav/checkpoints/nav_heading_div_20261225_seed0.pt open|warehouse|s0|s1
ALLOC=partition bash research/tsaiying_nav/run_rq1_multi.sh OUTDIR research/tsaiying_nav/checkpoints/nav_mission_20261226_seed1.pt open12|warehouse12
```

The launcher also needs yujuan's `isaac_train/*.py`, `train.py` and `isaac_bridge/{rq1_adapter,run_rq1}.py` in one folder: `RQ1_FLAT_DIR=<folder>` and `NAVRL_SHARED_ROOT=<shared checkout with research/tsaiying_nav>`.
Interface: input per UAV = the shared packet plus the goal from the runner (current A* waypoint towards the allocator's station); output = world XYZ velocity, plus a heading target that `run_rq1_multi.py` passes to the Lee controller.
