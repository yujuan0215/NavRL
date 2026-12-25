# Navigation checkpoints

Local navigation policies (GRU PPO, trained with yujuan's `train_s1.py`). Altitude is held at 1.2 m by the method, not by the policy.

| File | Use | Result (shared runner, seeds 10000-10011) | sha256 |
|---|---|---|---|
| `nav_heading_div_20261225_seed0.pt` | integration with S2/S3; best single policy so far | S0 4/12, S1 5/12, S2 12/12, S3 12/12 | `c9fed911...5f77` |
| `nav_s0_only_20261221_seed0.pt` | S0 only | S0 12/12; held-out seeds 20100-20199: 100/100 | `a1177a77...b5ce` |

- S0/S1 failures of the first file are all collisions with the moving cubes. S2/S3 use fixed assignment with 4 stations and no randomness, so 12/12 is one situation; crossing routes under a real allocator are untested.
- The first file works in the heading frame: **set `BODY=1`**, otherwise it flies in the wrong directions. The second file uses world axes and the fixed station as goal (`run_rq1_s0.sh`, `HOLD_Z=1.2`).
- One training seed each. A final training run is in progress; its weights will be added as new files.

```
BODY=1 HOLD_Z=1.2 bash research/tsaiying_nav/run_rq1_multi.sh OUTDIR research/tsaiying_nav/checkpoints/nav_heading_div_20261225_seed0.pt open|warehouse|s0|s1
```

The launcher also needs yujuan's `isaac_train/*.py`, `train.py` and `isaac_bridge/{rq1_adapter,run_rq1}.py` in one folder: `RQ1_FLAT_DIR=<folder>` and `NAVRL_SHARED_ROOT=<shared checkout with research/tsaiying_nav>`.
Interface: input per UAV = the shared packet plus the goal from the runner (current A* waypoint towards the allocator's station); output = world XYZ velocity, plus a heading target that `run_rq1_multi.py` passes to the Lee controller.
