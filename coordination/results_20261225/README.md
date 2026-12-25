# Communication-free coordination: belief consistency results (xinti, 2026-12-25)

Snapshot of work in progress. Simulation batches still running are marked *pending*.
Raw traces, datasets and checkpoints stay on the lab machine (not committed).

## Setup
4 UAVs, 12 stations, no communication, 160 deg / 4 m peer sensing. Every UAV runs the same
greedy *expected-conflict* claim rule on a team state (each teammate's schedule lag).
Arms differ only in how that lag is estimated:

| arm | estimate |
|---|---|
| base | no takeover |
| schede | schedule only (lag 0) |
| cve | constant-velocity track phase fit |
| beliefe | E3 v3 Transformer belief |
| prive | ground-truth position (reference only) |
| filte / meme | **private**: lateness filter / 60 s memory Transformer on own sensing + public station board |
| pubfe / pubme | **public (common knowledge)**: same estimators fed only schedule + station board, applied to self too |
| mvfe | public + mutual-visibility encounters (pairwise common knowledge), `NavRL-l2` copy |

Lag label: monotone DP phase alignment with return leg (`e5_filter_eval.dp_lateness`);
the earlier minimum-lag label was biased.

## Closed loop, late start (D+L), 20 seeds

| arm | success | duplicate-claim time |
|---|---|---|
| base | 6/20 | 0.19 |
| schede | 9/20 | 0.089 |
| cve | 9/20 | |
| beliefe | 10/20 | |
| prive | 12/20 | 0.006 |
| **pubfe** | **17/20** | **0.004** |

McNemar, pubfe vs: base p=0.001, schede p=0.02, cve p=0.02, beliefe p=0.04, prive p=0.13 (n.s.).
Private arms (filte, meme) are 6 seeds so far (3/6, 2/6; duplicates 5-8 %); 20 seeds *pending*.

Mid-route stall (D+F) 20 seeds: prive 18, pubfe 17, pubme 17, schede 14 (n.s.).
Warehouse D+L 20 seeds: prive 13, pubme 13, pubfe 10, schede 10 (n.s.); 33 of 38 failures are
aisle conflicts after allocation (one UAV leaving a just-finished station, another passing),
only 5 are double claims (none in public arms) -> bottleneck moves to local right of way.

## Offline: accuracy vs consistency (`kfpf_offline.json`, test seeds 30014-30019)
Unseen-and-late MAE / cross-UAV spread of the estimate of the same teammate:

| estimator | open MAE | open spread | warehouse MAE | warehouse spread |
|---|---|---|---|---|
| grid filter private | 7.70 | 1.75 s | 9.67 | 4.46 s |
| grid filter public | 7.65 | 0 | 9.73 | 0 |
| particle filter private | 8.10 | 2.81 s | 10.40 | 4.73 s |
| particle filter public | 8.72 | 0 | 10.60 | 0 |
| Kalman private | 9.54 | 1.21 s | 13.63 | 3.10 s |
| Kalman public | 9.78 | 0 | 13.97 | 0 |
| schedule | 14.37 | 0 | 21.52 | 0 |

Own vision buys <= 0.6 s accuracy but costs 1.2-4.7 s disagreement, for all three filter families.

## Learned belief with a consistency loss (`cons_*.json`, open + warehouse data)
Loss = L1(label) + lambda * |pred - mean over egos of the same teammate/second|.

| model | open MAE (unseen-late) | open spread | warehouse spread |
|---|---|---|---|
| lambda 0 | 8.10 | 1.81 s | 2.66 s |
| lambda 0.5 | 6.45 | 1.04 s | 1.29 s |
| lambda 2 | 7.24 | 0.44 s | 0.47 s |
| public inputs only | 6.04 | 0 | 0 |

Closed-loop test of the lambda=2 model: *pending* (`e5/memce`).

## Calibration (`calibration.json`)
Fraction of errors within 1 / 2 stated sd (ideal 0.68 / 0.95): E3 belief 0.43 / 0.57 (sd 3.7 s vs
MAE 12.6 s, badly overconfident), schedule 0.55 / 0.66, privileged 0.72 / 0.75, lateness filter
0.72 / 0.84, public filter offline 0.71 / 0.87.

## Field of view and common knowledge
All UAVs keep yaw near +X. With a 160 deg cone two UAVs can never see each other at the same
time (if A sees B ahead, A is behind B), so mutual observation - pairwise common knowledge -
is impossible; it exists only at 360 deg. This also matches the warehouse collisions (33/38
seen by one UAV only). E1 360 deg arms and mvfe: *pending*.

## Figures
`figures/consensus/`: seed 30014, private (filte) vs public (pubfe). At 43 s UAV1 sees the late
UAV2 and revises its lag to 20 s while the others keep 28.7 s (spread 8.5 s); collision at 44.4 s.
The public run stays in sync and completes. Script: `viz_consensus.py`.

## Code
`lateness_filter.py`, `mem_*.py`, `kfpf_eval.py`, `calib.py`, `wh_sched.py`, `viz_consensus.py`;
takeovers `expected_conflict_{filter,mem,pubfilt,pubmem,mv,schedpub,pubselfpriv,pubveto,filter_selfpub,mem_selfpub}` in `rules.py` / `allocator.py`;
launchers and analysis in `e5_runs/`.

## Update (2026-12-25 morning): self-estimate ablation
Full Chinese write-up: [`SUMMARY_zh.md`](SUMMARY_zh.md). Figure: `../figures/consistency_vs_success.png`.

Open D+L, 40 seeds (30000-30039), mission success:

|  | self = public | self = private |
|---|---|---|
| teammates = public | pubfe 28 | pspe 13 |
| teammates = private vision | ppsf 26 | filte 13 |

ppsf vs filte 13-0 (McNemar p~2e-4); pspe and filte succeed on identical seeds.
schpe (everyone assumes zero lag) 28/40 = pubfe; prive (truth) 21/40 < pubfe (p=0.039).
D+F 20 seeds same direction (pspe vs pubfe 0-7, p=0.016). Warehouse: all arms 9-13/20, n.s.
Arms: schpe=`schedpub`, pspe=`pubselfpriv`, pvfe=`pubveto`, ppsf/ppsm=`filter_selfpub`/`mem_selfpub`, mvfe=`mv` (360 deg).
