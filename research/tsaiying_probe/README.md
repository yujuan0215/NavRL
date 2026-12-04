# Tsaiying active observation experiments (2026-11-29)

**2026-12-04 physics dependency update:** Before running on another machine, read [the thrust fix and reproduction steps](PHYSICS_DEPENDENCY_FIX.md). Both the repository OmniDrones source and Isaac Sim 5.1 overlay now match the 5060 server thrust implementation.

This branch starts from `research/rq1-active-obs`. The files here are independent experiments by Tsaiying, not changes to the teammate’s 2D simulator. They do not prove learned active observation.

- [`active_probe/`](active_probe/README.md): 2D single-shelf kinematic PPO/GRU comparison, visibility adapter, Isaac raycast and minimal NavRL physics smoke. The 3-seed PPO comparison is **2D only**. `results/eval_traces.tar.gz` contains the original paired evaluation traces; extract inside `active_probe/results/` to run `verify_results.py` and redraw videos.
- [`warehouse_probe/`](warehouse_probe/README.md): 12 shelves, 5 kinematic moving obstacles, actual Hummingbird/Lee flight dynamics, six controllers including pretrained and one short fine-tuned PPO. Fixed-map evaluation is 12 paired scenarios per controller, **one training seed**. The `results/invalid_random_start_eval` archive is intentionally excluded because it failed the paired-start audit. Reports, valid episode JSON, physical stage USD, figures, movie and checkpoints are included.

The warehouse frozen `snapshot/scripts` and `snapshot/cfg` are included. For Isaac Sim, link `warehouse_probe/snapshot/third_party` to this repository’s `isaac-training/third_party`, or use the matching server copy at `/workspace/warehouse-probe-20261129`. `make_snapshot.py` is for creating a *new* snapshot in an empty directory and will refuse to overwrite the included snapshot. The exact original run still depends on Isaac Sim 5.1 and OmniDrones assets. The SHA-256 source manifest documents the frozen files.

The original working directories on the 5060 server are `/workspace/active-probe-20261129` and `/workspace/warehouse-probe-20261129`. The shared scene-only bundle is `/workspace/shared-scene-settings-20261129` (server host: `/home/r14922114/Desktop/isaacsim-workspace/shared-scene-settings-20261129`). See each README and RESULTS for exact setup, definitions and limitations.

**Research implication:** The teammate’s fixyaw comparison found that freely turning did not improve early danger discovery. Our physical warehouse comparison found fixed peek was worse than reactive DWA in this map. Neither establishes that active sensing is unnecessary. First construct a single junction where early sight changes the optimal go/wait decision; compare forward-only, scan, and sham-scan rules on paired scenarios before further RL training.

- [`junction_probe/`](junction_probe/RESULTS.md): 2026-11-30 single-junction information-value screen. It **loads** `/workspace/shared-scene-settings-20261129/warehouse/layout.py` at runtime, uses four existing shelves, and compares paired forward/scan/sham/slow/blind-wait rules plus PPO, immediate-reward GRPO and return-based GR2PO (three seeds each). This is 2D kinematic, with widened-timing stress tests; see RESULTS for negative generalization findings.
