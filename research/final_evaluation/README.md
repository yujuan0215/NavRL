# Combined GRU and Transformer evaluation

The final evaluation uses the shared benchmark's `open_multi` and
`warehouse_multi` missions, with four UAVs, twelve stations, a common
station-allocation rule and a frozen Yujuan RQ1 navigation policy. Both prediction
models will be evaluated under identical case banks, service durations,
observation conditions and navigation weights. Model variants and checkpoint
paths are explicit experiment parameters.

The integration is based on shared benchmark commit `5c61b82`, Yujuan's RQ1
policy and observation implementation from `cdf7f75`, Tsaiying's navigation
adapter from `cf3c20e`, and Tzuni's official coordination and model implementations
from `b2f540a`. The `trajectory_gru` allocator mode loads the
new Task 3 checkpoint, and `belief_transformer` loads the Task 4 checkpoint.
Both modes use the same trajectory conflict scoring for the paired comparison.
Transformer intent-based station selection is disabled in that experiment so
trajectory accuracy and coverage can affect the common decision rule directly.

## Run a paired evaluation

From the integration checkout, use the configured Isaac Sim Python runtime:

```bash
python -m research.final_evaluation.run_missions \
  --gru-checkpoint /home/rpl_guest/isaacsim-workspace/checkpoints/gru_all.pt \
  --transformer-checkpoint /home/rpl_guest/isaacsim-workspace/checkpoints/trans_all.pt \
  --nav-checkpoint research/rq1_active_obs/checkpoints/rq1_ckpt_20261221/7.19.1_h044_seed0.pt \
  --layout open --seeds 10000 --output /path/to/fresh/output
```

The runner identifies the known navigation checkpoint contract and calls the
matching strict loader. The original eight-state NavRL PPO uses the existing
shared benchmark adapter. Tsaiying's newer ten-state PPO uses her adapter.
Yujuan's 133-feature RQ1 S1 checkpoints use `mission_adapter.py`, the original
`train.Policy` architecture and the original `s1_obs.pack_observation`.
The RQ1 adapter reads each UAV's assigned waypoint from its observation,
maintains independent recurrent memory and integrates the checkpoint's yaw
rate every physics tick. The shared flight controller receives independent
heading targets. All nine checkpoints uploaded on December 21 are available
under `research/rq1_active_obs/checkpoints/rq1_ckpt_20261221/`.
Each checkpoint path can be changed independently. A checkpoint with a new
architecture or observation/action contract needs its corresponding adapter.

This records a shared observation trace with the fixed PPO controller and
the existing P10 + local allocation policy, scores both predictors on the
trace, then executes both prediction-assisted missions. Alternatively,
`--world-checkpoints DIRECTORY` selects `gru_all.pt` and `trans_all.pt` from
the named directory. With that directory option, `--weights layout` selects
the corresponding open or warehouse checkpoints. `--stage mission` runs the
two closed-loop missions only. Set `--layout all`
and omit `--seeds` for the full 12-seed evaluation in both layouts. Each seed
uses Tzuni's published seed-derived service durations. The method comparison
uses the same duration list, shared environment, frozen PPO, velocity limits,
and navigation control authority. RQ1 uses the heading-enabled research
variant with the canonical 160-degree sensor geometry, 62 Hz physics,
checkpoint decision interval, and checkpoint yaw-rate/lead limits. This is
a zero-shot transfer of the single-goal S1 checkpoints to multi-UAV missions.
The output includes model hashes, recorded traces (including per-UAV heading
targets when supplied),
paired prediction metrics, and per-seed mission results. Run outputs require
a fresh directory outside the source checkout.

## Shared prediction evaluation

Record a common held-out set of benchmark episodes using a fixed behavior
policy, or reuse an existing held-out dataset if it contains the same required
observations and labels. Score both checkpoints on the same raw observations,
prediction origins, peer correspondences, future positions and label masks.
Keep the models' own availability masks. Export aligned prediction arrays in
the format documented by `prediction_metrics.py`.

For existing benchmark traces with Task 3/4 sensor annotations, run:

```bash
python -m research.final_evaluation.score_traces \
  --traces /path/to/recorded/episodes \
  --gru /path/to/gru_all.pt --transformer /path/to/trans_all.pt \
  --output /path/to/fresh/paired_scores
```

The report contains ADE and FDE on paired predictions, as well as accuracy and
coverage on each model's available predictions. Visible and invisible peers
are reported separately. A method with zero coverage has undefined error for
that cohort. Prediction availability is separate from simulator label validity.
Episodes that end before the first full prediction window are listed in
`traces_without_full_windows`. If no complete window exists, the scorer
reports `no_full_prediction_windows` and leaves the accuracy metrics undefined.

## Integration status

All six delivered checkpoints load strictly and run inference using the model
implementations from Tzuni's new branch. Both learned allocators pass CPU
checks with pseudonymous sensor tracks. Tsaiying's navigation adapter passes
its CPU contract tests with generated test weights. The actual trained PPO
checkpoint can be supplied through the same argument for the supported
navigation contracts. All nine uploaded RQ1 checkpoints have passed strict
loading, action/yaw parity with the original S1 implementation, assigned-goal
conditioning and independent recurrent-state checks.

An initial native Isaac Sim `open_multi` trace (seed 10000, P10 + local rule
navigation) produced 2,400 complete peer trajectory windows. With `gru_all.pt`
and `trans_all.pt`, the paired 48 GRU-covered windows yielded ADE/FDE of
0.068/0.136 m and 0.433/0.474 m respectively. Overall coverage was 2% for the
GRU and 100% for the Transformer. Those figures are a prediction pipeline
pilot with the example navigation controller.

The end-to-end platform pilot uses the earlier trained Tsaiying checkpoint
`NavRL-research-tsaiying/research/tsaiying_probe/warehouse_probe/results/finetuned_s0/policy.pt`
with the reference eight-state PPO adapter. Both prediction-assisted methods
completed the evaluation process on seed 10000 in both layouts. In the open
layout, both serviced all twelve stations and subsequently ended with a
UAV-to-UAV collision. In the warehouse, both ended out of bounds before any
station was complete. These single-seed runs exercise checkpoint loading,
coordination, navigation, simulation and terminal reporting. The pilot is
for platform validation. The prediction-stage command also completed in both
layouts using the three explicit checkpoint paths. Open-field scoring
produced a paired prediction report, and the short warehouse episode produced
the explicit `no_full_prediction_windows` status. The mission and prediction
pilot outputs are stored under `navrl-team-outputs/final-evaluation-platform-pilot-20261223`
and `navrl-team-outputs/final-evaluation-prediction-pilot-20261223` on the host.

The current RQ1 pilot uses `7.19.1_h044_seed0.pt`, `gru_all.pt`, and
`trans_all.pt`. All six seed-10000 episodes (common trace, GRU, and Transformer
in each layout) completed and wrote their reports. Per-UAV heading commands
were distinct and the maximum lead from measured heading was 0.3 rad, matching
the RQ1 checkpoint. Open-field episodes ended out of bounds at 555 ticks and
the prediction stage produced paired metrics. Warehouse episodes ended in a
shelf collision at 122 ticks and the prediction stage reported no full windows.
The RQ1 platform pilot outputs are in
`navrl-team-outputs/final-evaluation-rq1-pilot-20261223` on the host.
