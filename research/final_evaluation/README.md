# Combined GRU and Transformer evaluation

The final evaluation uses the shared benchmark's `open_multi` and
`warehouse_multi` missions, with four UAVs, twelve stations, a common
station-allocation rule and a frozen Tsaiying navigation policy. Both prediction
models will be evaluated under identical case banks, service durations,
observation conditions and navigation weights. Model variants and checkpoint
paths are explicit experiment parameters.

The integration is based on shared benchmark commit `5c61b82`, Tsaiying's
navigation adapter from `cf3c20e`, and Tzuni's official coordination and model
implementations from `b2f540a`. The `trajectory_gru` allocator mode loads the
new Task 3 checkpoint, and `belief_transformer` loads the Task 4 checkpoint.
Both modes use the same trajectory conflict scoring for the paired comparison.
Transformer intent-based station selection is disabled in that experiment so
trajectory accuracy and coverage can affect the common decision rule directly.

## Run a paired evaluation

From the integration checkout, use the configured Isaac Sim Python runtime:

```bash
python -m research.final_evaluation.run_missions \
  --world-checkpoints /home/rpl_guest/isaacsim-workspace/checkpoints \
  --nav-checkpoint /path/to/tsaiying/policy.pt \
  --layout open --seeds 10000 --output /path/to/fresh/output
```

This records a shared observation trace with the fixed PPO controller and
the existing P10 + local allocation policy, scores both predictors on the
trace, then executes both prediction-assisted missions. The default uses the
combined-environment GRU and Transformer checkpoints. `--weights layout`
selects the corresponding open or warehouse checkpoints. Set `--layout all`
and omit `--seeds` for the full 12-seed evaluation in both layouts. Each seed
uses Tzuni's published seed-derived service durations. The method comparison
uses the same duration list, shared environment, frozen PPO, velocity limits,
and held-yaw configuration. The output includes model hashes, recorded traces,
paired prediction metrics, and per-seed mission results. Run outputs require
a fresh directory outside the source checkout.

## Shared prediction evaluation

Record a common held-out set of benchmark episodes using a fixed behavior
policy, or reuse an existing held-out dataset if it contains the same required
observations and labels. Score both checkpoints on the same raw observations,
prediction origins, peer correspondences, future positions and label masks.
Keep the models' own availability masks. Export aligned prediction arrays in
the format documented by `prediction_metrics.py`, then run:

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

## Integration status

All six delivered checkpoints load strictly and run inference using the model
implementations from Tzuni's new branch. Both learned allocators pass CPU
checks with pseudonymous sensor tracks. Tsaiying's navigation adapter passes
its CPU contract tests with generated test weights. The actual trained PPO
checkpoint must be supplied to evaluate the combined pipeline.

An initial native Isaac Sim `open_multi` trace (seed 10000, P10 + local rule
navigation) produced 2,400 complete peer trajectory windows. With `gru_all.pt`
and `trans_all.pt`, the paired 48 GRU-covered windows yielded ADE/FDE of
0.068/0.136 m and 0.433/0.474 m respectively. Overall coverage was 2% for the
GRU and 100% for the Transformer. Those figures are a prediction pipeline
pilot with the example navigation controller. The frozen Tsaiying policy and
multi-seed closed-loop comparisons are still to be evaluated.
