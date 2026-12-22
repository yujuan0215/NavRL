# Combined GRU and Transformer evaluation

The final evaluation uses the shared benchmark's `open_multi` and
`warehouse_multi` missions, with four UAVs, twelve stations, a common
station-allocation rule and a frozen Tsaiying navigation policy. Both prediction
models will be evaluated under identical case banks, service durations,
observation conditions and navigation weights. Model variants and checkpoint
paths are explicit experiment parameters.

The initial integration is based on shared benchmark commit `5c61b82` and uses
Tsaiying's navigation adapter from `cf3c20e`. The Task 3 inference code comes
from the December 18 coordination handoff, with checkpoint loading adapted to
the December 22 GRU checkpoint metadata (`layout_conditioning: false`).

## Shared prediction evaluation

Record a common held-out set of benchmark episodes using a fixed behavior
policy, or reuse an existing held-out dataset if it contains the same required
observations and labels. Score both checkpoints on the same raw observations,
prediction origins, peer correspondences, future positions and label masks.
Keep the models' own availability masks. Export aligned prediction arrays in
the format documented by `prediction_metrics.py`, then run:

```bash
python -m research.final_evaluation.prediction_metrics /path/to/paired_predictions.npz \
  --output /path/to/paired_metrics.json
```

The report contains ADE and FDE on paired predictions, as well as accuracy and
coverage on each model's available predictions. Visible and invisible peers
are reported separately. A method with zero coverage has undefined error for
that cohort. Prediction availability is separate from simulator label validity.

## Integration status

All three delivered GRU checkpoints load strictly and run inference with the
Task 3 adapter. Tsaiying's navigation adapter passes its CPU contract tests
with generated test weights. Real Transformer inference requires its matching
Task 4 implementation. Mission evaluation requires the selected trained
Tsaiying checkpoint and the shared allocator integration. The shared benchmark
can generate the held-out prediction-scoring data and matched mission cases.
Use the actual trained weights and supplied test protocol before reporting
comparative results.
