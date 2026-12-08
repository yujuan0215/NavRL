# Results

Scene: open-field, 4 agents, 12 stations, deadline 120 s. Seeds: CPU decision 13000–13014; conflict 12000–12009; Isaac 13000–13004 (n=5). Checkpoint: `checkpoints/world_model.pt`.

## Prediction (holdout)

| metric | value |
|---|---:|
| ADE | 0.165 |
| FDE | 0.298 |
| Conflict P (approach station, r=1) | 0.997 |
| Conflict R | 0.983 |

## Decision — mid-commitment policy (`followup_v2`, n=15)

| method | normal success / completion | dynamic success / completion |
|---|---|---|
| nearest | 0% / 56% | 0% / 26% |
| position | 13% / 87% | 0% / 74% |
| trajectory | 27% / 91% | 7% / 77% |
| world_model | **27% / 93%** | **27% / 88%** |

WM also cuts collision-seconds vs nearest (~54 vs ~88 normal; ~56 vs ~91 dynamic). Switches rise (WM uses Replan).

MVP over-commit WM: normal success 0% — mid-commitment fixed that; see `results/mvp/` vs `results/followup_v2/`.

## Predict-source ablation (same decision rule)

| source | normal | dynamic |
|---|---|---|
| none | 0% / 57% | 0% / 26% |
| position | 7% / 89% | 7% / 75% |
| trajectory | 13% / 92% | 13% / 76% |
| gru | **27% / 93%** | **27% / 88%** |

## Isaac PhysX subset (n=5)

| method | normal success / completion | dynamic success / completion |
|---|---|---|
| nearest | 60% / 93% | 40% / 72% |
| position | 40% / 95% | 40% / 83% |
| trajectory | 60% / 97% | 60% / 90% |
| world_model | **80% / 100%** | 40% / **98%** |

Small-n; direction matches CPU on completion, absolute success rates differ.

## Takeaways

1. Peer-motion forecasting is usable (ADE/FDE + Conflict P/R).
2. Under the same mid-commitment rule, GRU beats none / position / trajectory, especially under dynamic job arrival.
3. Replanning frequency goes up with better foresight; “fewer switches” is not the win condition.
4. Isaac n=5 is a physics sanity check, not a final ranking.
