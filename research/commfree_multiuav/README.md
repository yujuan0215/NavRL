# Comm-free multi-UAV coordination (World Model)

Owner: Xinti. Branch: `research/xinti-commfree-multiuav`.

Open-field 4 agents × 12 stations. Actors see peer motion, not plans. Shared BFS + Lee tracking. A light GRU world model forecasts peers; a mid-commitment Maintain / Replan / Wait rule uses those forecasts. No PPO this round.

## Layout

| path | content |
|---|---|
| `source/` | CPU sim, GRU world model, WM policy, Isaac compare |
| `checkpoints/world_model.pt` | trained GRU used in reported runs |
| `results/` | MVP / Conflict P/R / followup_v2 / ablation / Isaac subset summaries |

## Reproduce (CPU)

```bash
cd research/commfree_multiuav
export PYTHONPATH=source:$PYTHONPATH
python source/run_mvp.py --out runs/mvp
python source/run_followup.py --out runs/followup_tuned   # conflict metrics + early policy
python source/run_followup_v2.py --out runs/followup_v2   # mid-commitment (reported)
python source/run_ablation.py --out runs/ablation_predict
```

## Reproduce (Isaac)

Needs Isaac Sim 5.1 + OmniDrones (`isaac-training/third_party/OmniDrones`, or set `NAVRL_OMNIDRONE`).

```bash
bash source/run_isaac_subset.sh
# optional: WM_OUT=/path/to/out WM_CKPT=checkpoints/world_model.pt
```

Server working copy used for reported runs: `/workspace/xinti-world-model-coord-v1` on the shared 5060 host.

## Numbers

See [RESULTS.md](RESULTS.md). Full personal notes live in [XintiWu/commfree-uav-research](https://github.com/XintiWu/commfree-uav-research) (`experiments/world-model-coord-v1`).
