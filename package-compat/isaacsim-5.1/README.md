# Isaac Sim 5.1 package-compatibility overlay

This is a clean overlay generated from the NavRL `main` baseline (`795618e27cb7ca00fe539172fe382323236272b2`). It contains package/API compatibility changes only. It does not include the active PPO/environment experiments in the shared working tree.

## Currently validated Docker setup

- Host workspace: `$HOME/Desktop/isaacsim-workspace`
- Container mount: `/workspace`
- Image: `isaac-sim-5.1-omnidrones:gui-navrl` (local image committed from the prior package-configured container; not published in this repository)
- Container GPU access: create with `--gpus all`
- Workspace write access: add the mounted directory's numeric group with `--group-add "$(stat -c '%g' "$HOME/Desktop/isaacsim-workspace")"`. In the current setup this is GID `2000` (`isaac-workspace`). The name warning for group 2000 inside the container is harmless when `id` shows group 2000 and the bind mount is writable.
- The original base image `isaac-sim-5.1-omnidrones:gui` did not include the runtime-installed `wandb`; the successful eval used the committed `gui-navrl` image with W&B 0.31.0.

The successful validation run completed evaluation with `env_frames=64`, `eval/render_frame_count=150`, `episode_len=300`, `truncated=1`, and `rollout_fps` about 41.3. The episode reaching the configured time limit is an evaluation outcome, not a startup failure. The Docker image itself must be transferred separately (for example with `docker save`/`docker load`) if another machine needs the exact same installed package layer.

The overlay has original training defaults: it does not add training overrides, debug controls, camera-follow options, PPO algorithm fixes, checkpoint-selection behavior, or hover-force experiments. `train.py` and `eval.py` only change W&B run-id/config serialization calls. `env.py` ports the old Orbit imports and the original weighted obstacle-height generator to Isaac Lab while retaining its original height probabilities. The missing Nucleus ground USD and debug marker asset are omitted/disabled because they are not present in this container; neither changes the PPO hyperparameters.

## Apply to a clean checkout

Use a clean branch/worktree, not the current experimental working tree:

```bash
cp -a package-compat/isaacsim-5.1/overlay/. /path/to/clean/NavRL/
```

The overlay preserves repository-relative paths. `eval.py` retains the upstream checkpoint path and training/evaluation flow; change the checkpoint path separately for another team's model. `requirements-observed-2026-11-17.txt` is an audit snapshot from the running Isaac Sim Python, not a `pip install -r` file. Keep PyTorch/CUDA packages aligned with the Isaac Sim image.

## Included compatibility areas

- Isaac Sim 5.1 `SimulationManager`, view initialization/pose APIs, debug-draw namespace, and empty viewport-frame handling.
- Orbit-to-Isaac-Lab package imports and terrain API adapter.
- Python 3.11 dataclass default factories.
- `tensordict.nn.make_functional` migration to `torch.func.functional_call`.
- W&B 0.31 run-ID import and OmegaConf config serialization.

The training entry-point compatibility files are [`train.py`](overlay/isaac-training/training/scripts/train.py) and [`eval.py`](overlay/isaac-training/training/scripts/eval.py). The drone API migration is [`multirotor.py`](overlay/isaac-training/third_party/OmniDrones/omni_drones/robots/drone/multirotor.py). These are package/API adaptations only; PPO defaults and training schedule remain in the baseline configuration and are not overridden by this overlay.

The overlay is prepared from baseline source. The current Docker package environment and the separate runtime validation do not certify every overlay file on a clean branch; apply and validate it independently before using it as a release artifact.
