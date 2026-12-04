# Isaac Sim PPO viewpoint pilot

The policy controls forward and lateral velocity and absolute heading. The Lee controller receives a vertical command from a 1.2 m altitude hold loop. It observes masked LiDAR, visible dynamic obstacle slots and ego state with heading. Starts use the warehouse curriculum during training and the shared map start during evaluation. The 16 simulated aircraft share a time-varying warehouse obstacle process during training. The evaluation resets that process to separate fixed seeds for each intervention.

The inherited warehouse reward combines goal progress, elapsed steps, altitude tracking, goal completion, collision and timeout. The actor receives zero reward for turning, moving sideways, or obtaining an observation as such. Extra travel has a time cost. Collision metrics use the 0.35 m swept safety envelope. The other aircraft are represented by moving cuboids in this pilot.

Run in the Isaac container with the existing warehouse snapshot and shared layout under /workspace.

```sh
cd /workspace/isaac-viewpoint-20261204
/isaac-sim/python.sh run.py train --out planar --frames 262144 --envs 16
/isaac-sim/python.sh run.py eval --out planar_paired --checkpoint planar/policy.pt
python summarize.py planar_paired
```

The final checkpoint is saved to the same path as intermediate checkpoints. Wait for TRAIN_COMPLETE before replaying the final checkpoint. The evaluation uses deterministic actor actions and records the same cases under opaque sensing, no_side, and fixed yaw.

no_side removes a dynamic observation if a same-time ray from the aisle centerline at the same longitudinal position and altitude hits a shelf. It preserves actual movement, heading, collision geometry and the static LiDAR stream. Fixed yaw forces the heading command to zero while retaining translation control. Either intervention may drive the policy into observations and states it rarely experienced during training. The first brake metric is a command heuristic after first visibility. The recorded trajectory also reports each target's visibility, centerline occlusion, and membership in the forward field of view.

Generate a top-down MP4 replay with Matplotlib and FFmpeg.

```sh
python demo.py planar_paired 42101 /workspace/shared-scene-settings-20261129/warehouse/layout.py planar_paired/demo_42101.mp4
```

The archived first attempt, run_free_altitude.py, gave the actor a fourth action for vertical velocity. Its initial paired replay exposed descent into the lower altitude boundary. The planar run restarts PPO with randomly initialized weights.

For the focused intersection, use the same map at x=-2 m. Four other movers are parked outside sensor and flight range. The starting pose is (-4.4, 0, 1.2) and the goal is (-0.5, 0, 1.2). The checkpoint below initializes from the warehouse PPO using the same reward and actor. Treat the resulting evaluation as a follow-up pilot on the focused task.

```sh
/isaac-sim/python.sh run.py train --intersection --out intersection --checkpoint planar/policy.pt --frames 131072
/isaac-sim/python.sh run.py eval --intersection --out intersection_paired --checkpoint intersection/policy.pt
python summarize.py intersection_paired
```

## Detached comparison batch

`remote_batch.sh` runs on the 5060 host in
`/home/r14922114/Desktop/isaacsim-workspace/isaac-viewpoint-batch-20261204`.
It uses `flock` to keep duplicate queues from running on the same GPU.
Launch with `nohup bash remote_batch.sh </dev/null > supervisor.log 2>&1 &`.
`status.tsv` tracks every job. The individual simulator logs are under `logs/`.
Each completed paired evaluation writes `episodes.csv` and `summary.json`.

`cases.txt` fixes 24 new scenario seeds shared by all evaluations. The queue first tests the previous PPO checkpoints on both scenes. The new comparison starts all three methods from random weights, using 262,144 transitions per method, scene, and seed. GRPO uses immediate reward standardized across the 16 environments at each rollout timestep. GR2PO uses the same grouping with discounted returns over the rollout, truncating at episode ends. Both use the same clipped actor objective and omit critic updates. These are local implementations of the group-relative objectives. Parallel trajectories share the exogenous obstacle process and may be at different points within their episodes.
