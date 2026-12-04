# Isaac Sim PPO viewpoint pilot

The actor learned planar velocity and absolute yaw from a navigation reward with progress, time, altitude tracking, arrival, collision, and timeout. The low-level altitude loop held a 1.2 m setpoint. The warehouse pilot used seed 0 and 262,144 transitions. The focused intersection continued from its weights for another 131,072 transitions with the same reward. Each evaluation used six fixed obstacle phase and frequency seeds (42101–42106) and replayed every seed under all three conditions.

The first 196,608-transition experiment used learned vertical velocity and exposed a descent failure. Its checkpoint is archived in the server's pilot directory. With altitude hold, warehouse successes were 0/6 for normal sensing, 0/6 for no_side, and 0/6 for fixed yaw. Seventeen of eighteen failures were moving obstacle intersections with the safety envelope. The other was a shelf intersection. This motivated a focused run at the first intersection.

A geometry check confirms that a viewpoint change can help here. At altitude 1.2 m, the ray from (-4.2, 0) to (-2, 1.4) intersects a shelf. From (-4.2, -0.4), the target is unobstructed and falls within the forward 90° field of view. The paired replay checks how the learned policy behaves around such opportunities.

All checkpoints, traces, and video files are under /home/r14922114/Desktop/isaacsim-workspace/isaac-viewpoint-20261204 on the 5060 server.

## Focused intersection

| Evaluation condition | Success | Collision | Mean first visibility among 5 detections |
|---|---:|---:|---:|
| Normal sensing | 5/6 | 1/6 | 1.845 s |
| no_side | 5/6 | 1/6 | 1.842 s |
| Fixed yaw | 4/6 | 2/6 | 1.590 s |

Normal sensing had no observed centerline-occluded reveals. All six outcomes matched no_side. In five normal-sensing cases the target was visible in at least one sample outside the forward-facing field of view. No first brake was flagged by the command threshold. The clips show scenario 42105, where the first detection at 1.935 s was outside the forward field of view, and both normal sensing and no_side passed while fixed yaw collided. Fixed yaw also changes the flight and input history. This single changed case does not isolate information as the cause of successful passage. Collision was scored against the swept safety envelope.

The six test cases and one training seed support an initial baseline. The experiment did not demonstrate purposeful relocation to uncover an obstacle or a learned braking response. The obstacle is a moving proxy in Isaac Sim. The annotated top-down replay is generated from the actual evaluation traces, and the Isaac render is a separate deterministic replay of the selected normal-sensing case.
