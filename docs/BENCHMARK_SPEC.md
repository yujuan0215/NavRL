# Shared experiment specifications

The warehouse reference implements common conditions for controlled comparisons in the group final project. Members can reproduce those conditions in their own programs. The reference configuration entry point is [`benchmark/config/benchmark.yaml`](../benchmark/config/benchmark.yaml). Its Hydra defaults select the YAML files below.

## Common specification table

Use the same values within a controlled comparison, including the realized scenario bank and what each policy can observe or control. To claim the **canonical** profile, use the defaults below. Define a named variant for a deliberate departure and list its changed fields.

| Area | Implemented canonical default | Configuration and implementation |
| --- | --- | --- |
| UAV and actuation | One fixed-axis, four-rotor Hummingbird with the Lee velocity controller. Actuator revision `6b761c7` submits one world-frame base force and torque, including rotor thrust, lever-arm moments, reaction torque, and modeled external forces. | [Drone config](../isaac-training/training/cfg/drone.yaml), [Hummingbird asset loader](../isaac-training/third_party/OmniDrones/omni_drones/robots/drone/hummingbird.py), [Hummingbird USD](../isaac-training/third_party/OmniDrones/omni_drones/robots/assets/usd/hummingbird.usd), [model parameters](../isaac-training/third_party/OmniDrones/omni_drones/robots/assets/usd/hummingbird.yaml), [Lee controller](../isaac-training/third_party/OmniDrones/omni_drones/controllers/lee_position_controller.py), [corrected actuator](../benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/robots/drone/multirotor.py) |
| Horizontal FOV | 160° total, −80° through +80° inclusive at 10° increments. 17 angles. | [Sensor YAML](../benchmark/config/sensor/reference.yaml), [ray generator](../benchmark/sensor.py) |
| Vertical FOV and range | 30° total, with four rays at −10°, 0°, +10°, +20°. 68 beams total. Inclusive 4.0 m surface range. Misses carry depth 4.0 m and a false hit flag. | [Sensor YAML](../benchmark/config/sensor/reference.yaml), [ray and depth logic](../benchmark/sensor.py) |
| Sensor frame | Origin at Hummingbird base link, zero offset. Local +X forward, +Y left, +Z up. Positive yaw rotates +X toward +Y. Yaw only, with no pitch or roll in the scan. Angles are configured in degrees and converted to radians. Rays are horizontal-major, with elevation varying fastest. | [Ray caster mount and update](../benchmark/reference_env.py), [yaw transform](../benchmark/sensor.py) |
| Occlusion and information | Opaque nearest surface wins; static surfaces win equal-distance ties. A moving box enters a slot if at least one discrete, in-range ray hits its exposed surface first. A box between rays can be missed. Five slots ranked by closest qualifying hit, then box index; invalid rows are zero. Visible position, velocity, and size are ideal simulator measurements. Static map prior defaults to off. | [Geometry and ranking](../benchmark/sensor.py), [static mesh and observation wiring](../benchmark/warehouse_env.py), [information YAML](../benchmark/config/information/reference.yaml) |
| Velocity and yaw | Commands to Lee are world-frame m/s. Horizontal **vector magnitude** ≤ 1.303840481 m/s and vertical component in [−0.45, +0.45] m/s. These are command limits. The reference command has no yaw component. Lee uses current yaw as its target, and there is no separate benchmark yaw-rate cap. | [Limits YAML](../benchmark/config/limits/reference.yaml), [velocity clamp](../benchmark/controllers.py), [dispatch](../benchmark/run.py), [velocity transform](../isaac-training/third_party/OmniDrones/omni_drones/utils/torchrl/transforms.py) |
| Physics, control, sensing | 1/62 s per physics tick, one substep, gravity (0, 0, −9.81) m/s², GPU physics. One command and one post-physics sensor update per step, at 62 Hz in simulation time. | [Simulation YAML](../benchmark/config/simulation/reference.yaml), [base physics YAML](../isaac-training/training/cfg/sim.yaml), [step loop](../benchmark/compat/isaac-training/third_party/OmniDrones/omni_drones/envs/isaac_env.py), [sensor update](../benchmark/reference_env.py) |
| Warehouse and reset | 40 × 40 m terrain, 5 m border, 0.1 m horizontal and vertical grid. Twelve nominal 2.4 × 1.0 × 2.6 m shelves centered at x ∈ {−4, 0, 4} and y ∈ {−3.9, −1.3, 1.3, 3.9}. Spawn (−6.5, 0, 1.2), identity quaternion and zero velocity. Goal (6.5, 0, 1.2). All positions are world XYZ in meters. | [Scenario YAML](../benchmark/config/scenario/reference.yaml), [layout](../benchmark/layout.py), [terrain generator](../benchmark/reference_env.py), [warehouse reset](../benchmark/warehouse_env.py) |
| Movers and paired cases | Five collision-enabled kinematic cubes with 0.44 m sides. Their prescribed sinusoidal motion starts at step zero. Per seed, draw each phase uniformly in [0, 2π) and an independent frequency multiplier in [0.8, 1.2). Replay the realized phases and frequencies. | [Scenario YAML](../benchmark/config/scenario/reference.yaml), [motion formula](../benchmark/layout.py), [seed, replay and motion updates](../benchmark/warehouse_env.py) |
| Terminal outcomes | Collision is swept intersection with nominal shelf boxes or with moving boxes in relative coordinates, padded by 0.20 m on each axis, or an out-of-bounds position. Bounds are abs(x) ≤ 7.8, abs(y) ≤ 5.5, and 0.35 ≤ z ≤ 2.2 m. Success is 3D distance strictly below 0.4 m with no collision. Timeout is reaching 1,600 steps without either. Collision takes precedence, then success, then timeout. | [Scenario YAML](../benchmark/config/scenario/reference.yaml), [Evaluation YAML](../benchmark/config/evaluation/reference.yaml), [swept intersection and precedence](../benchmark/layout.py), [warehouse scoring](../benchmark/warehouse_env.py) |
| Common metrics | Per episode: success, collision and timeout, shelf/moving/boundary flags, steps, simulated seconds, 3D path length, and minimum sampled static/dynamic clearance. Clearance is distance from the drone center to unpadded boxes at reset and step samples. It excludes floor and bounds. `eval` reports rates over all episodes, success count, and mean duration and path length over successes only. | [Clearance and path](../benchmark/warehouse_env.py), [episode output and aggregation](../benchmark/run.py) |
| Seeds and provenance | Initial pilot uses paired evaluation seeds 10000–10011. Wrapper seed and terrain generator seed are both 0. Save realized cases, resolved config, runtime and actual actuator hash, checkpoint hash when used, and episode data. Record research training seeds separately. | [Evaluation YAML](../benchmark/config/evaluation/reference.yaml), [terrain seed](../benchmark/reference_env.py), [metadata and scenario bank](../benchmark/run.py) |

The mover position is `center + amplitude * sin(phase + angular_frequency * simulation_time)`. The simulator writes cube poses each step and computes analytical velocities for sensing.

| Cube | Center XYZ (m) | Amplitude XYZ (m) | Base angular frequency (rad/s) |
| --- | --- | --- | ---: |
| 0 | (−2, 0, 1.2) | (0, 3.1, 0.1) | 0.70 |
| 1 | (2, 0, 1.2) | (0, 3.1, 0.1) | 0.85 |
| 2 | (0, 0.1, 1.2) | (4.5, 0, 0.1) | 0.45 |
| 3 | (−2, 3, 1.2) | (0, 0.7, 0.1) | 0.60 |
| 4 | (2, 3, 1.2) | (0, 0.7, 0.1) | 0.75 |

## What may vary

- **Match within a controlled comparison.** Match the scene, realized cases, dynamics, timing, control and sensing authority, accessible information, terminal rules, and metric denominators unless one is the explicit variable being studied.
- **Canonical defaults can define named variants.** Examples include transparent dynamic slots, map priors, separately steered sensing, different scenario banks, and multiple controlled UAVs. Declare the change and use equivalent conditions for the other methods within the variant. `transparent_dynamic` ignores static occlusion only for moving-box slots. It retains the same nearest-surface depth channel, moving-box occlusion, geometry, and collision scoring.
- **Method choices belong to each research pipeline.** Members choose model or policy, observation preprocessing, control strategy, action representation, training reward, algorithm, and training program. Match the effective physical and information limits of the chosen comparison. The [rule YAML](../benchmark/config/rule/reference.yaml) supplies direct speed 1.1 m/s, forward candidates [0, 0.35, 0.7, 1.1], lateral candidates [−0.7, −0.35, 0, 0.35, 0.7], conservative multiplier 0.65, altitude target 1.2 m, and fixed-peek waypoints for the **reference rule controllers**.
- **Machine choices are recorded separately.** GPU selection, runtime path, cache and output locations, and headless versus GUI operation are deployment choices. Record the versions and effective timestep used.

## Observation interfaces and current limitations

The optional reference custom-controller interface exposes the following per-drone data. Numeric tensors are float32 and the two masks are boolean.

| Field | Shape | Meaning |
| --- | --- | --- |
| `depth`, `hit` | (17, 4) each | Depth in meters and hit mask |
| `dynamic`, `dynamic_valid` | (5, 10), (5,) | World-aligned relative center XYZ, world velocity XYZ, dimensions XYZ, closest qualifying hit distance, and slot validity |
| `ego`, `goal` | (13,), (3,) | World XYZ, scalar-first quaternion, world linear velocity in m/s and angular velocity in rad/s; goal in world XYZ |

- The built-in rule and PPO paths consume derived features. Canonical LiDAR is encoded as range minus depth, including moving returns. Dynamic features use goal-frame coordinates and encoded size and distance fields. The canonical PPO adapter packs LiDAR into a 36 × 4 tensor and fills unused positions with zeros. It is a zero-shot transfer check with historical weights.
- The reference runner validates the fixed angular grid and five slots. The warehouse physically constructs five boxes and the reference runner instantiates one UAV. Custom sensor orientation, ray grids, or team sizes belong in the members’ own pipelines or a separately agreed variant. A YAML edit alone cannot activate those variants.
- The fixed-peek rule uses baked-in waypoints and requires the map-prior flag. The optional custom interface receives shelf geometry when that flag is enabled. The `information.additional` list is metadata. Independent pipelines must audit what their actors actually receive.
- Shelf sensing and physical terrain use a gridded heightfield. Software outcome classification uses padded nominal boxes. Sampled clearance cannot capture between-sample minima. Preserve these definitions when reproducing the reference scoring and document any alternative contact or clearance metric.
- Historical mode uses the 36 × 4, static-only depth representation with a heading mask and center-based dynamic visibility. It requests 0.016 s but measured 1/62 s in the validated image. It skips the canonical final velocity clamp; historical PPO scales each goal-frame component to ±1.2 m/s before rotation. Compare historical and canonical results under their respective protocol labels.

[Integration guide](INTEGRATION_GUIDE.md) · [Verification report](VERIFICATION_REPORT.md)
