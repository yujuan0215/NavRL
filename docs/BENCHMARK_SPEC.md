# Shared warehouse benchmark

## Settings

| Scope | Settings |
| --- | --- |
| Fixed for canonical pilot | Warehouse geometry and motion, Hummingbird and Lee flight control, 62 Hz target rate, 68-ray fan, opaque sensing, action envelope and termination rules |
| Experimental | Dynamic-slot transparency, map prior, additional privileged inputs, and alternate seed banks or scene/sensor settings |
| Method-specific | Controller candidates and tuning, policy architecture, checkpoint, and preprocessing of common observations |
| Machine-specific | Runtime path, CUDA device, headless or GUI execution, caches, and output directory |

The canonical default is opaque and sensor-only with ideal measurements for visible moving boxes. Compare runs with the same information conditions. Record alternate sensing and privileges when reporting results.

## Observations

All numeric arrays are float32. Quaternions are scalar-first. XYZ axes use meters in world coordinates unless specified.

| Field | Shape | Meaning |
| --- | --- | --- |
| depth | (17, 4) | Nearest surface distance along each ray, in meters. Misses store 4 m |
| hit | (17, 4), boolean | True for a surface hit at or within 4 m |
| dynamic | (5, 10) | World-aligned relative center position (3), world velocity in m/s (3), box dimensions in meters (3), nearest qualifying hit distance in meters (1) |
| dynamic_valid | (5,), boolean | True for occupied slots. Invalid rows are zero |
| ego | (13,) | World position (3), world orientation quaternion (4), linear velocity in m/s (3), angular velocity in rad/s (3) |
| goal | (3,) | World goal position |

The origin is the drone base. Local +X is forward, +Y left, and +Z up. Positive yaw rotates +X toward +Y. The ray grid is horizontal-major from −80° to +80° inclusive at 10° intervals. Vertical rays at −10°, 0°, 10°, and 20° vary fastest. Pitch and roll do not tilt the 68-ray fan.

In `opaque`, a moving box qualifies only if a discrete beam hits its surface first. Static surfaces win equal-distance ties. Partial occlusion is visible if one beam reaches an exposed surface. A box between beams may be invisible even inside the continuous FOV. Boxes outside 4 m contribute no slot data. Slots are sorted by minimum qualifying surface distance, breaking ties by internal box index. Position, velocity and size for qualified boxes are ideal simulator-derived measurements.

In `transparent_dynamic`, physical depth is still opaque and shelves remain detectable. For slots, beams ignore static intersections and moving boxes still occlude one another. This is an idealized through-obstacle information channel. Full depth transparency would be a distinct experiment. No geometry, dynamics, collision rules, or seeds depend on the sensing condition. Map-prior access is independent. Fixed-peek uses the historical static waypoints and must be labeled as map-prior enabled.

## Scenario and flight

The ground terrain is 40×40 m with a 5 m border and 0.1 m grid. Twelve solid shelves measure 2.4×1.0×2.6 m, with centers at the Cartesian product of x = −4, 0, 4 and y = −3.9, −1.3, 1.3, 3.9. Five 0.44 m kinematic cubes follow the following trajectories. Each row gives center, sinusoidal amplitude, and base angular frequency in radians per second.

| Box | Center XYZ | Amplitude XYZ | Base frequency |
| --- | --- | --- | --- |
| 0 | (−2, 0, 1.2) | (0, 3.1, 0.1) | 0.70 |
| 1 | (2, 0, 1.2) | (0, 3.1, 0.1) | 0.85 |
| 2 | (0, 0.1, 1.2) | (4.5, 0, 0.1) | 0.45 |
| 3 | (−2, 3, 1.2) | (0, 0.7, 0.1) | 0.60 |
| 4 | (2, 3, 1.2) | (0, 0.7, 0.1) | 0.75 |

For each seed, draw phases uniformly from [0, 2π) and multiply frequencies by independent factors in [0.8, 1.2). Initial position is center plus amplitude times the sine of the phase. At each sim step use phase plus angular frequency times elapsed simulated time. Motion starts immediately with no proximity trigger. The stored scenario bank preserves the realized phases and frequencies.

The Hummingbird starts at (−6.5, 0, 1.2), zero velocity, identity quaternion, and a goal at (6.5, 0, 1.2). Physics, control, and sensor updates target 62 Hz in simulation time. Lee receives world-frame velocities with horizontal magnitude limited to 1.304 m/s and vertical velocity limited to ±0.45 m/s. The action has no yaw component. Lee uses current yaw as its target and the benchmark applies no separate yaw-rate limit. The reference rule settings are independent of the action envelope and are listed in `benchmark/config/rule/reference.yaml`.

## Evaluation

The pilot uses 12 paired seeds (10000 through 10011), one drone, and up to 1,600 control steps. Success means a 3D goal distance less than 0.4 m without collision. Collision includes swept intersection with shelves or relative moving boxes expanded by 0.20 m, and boundary failure outside |x| ≤ 7.8 m, |y| ≤ 5.5 m, or 0.35 ≤ z ≤ 2.2 m. Timeout is the step cap without collision or success. Report the three rates, static/dynamic/boundary flags, simulated duration, and accumulated 3D path length. Summarize time and path among successes and report their count. Sampled clearance is the smallest Euclidean distance from the unpadded drone center to each obstacle class at reset or any control sample. It is zero inside a box, excludes the floor and boundaries, and may miss between-sample minima.

## Historical protocol

Historical evaluation uses the original 144-beam world-fixed depth pattern with a heading mask and static depth only. Dynamic rows use a center visibility test with shelf occlusion and legacy goal-frame features. The simulator receives the historical 0.016 s request and reports the effective timestep. Historical PPO maps each goal-frame action component to ±1.2 m/s before rotation. The rule commands and PPO can therefore have different speed limits. Canonical evaluation uses the same policy weights through a shape and encoding adapter, with new sensor semantics and shared limits. Report this as zero-shot transfer. Historical and canonical results use distinct protocol identifiers.
