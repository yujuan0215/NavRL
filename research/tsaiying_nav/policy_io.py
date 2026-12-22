"""Observation packing and action decoding for tsaiying's planar-velocity + yaw PPO checkpoints.

No Isaac imports: used by the shared-runner adapter (adapter.py) and by the CPU tests.

Training contract being reproduced (output/shared-benchmark-v2-ppo/run.py, mirrored in junction_ppo/run.py):

* Architecture: the unchanged NavRL PPO (benchmark/reference_ppo.py; the training copy differs only in whitespace).
* Actor and critic share one feature extractor, so both consume the same canonical opaque inputs:
  - lidar (1, 36, 4): sensor.legacy_depth of the canonical 17 x 4 depth (moving returns included),
  - dynamic_obstacle (1, 5, 10): the five canonical opaque slots in the goal frame (warehouse_env packing),
  - state (10,): the 8 NavRL goal-frame features + (cos, sin) of the UAV yaw,
  - direction (1, 3): the goal frame, fixed when the goal is assigned (NavRL ``target_dir``, set at reset).
* Action (3,): Beta mean ``n`` in [0, 1]^3, ``a = 2 n - 1``;
  goal-frame velocity (a0 * 1.2, a1 * 0.8) m/s rotated to the world, absolute world heading target
  a2 * 0.5 * pi rad (the NavRL VelController scales the yaw action by pi),
  vertical velocity from an altitude hold 1.5 * (1.2 - z) clamped to the vertical limit.
  The horizontal vector is clamped to the shared envelope (1.3038 m/s) in both training and the runner.
"""
from dataclasses import dataclass
import math

import torch

STATE_DIM = 10
ACTION_DIM = 3
FORWARD_SCALE = 1.2          # goal-frame x velocity at |a0| = 1, m/s
LATERAL_SCALE = 0.8          # goal-frame y velocity at |a1| = 1, m/s
YAW_TARGET_SCALE = 0.5 * math.pi   # absolute heading target at |a2| = 1, rad (world frame)
ALTITUDE_GAIN = 1.5          # 1/s


@dataclass
class Decoded:
    velocity: torch.Tensor   # (3,) world-frame m/s sent to the shared runner
    yaw_target: float        # world heading (rad) the checkpoint requested; not applied through the shared XYZ interface


def yaw_of(quaternion):
    w, x, y, z = (float(v) for v in quaternion)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def goal_direction(ego, goal):
    """Horizontal goal frame for a newly assigned goal; falls back to the current heading."""
    direction = (goal - ego[:3]).clone()
    direction[2] = 0
    if direction.norm() < 1e-6:
        yaw = yaw_of(ego[3:7])
        direction = ego.new_tensor((math.cos(yaw), math.sin(yaw), 0.))
    return direction / direction.norm()


def heading_features(ego, direction, frame):
    """(cos, sin) of the yaw. ``goal``: relative to the goal frame (equals the world yaw in training, where the
    goal frame was +x); ``world``: absolute world yaw, exactly as computed in training."""
    yaw = yaw_of(ego[3:7])
    if frame == 'goal':
        yaw -= math.atan2(float(direction[1]), float(direction[0]))
    elif frame != 'world':
        raise ValueError(f'unknown yaw frame {frame!r}')
    return ego.new_tensor((math.cos(yaw), math.sin(yaw)))


def pack(observation, sensor, direction, yaw_frame='goal'):
    """Shared per-UAV packet -> the checkpoint's TensorDict (batch 1)."""
    from navigation import ppo_inputs

    td = ppo_inputs(observation, sensor, direction=direction)
    state = td['agents', 'observation', 'state']
    extra = heading_features(observation['ego'], direction, yaw_frame).to(state)
    td['agents', 'observation', 'state'] = torch.cat((state, extra[None]), -1)
    return td


def decode(normalized, direction, altitude, altitude_target, vertical_limit):
    """Beta mean in [0, 1]^3 -> world XYZ velocity and the requested absolute heading."""
    from utils import vec_to_world

    a = 2 * normalized.reshape(ACTION_DIM) - 1
    local = torch.stack((a[0] * FORWARD_SCALE, a[1] * LATERAL_SCALE, torch.zeros_like(a[0])))
    planar = vec_to_world(local[None, None], direction.to(local)[None, None]).reshape(3)[:2]
    vertical = max(-vertical_limit, min(vertical_limit, ALTITUDE_GAIN * (altitude_target - float(altitude))))
    velocity = torch.cat((planar, planar.new_tensor((vertical,))))
    return Decoded(velocity=velocity, yaw_target=float(a[2]) * YAW_TARGET_SCALE)
