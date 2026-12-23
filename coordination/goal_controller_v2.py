"""Direction-aware variant of examples/benchmark_controller.py (xinti 2026-12-23).

The shared GoalController zeroes horizontal speed whenever the ray straight
ahead of the body reads < 0.6 m, whatever direction it is commanded to fly.
In the warehouse a UAV whose nose ends up facing a shelf face while its next
A* waypoint is to the side therefore hovers forever (12 return-phase stalls
in the E5 warehouse pilots, all arms including base). This variant checks the
ray nearest to the commanded direction instead; everything else (speed, goal
following, 0.6 m threshold, elevation choice) is identical. If the commanded
direction is outside the sensor's field of view nothing is checked, exactly
as the shared controller never checks behind itself.
Research-only: canonical examples/benchmark_controller.py is untouched.
"""

import math

import torch

STANDARD_AZIMUTHS = tuple(range(-80, 81, 10))
STANDARD_ELEVATIONS = (-10, 0, 10, 20)
STANDARD_SHAPE = (len(STANDARD_AZIMUTHS), len(STANDARD_ELEVATIONS))


class DirectionalGoalController:
    def __init__(self, config):
        self.speed = float(config.get('speed', 0.6))
        self.steps = 0

    def reset(self, *, seed, map_prior):
        self.steps = 0

    def __call__(self, observation):
        self.steps += 1
        delta = observation['goal'] - observation['ego'][:3]
        action = delta / delta.norm().clamp_min(0.01) * self.speed
        depth = observation['depth']
        az = observation.get('azimuth_deg')
        el = observation.get('elevation_deg')
        if az is None and tuple(depth.shape) == STANDARD_SHAPE:
            # canonical config passes no axes; its grid is fixed by benchmark.yaml (sensor.horizontal
            # [-80, 80, 10], sensor.vertical [-10, 0, 10, 20]); index 8 / 1 are the forward rays
            az = depth.new_tensor(STANDARD_AZIMUTHS)
            el = depth.new_tensor(STANDARD_ELEVATIONS)
        if az is not None:
            w, x, y, z = (float(v) for v in observation['ego'][3:7])
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            want = math.degrees(math.atan2(float(action[1]), float(action[0])) - yaw)
            err = ((az - want + 180) % 360 - 180).abs()
            ray = err.argmin()
            spacing = float((az[1:] - az[:-1]).abs().min()) if az.numel() > 1 else 360.0
            elevation = el.abs().argmin()
            blocked = float(err[ray]) <= spacing / 2 + 1e-6 and depth[ray, elevation] < 0.6
        else:
            blocked = depth[depth.shape[0] // 2, 1] < 0.6
        if blocked:
            action[:2] = 0
        return action


def create(config):
    return DirectionalGoalController(config)
