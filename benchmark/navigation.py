"""Policy-facing packet, optional A* waypoints, and legacy PPO inference packing."""

from dataclasses import dataclass
from math import dist

import torch
from tensordict import TensorDict

from placements import ARRIVAL_RADIUS_M
from sensor import legacy_depth
from sensor_config import DYNAMIC_SLOTS


@dataclass(frozen=True)
class MissionView:
    uav_id: int
    base: tuple
    stations: tuple


class WaypointFollower:
    def __init__(self, planner):
        self.planner = planner
        self.destination = None
        self.waypoints = []

    def goal(self, pos, destination):
        if not self.planner.allows(pos):
            self.destination = None
            return self.planner.reentry_waypoint(pos)
        if destination != self.destination:
            self.waypoints = self.planner.plan(pos, destination)
            self.destination = destination
        elif not self.planner.clear_segment(pos, self.waypoints[0]):
            self.waypoints = self.planner.plan(pos, destination)
        while (len(self.waypoints) > 1
               and dist(pos[:2], self.waypoints[0][:2]) < ARRIVAL_RADIUS_M
               and self.planner.clear_segment(pos, self.waypoints[1])):
            self.waypoints.pop(0)
        return self.waypoints[0]


def ppo_inputs(observation, sensor, direction=None):
    """Pack one legal sensor packet into the historical PPO tensor contract."""
    ego, goal = observation['ego'], observation['goal']
    delta = goal - ego[:3]
    if direction is None:
        direction = delta.clone()
        direction[2] = 0
        if direction.norm() < 1e-6:
            w, x, y, z = ego[3:7]
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            direction = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)))
    x = direction / direction.norm()
    y = torch.stack((-x[1], x[0], torch.zeros_like(x[0])))
    basis = torch.stack((x, y, x.new_tensor((0., 0., 1.))), -1)
    relative_goal = (delta / delta.norm().clamp_min(1e-6)) @ basis
    state = torch.cat((relative_goal, delta[:2].norm()[None], delta[2:3], ego[7:10] @ basis))
    raw = observation['dynamic']
    valid = observation['dynamic_valid']
    if raw.shape != (DYNAMIC_SLOTS, 10) or valid.shape != (DYNAMIC_SLOTS,):
        raise ValueError(f'legacy PPO requires {DYNAMIC_SLOTS} dynamic rows of width 10 and a matching validity mask')
    relative, velocity = raw[:, :3] @ basis, raw[:, 3:6] @ basis
    slots = torch.cat((relative / relative.norm(dim=-1, keepdim=True).clamp_min(1e-6),
                       relative[:, :2].norm(dim=-1, keepdim=True), relative[:, 2:3], velocity,
                       raw[:, 6:7] / .25 - 1, raw[:, 8:9]), -1)
    slots = torch.where(valid[:, None], slots, 0.)
    lidar = legacy_depth(observation['depth'][None, None], sensor.max_range, sensor)
    return TensorDict({'agents': {'observation': {
        'state': state[None], 'lidar': lidar, 'direction': direction[None, None],
        'dynamic_obstacle': slots[None, None],
    }}}, batch_size=(1,))
