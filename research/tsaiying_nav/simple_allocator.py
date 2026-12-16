"""Placeholder station allocator for running a local navigation policy in S2/S3 (not a coordination method).

Deterministic and communication-free: UAV k (1-based) of N serves the stations whose index is congruent to k-1
modulo N, nearest first from its own base, skipping completed stations. It sees only the legal MissionView
(own base, station snapshots with global completion flags). N defaults to 4 (the shared team size).
"""
from math import dist


class ModuloAllocator:
    def __init__(self, config):
        self.team = int(config.get('team_size', 4))

    def reset(self, *, seed, map_prior):
        pass

    def __call__(self, view, observation):
        mine = [s for i, s in enumerate(view.stations) if i % self.team == view.uav_id - 1 and not s.completed]
        if not mine:
            return None
        return min(mine, key=lambda s: dist(view.base[:2], s.position[:2])).station_id


def create(config):
    return ModuloAllocator(config)
