"""Seeded random station routes for the full 12-station open_multi / warehouse_multi: every episode shuffles the stations and gives
each UAV three of them in random order (all UAVs derive the same draw from the seed; no allocation decision, not a coordination
method). A UAV returns to its base when its own stations are done. Tests a navigation policy on 12 different situations with
service times and crossing routes; needs the return_to_base command of the shared runner (5c61b82)."""
import random


class RandomAssignment:
    def __init__(self, config):
        pass

    def reset(self, *, seed, map_prior):
        self.order = list(range(12))
        random.Random(1000 + int(seed)).shuffle(self.order)

    def __call__(self, view, observation):
        n = len(view.stations)
        for k in [j for j in self.order if j < n][view.uav_id - 1::4]:
            if not view.stations[k].completed:
                return view.stations[k].station_id
        return {'action': 'return_to_base'}


def create(config):
    return RandomAssignment(config)
