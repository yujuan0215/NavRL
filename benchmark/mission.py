"""Station service and team episode outcomes for opt-in shared scenarios."""
from dataclasses import dataclass, replace
from itertools import combinations
from math import dist, sqrt

from placements import ARRIVAL_RADIUS_M


@dataclass(frozen=True)
class Station:
    station_id: str
    position: tuple
    success_radius: float
    service_duration: float | None
    completed: bool = False


def stations_for(scenario):
    durations = scenario.station_service_durations_s
    if durations is None:
        durations = (None,) * len(scenario.stations)
    return tuple(Station(f'S{i:02d}', pos, ARRIVAL_RADIUS_M, duration)
                 for i, (pos, duration) in enumerate(zip(scenario.stations, durations), 1))


@dataclass(frozen=True)
class Safety:
    static_obstacle_collision: bool = False
    scripted_dynamic_obstacle_collision: bool = False
    uav_to_uav_collision: bool = False
    out_of_bounds: bool = False

    @property
    def failed(self):
        return (self.static_obstacle_collision or self.scripted_dynamic_obstacle_collision
                or self.uav_to_uav_collision or self.out_of_bounds)


def _inside_interval(start, end, center, radius):
    """Fraction of the linearly interpolated physics tick inside the open sphere."""
    offset = [a - c for a, c in zip(start, center)]
    delta = [b - a for a, b in zip(start, end)]
    a = sum(d * d for d in delta)
    b = sum(o * d for o, d in zip(offset, delta))
    c = sum(o * o for o in offset) - radius ** 2
    if a == 0:
        return (0.0, 1.0) if c < 0 else None
    disc = b * b - a * c
    if disc <= 0:
        return None
    root = sqrt(disc)
    first, last = max(0.0, (-b - root) / a), min(1.0, (-b + root) / a)
    return (first, last) if last > first else None


class Mission:
    def __init__(self, scenario):
        if scenario.station_service_durations_s is None:
            raise ValueError('mission execution requires explicit station_service_durations_s for all stations')
        self.scenario = scenario

    def reset(self, positions):
        self.stations = stations_for(self.scenario)
        self._dwell = [[0.0] * len(self.stations) for _ in positions]
        self.terminated = False
        self.truncated = False
        self.success = False
        self.stations = tuple(
            replace(station, completed=True)
            if station.service_duration == 0 and any(
                dist(p, station.position) < station.success_radius for p in positions
            ) else station
            for station in self.stations
        )

    def step(self, previous, positions, dt, elapsed, safety):
        if self.terminated or self.truncated:
            raise RuntimeError('reset the mission before stepping a completed episode')
        if not safety.failed:
            for j, station in enumerate(self.stations):
                if station.completed:
                    continue
                for i, (start, end) in enumerate(zip(previous, positions)):
                    interval = _inside_interval(start, end, station.position, station.success_radius)
                    if interval is None:
                        self._dwell[i][j] = 0.0
                        continue
                    first, last = interval
                    accrued = self._dwell[i][j] if first == 0.0 else 0.0
                    accrued += (last - first) * dt
                    if accrued >= station.service_duration - 1e-12:
                        self.stations = (*self.stations[:j], replace(station, completed=True),
                                         *self.stations[j + 1:])
                        break
                    self._dwell[i][j] = (
                        accrued if last == 1.0 and dist(end, station.position) < station.success_radius else 0.0
                    )
        self.success = (not safety.failed and all(s.completed for s in self.stations)
                        and (not self.scenario.return_to_base
                             or self.count_at_base(positions) == self.scenario.num_controlled_uavs))
        self.terminated = safety.failed or self.success
        self.truncated = not self.terminated and time_limit_reached(elapsed, self.scenario.max_episode_time_s)

    def count_at_base(self, positions):
        return count_at_base(positions, self.scenario.bases)


def time_limit_reached(elapsed, limit):
    return elapsed >= limit - 1e-12


def count_at_base(positions, bases):
    return sum(dist(pos, base) < ARRIVAL_RADIUS_M for pos, base in zip(positions, bases))


def minimum_separation(positions):
    return min((dist(a, b) for a, b in combinations(positions, 2)), default=None)
