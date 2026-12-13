"""Resolve opt-in mission configuration without loading Isaac Sim."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path

from layout import shelves_for
from placements import BASE_POSITIONS, STATION_CONFIGS, validate_placements
from planner import NominalMap

PRESETS = ('open_single', 'warehouse_single', 'open_multi', 'warehouse_multi')
OBSTACLE_KEY = 'scenario.num_scripted_obstacles'
SCRIPTED_UAV_ALIAS = 'scenario.num_scripted_uavs'
REFERENCE_PATH = Path(__file__).resolve().parent / 'config/scenario/reference.yaml'


@dataclass(frozen=True)
class Scenario:
    layout: str
    num_scripted_obstacles: int
    stations: tuple
    bases: tuple
    station_service_durations_s: tuple | None
    max_episode_time_s: float
    return_to_base: bool
    nominal_map: NominalMap

    @property
    def num_controlled_uavs(self):
        return len(self.bases)


def apply_overrides(config, overrides):
    from omegaconf import OmegaConf

    updates = OmegaConf.from_dotlist(overrides)
    if OmegaConf.select(updates, SCRIPTED_UAV_ALIAS) is not None:
        if 'layout' not in config.scenario:
            raise ValueError(f'{SCRIPTED_UAV_ALIAS} requires an opt-in shared scenario')
        alias = updates.scenario.pop('num_scripted_uavs')
        if OBSTACLE_KEY in {entry.partition('=')[0] for entry in overrides}:
            if alias != OmegaConf.select(updates, OBSTACLE_KEY):
                raise ValueError(f'{OBSTACLE_KEY} and {SCRIPTED_UAV_ALIAS} disagree')
        else:
            OmegaConf.update(updates, OBSTACLE_KEY, alias)
    return OmegaConf.merge(config, updates)


def _choice(value, choices, name):
    if type(value) is not type(choices[0]) or value not in choices:
        raise ValueError(f'{name} must be one of {choices}')
    return value


def _seconds(value, name, *, positive):
    if type(value) not in (float, int) or not isfinite(value) or value < 0 or (positive and value == 0):
        requirement = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be finite and {requirement}')
    return float(value)


@lru_cache(maxsize=8)
def _placements(num_uavs, num_stations):
    from omegaconf import OmegaConf

    reference = OmegaConf.load(REFERENCE_PATH)
    warehouse = NominalMap(shelves_for(reference), tuple(reference.bounds))
    bases, stations = BASE_POSITIONS[:num_uavs], STATION_CONFIGS[num_stations]
    validate_placements(warehouse, bases, stations, reference)
    return warehouse, bases, stations


def resolve(config):
    from omegaconf import OmegaConf

    scene = config.scenario
    reference = OmegaConf.load(REFERENCE_PATH)
    if any(scene[key] != reference[key] for key in reference):
        raise ValueError('shared scenarios use the canonical Warehouse geometry and scripted trajectories')
    layout = _choice(scene.layout, ('open', 'warehouse'), 'layout')
    uavs = _choice(scene.num_controlled_uavs, (1, 4), 'num_controlled_uavs')
    obstacles = _choice(scene.num_scripted_obstacles, (0, 5), 'num_scripted_obstacles')
    count = _choice(scene.num_stations, (1, 4, 8, 12), 'num_stations')
    seconds = _seconds(scene.max_episode_time_s, 'max_episode_time_s', positive=True)
    if type(scene.return_to_base) is not bool:
        raise ValueError('return_to_base must be explicitly true or false')
    services = scene.station_service_durations_s
    if services is None and count == 1:
        services = (0.0,)
    elif services is not None:
        if not OmegaConf.is_list(services) or len(services) != count:
            raise ValueError('station_service_durations_s must supply one duration per station in ID order')
        services = tuple(_seconds(value, 'station service duration', positive=False) for value in services)
    warehouse, bases, stations = _placements(uavs, count)
    nominal_map = warehouse if layout == 'warehouse' else NominalMap((), warehouse.bounds)
    return Scenario(layout, obstacles, stations, bases, services, seconds, scene.return_to_base, nominal_map)
