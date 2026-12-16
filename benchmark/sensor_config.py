"""Validate LiDAR geometry and resolve beam counts without importing PyTorch."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import isclose, isfinite
from sys import maxsize


_ANGLE_TOLERANCE = 1e-8
_FLOAT32_MIN_POSITIVE = float.fromhex('0x1p-149')
_FLOAT32_MAX = float.fromhex('0x1.fffffep127')
_PPO_ELEVATIONS = (-10, 0, 10, 20)
DYNAMIC_SLOTS = 5


@dataclass(frozen=True)
class RayGrid:
    start: float
    stop: float
    interval: float
    azimuth_beams: int
    elevations: tuple

    @property
    def shape(self):
        return self.azimuth_beams, len(self.elevations)

    @property
    def azimuths(self):
        return tuple(self.start + index * self.interval for index in range(self.azimuth_beams))

    def describe(self, max_range):
        horizontal, vertical = self.shape
        return dict(horizontal_fov_deg=self.stop - self.start, horizontal_interval_deg=self.interval,
                    horizontal_beams=horizontal, vertical_angles_deg=list(self.elevations),
                    vertical_beams=vertical, total_rays=horizontal * vertical, max_range_m=max_range,
                    native_depth_shape=list(self.shape), dynamic_slots=DYNAMIC_SLOTS)


def _angles(values, name):
    if not isinstance(values, Sequence) or not values or any(
        type(value) not in (int, float) or not -360 <= value <= 360 for value in values
    ):
        raise ValueError(f'sensor.{name} must be a nonempty list of finite angles in [-360, 360] degrees')
    return tuple(values)


@lru_cache(maxsize=32)
def _grid(horizontal, elevations):
    if len(horizontal) != 3:
        raise ValueError('sensor.horizontal must contain [start, stop, interval] in degrees')
    start, stop, interval = horizontal
    span = stop - start
    if not 0 <= span <= 360 or interval <= 0:
        raise ValueError('sensor.horizontal requires an ordered span of 0 to 360 degrees and a positive interval')
    intervals = span / interval
    if not isfinite(intervals) or intervals >= maxsize or not isclose(
        intervals, round(intervals), rel_tol=0, abs_tol=_ANGLE_TOLERANCE
    ):
        raise ValueError('sensor.horizontal interval must divide the span into whole ray intervals')
    if not all(-90 < angle < 90 for angle in elevations) or any(
        a >= b for a, b in zip(elevations, elevations[1:])
    ):
        raise ValueError('sensor.vertical requires increasing elevations strictly between -90 and 90 degrees')
    steps = round(intervals)
    if span > 0 and steps == 0:
        raise ValueError('sensor.horizontal interval must divide the span into whole ray intervals')
    # A full circle samples the seam once. A partial fan includes both endpoints.
    beams = steps if span == 360 else steps + 1
    return RayGrid(start, stop, interval, beams, elevations)


def ray_grid(cfg):
    return _grid(_angles(cfg.horizontal, 'horizontal'), _angles(cfg.vertical, 'vertical'))


def validate_sensor(cfg):
    grid = ray_grid(cfg)
    if (type(cfg.max_range) not in (int, float)
            or not _FLOAT32_MIN_POSITIVE <= cfg.max_range <= _FLOAT32_MAX):
        raise ValueError('sensor.max_range must be a positive finite range in meters representable as float32')
    if type(cfg.slots) is not int or cfg.slots != DYNAMIC_SLOTS:
        raise ValueError(f'sensor.slots must be {DYNAMIC_SLOTS} for the shared dynamic observation interface')
    return grid


@lru_cache(maxsize=32)
def legacy_ppo_bins(grid):
    if grid.elevations == _PPO_ELEVATIONS and grid.azimuth_beams <= 36:
        scaled = tuple(angle / 10 for angle in grid.azimuths)
        bins = tuple(round(angle) % 36 for angle in scaled)
        if len(set(bins)) == len(bins) and all(
            isclose(angle, round(angle), rel_tol=0, abs_tol=_ANGLE_TOLERANCE) for angle in scaled
        ):
            return bins
    raise ValueError(
        'legacy PPO checkpoint requires azimuths on distinct 10-degree bins and elevations '
        f'{list(_PPO_ELEVATIONS)} in order. The configured native grid is {grid.shape}. '
        'Select a compatible sensor grid or use --method module:factory with a compatible policy.'
    )
