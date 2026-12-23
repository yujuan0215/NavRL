"""Experiment perturbations that make shared open_multi seeds differ.

Not part of any method. Two independent, seed-determined perturbations:

* ``seed_durations(seed)``: a service-duration list per evaluation seed, passed
  as ``scenario.station_service_durations_s`` (known to the whole team through
  ``MissionView``). Changes the assignment problem from seed to seed.
* ``create`` (``--allocator coordination.perturb:create``): wraps the
  coordination allocator and holds each UAV at its base for a private start
  delay drawn from (episode seed, uav_id). The inner allocator is still called
  every tick, so its clock and observation history stay aligned; only its
  output is replaced by None (hover) until the delay ends. Teammates are not
  told: this is the plan/execution mismatch a belief model has to handle.

Settings: ``method.perturbation`` = {start_delay_max_s, start_delay_uavs}.
"""
import math

import numpy as np

from .allocator import create as create_inner
from .gru_schema import AssignmentReason

DURATION_CHOICES = (3.0, 5.0, 7.0)
DEFAULTS = dict(start_delay_max_s=8.0, start_delay_uavs='all')   # 'all' or 'one'


def seed_durations(seed, count=12, choices=DURATION_CHOICES):
    rng = np.random.default_rng([int(seed), 50021])
    return [float(x) for x in rng.choice(choices, size=count)]


def start_delays(seed, team_size, maximum, which='all'):
    rng = np.random.default_rng([int(seed), 70001])
    delays = rng.uniform(0.0, maximum, team_size)
    if which == 'one':
        keep = int(rng.integers(team_size))
        delays = np.where(np.arange(team_size) == keep, delays, 0.0)
    elif which != 'all':
        raise ValueError("perturbation.start_delay_uavs must be 'all' or 'one'")
    return [float(x) for x in delays]


class DelayedStart:
    def __init__(self, config):
        given = dict((config or {}).get('perturbation') or {})
        unknown = set(given) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'unknown method.perturbation keys: {sorted(unknown)}')
        self.p = {**DEFAULTS, **given}
        self.p['start_delay_max_s'] = float(self.p['start_delay_max_s'])
        if not math.isfinite(self.p['start_delay_max_s']) or self.p['start_delay_max_s'] < 0:
            raise ValueError('perturbation.start_delay_max_s must be finite and >= 0')
        self.inner = create_inner(config)
        self.team_size = (config.get('coordination') or {}).get('team_size') or 4
        self.reset(seed=0, map_prior=None)

    def reset(self, *, seed, map_prior=None):
        self.inner.reset(seed=seed, map_prior=map_prior)
        self.seed, self.calls, self.delay = int(seed), 0, None

    def __call__(self, view, observation):
        if self.delay is None:
            self.delay = start_delays(self.seed, int(self.team_size), self.p['start_delay_max_s'],
                                      self.p['start_delay_uavs'])[int(view.uav_id) - 1]
        t = self.calls / self.inner.p['frequency_hz']
        self.calls += 1
        selection = self.inner(view, observation)
        suppressed = t < self.delay and selection is not None
        result = None if suppressed else selection
        tick = getattr(self.inner, 'last_tick_record', None)
        if tick is not None:
            self.last_tick_record = dict(tick)
            self.last_tick_record['reason'] = int(
                AssignmentReason.DELAYED_START if suppressed else tick['reason']
            )
            self.last_tick_record['outer_assignment_station'] = result
        else:
            self.last_tick_record = dict(
                reason=int(AssignmentReason.DELAYED_START if suppressed
                           else AssignmentReason.UNKNOWN),
                outer_assignment_station=result,
            )
        return result

    def stats(self):
        s = self.inner.stats()
        if s is not None:
            s = {**s, 'start_delay_s': self.delay}
        return s

    def __getattr__(self, name):
        return getattr(self.inner, name)


def create(config):
    return DelayedStart(config)
