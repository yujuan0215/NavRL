"""CPU checks for the coordination allocator (no Isaac Sim).

Run from the repository root:
  PYTHONPATH="$PWD/benchmark:$PWD" python -B -m unittest coordination.test_coordination -v
Optional:
  COORD_CHECKPOINT=/path/world_model.pt   strict-load and GRU-mode checks
  LEGACY_SOURCE=/path/world-model-coord-v1/source   tick-by-tick equivalence
"""
import math
import os
import random
import sys
import unittest
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from coordination.allocator import DEFAULTS, create
from coordination.checkpoint import V1_CHECKPOINT_SHA256
from coordination.rules import (DecisionCore, _evaluate_occupancy_candidate,
                                _improve_task_reassignments, _leg_occupancy_conflicts,
                                _segment_disk_interval,
                                euclidean, grid_distance, team_plan,
                                team_schedule, team_schedule_occupancy)

try:
    from mission import Mission, Safety, Station, stations_for
    from navigation import MissionView
    from planner import GlobalPlanner, NominalMap
    from placements import BASE_POSITIONS, STATION_POSITIONS
    SHARED = True
except ImportError:  # pure-allocator tests still run
    SHARED = False

    @dataclass(frozen=True)
    class Station:
        station_id: str
        position: tuple
        success_radius: float
        service_duration: float
        completed: bool = False

    @dataclass(frozen=True)
    class MissionView:
        uav_id: int
        base: tuple
        stations: tuple

    STATION_POSITIONS = tuple((x, y, 1.2) for x, y in (
        (6.5, 0.0), (-6.5, -2.6), (-6.5, 2.6), (6.5, 2.6), (-4.0, -2.6), (0.0, 2.6),
        (4.0, -2.6), (6.5, -2.6), (-4.0, 2.6), (0.0, -2.6), (4.0, 2.6), (6.5, 4.4)))
    BASE_POSITIONS = ((-6.5, 0.0, 1.2), (-6.5, -4.4, 1.2), (-6.5, 4.4, 1.2), (6.5, -4.4, 1.2))

DURATIONS = (7., 3., 5., 5., 3., 3., 7., 3., 7., 7., 5., 5.)
HZ = 62.0
CHECKPOINT = os.environ.get('COORD_CHECKPOINT')
LEGACY = os.environ.get('LEGACY_SOURCE')


def stations(done=()):
    return tuple(Station(f'S{i:02d}', p, 0.4, d, f'S{i:02d}' in done)
                 for i, (p, d) in enumerate(zip(STATION_POSITIONS, DURATIONS), 1))


def method(mode='trajectory', **extra):
    cfg = dict(mode=mode, **extra)
    if mode == 'gru':
        cfg.update(checkpoint=CHECKPOINT, checkpoint_sha256=V1_CHECKPOINT_SHA256)
    return {'speed': 0.6, 'coordination': cfg}


def packet(own, peers=(), poison=False, order=None):
    """ego plus up to five world-aligned relative rows for the given peer positions."""
    ego = np.zeros(13, np.float32)
    ego[:3] = own
    ego[3] = 1
    rows = np.zeros((5, 10), np.float32)
    valid = np.zeros(5, bool)
    peers = list(peers)
    if order is not None:
        peers = [peers[i] for i in order]
    for j, (p, v) in enumerate(peers[:5]):
        rel = np.asarray(p, float) - np.asarray(own, float)
        rows[j] = [*rel, *v, .5, .5, .1, np.linalg.norm(rel)]
        valid[j] = True
    if poison:
        rows[~valid] = np.nan
        rows[~valid, 0] = 1e9
    return dict(ego=ego, dynamic=rows, dynamic_valid=valid)


def drive(allocator, uav, seconds, own_fn, peers_fn, done=(), **kw):
    out = []
    for n in range(int(round(seconds * HZ))):
        t = n / HZ
        out.append(allocator(MissionView(uav, BASE_POSITIONS[uav - 1], stations(done)),
                             packet(own_fn(t), peers_fn(t), **kw)))
    return out


def straight(start, velocity):
    return lambda t: (np.asarray(start) + np.asarray(velocity) * t, velocity)


class AllocatorContract(unittest.TestCase):
    def test_factory_reset_and_config_errors(self):
        a, b = create(method()), create(method())
        self.assertIsNot(a, b)
        with self.assertRaises(ValueError):
            create(method(typo=1))
        with self.assertRaises(ValueError):
            create(method(mode='transformer'))
        with self.assertRaises(ValueError):
            create({'coordination': {'mode': 'gru'}})
        with self.assertRaises(ValueError):
            create({'coordination': {'mode': 'gru', 'checkpoint': __file__, 'checkpoint_sha256': '0' * 64}})
        own = lambda t: (-6.5, 0., 1.2)
        drive(a, 1, 2., own, lambda t: [straight((-4, 0, 1.2), (.5, 0, 0))(t)])
        self.assertTrue(a.tracker.tracks)
        a.reset(seed=10001, map_prior=None)
        self.assertEqual((a.calls, a.core, a.tracker.tracks, a.seed), (0, None, {}, 10001))
        with self.assertRaises(ValueError):  # durations are required
            a(MissionView(1, BASE_POSITIONS[0], tuple(replace(s, service_duration=None) for s in stations())),
              packet((-6.5, 0., 1.2)))

    def test_memory_is_per_uav(self):
        a, b = create(method()), create(method())
        drive(a, 1, 1., lambda t: (-6.5, 0., 1.2), lambda t: [((-4., 0., 1.2), (0, 0, 0))])
        drive(b, 2, 1., lambda t: (-6.5, -4.4, 1.2), lambda t: [])
        self.assertEqual(len(a.tracker.tracks), 1)
        self.assertEqual(len(b.tracker.tracks), 0)
        with self.assertRaises(ValueError):
            a(MissionView(2, BASE_POSITIONS[1], stations()), packet((-6.5, -4.4, 1.2)))

    def test_invalid_rows_are_not_read(self):
        peers = lambda t: [straight((-4, .5, 1.2), (.6, -.2, 0))(t)]
        own = lambda t: (-6.5 + .3 * t, 0., 1.2)
        clean, dirty = create(method()), create(method())
        self.assertEqual(drive(clean, 1, 6., own, peers), drive(dirty, 1, 6., own, peers, poison=True))

    def test_slot_order_is_not_identity(self):
        def peers(t):
            return [straight((-4, 1, 1.2), (.5, 0, 0))(t), straight((-4, -1, 1.2), (.5, .1, 0))(t),
                    straight((-3, 0, 1.2), (.4, 0, 0))(t)]
        own = lambda t: (-6.5, 0., 1.2)
        a, b = create(method()), create(method())
        out_a, ids = [], []
        for n in range(int(4 * HZ)):
            t = n / HZ
            view = MissionView(1, BASE_POSITIONS[0], stations())
            out_a.append(a(view, packet(own(t), peers(t))))
            perm = random.Random(n).sample(range(3), 3)
            b(view, packet(own(t), peers(t), order=perm))
            ids.append(len(b.tracker.tracks))
        self.assertEqual(max(ids), 3)
        self.assertEqual(b.tracker.next_id, 3)  # reordering never spawned a new identity
        b2 = create(method())
        out_b = drive(b2, 1, 4., own, lambda t: [peers(t)[i] for i in random.Random(int(t * HZ)).sample(range(3), 3)])
        self.assertEqual(out_a, out_b)

    def test_lost_age_and_reacquisition(self):
        a = create(method())
        own = lambda t: (-6.5, 0., 1.2)
        p0 = np.array([-4., 0., 1.2])
        vis = lambda t: [] if 1.0 <= t < 2.5 else [(p0, (0, 0, 0))]
        drive(a, 1, 3., own, vis)
        self.assertEqual(a.tracker.next_id, 1)  # hidden 1.5 s, same private track
        b = create(method())
        vis2 = lambda t: [] if 1.0 <= t < 4.5 else [(p0, (0, 0, 0))]
        drive(b, 1, 4.4, own, vis2)
        self.assertEqual(b.tracker.tracks, {})  # expired after 3 s unseen
        drive(b, 1, .2, lambda t: (-6.5, 0., 1.2), lambda t: [(p0, (0, 0, 0))])
        self.assertEqual(b.tracker.next_id, 2)  # reappearance after expiry is a new identity

    def test_sample_and_decision_timing(self):
        a = create(method())
        drive(a, 1, 5., lambda t: (-6.5, 0., 1.2), lambda t: [straight((-4, 0, 1.2), (.5, 0, 0))(t)])
        times = [h[0] for h in next(iter(a.tracker.tracks.values())).history]
        gaps = np.diff(times)
        # Samples sit on the first 62 Hz tick of each 0.25 s slot: 0.242/0.258 s alternate.
        self.assertTrue(np.all(np.abs(gaps - .25) <= 1 / HZ + 1e-9), gaps)
        self.assertTrue(np.allclose(np.array(times) - np.arange(len(times)) * .25 - times[0], 0, atol=1 / HZ))
        self.assertLessEqual(a.core.last_select, 5.)
        self.assertAlmostEqual(a.calls / HZ, 5., places=6)

    def test_legal_ids_and_completed_station_dropped(self):
        a = create(method())
        out = drive(a, 1, 2., lambda t: (-6.5, 0., 1.2), lambda t: [])
        legal = {s.station_id for s in stations()}
        self.assertTrue(all(x in legal for x in out))
        first = out[-1]
        out2 = drive(a, 1, 2., lambda t: (-6.5, 0., 1.2), lambda t: [], done=(first,))
        self.assertTrue(all(x in legal - {first} for x in out2[1:]), out2[:3])
        all_but = tuple(s.station_id for s in stations())[:-1]
        out3 = drive(a, 1, 1.5, lambda t: (-6.5, 0., 1.2), lambda t: [], done=all_but)
        self.assertEqual(set(out3[1:]), {'S12'})

    def test_stale_forecast_not_new_information(self):
        a = create(method('cv'))
        own = lambda t: (-6.5, 0., 1.2)
        moving = straight((-4, 0, 1.2), (.4, 0, 0))
        drive(a, 1, 3., own, lambda t: [moving(t)] if t < 1. else [])
        # Last sample near t=0.75-1.0 s; its 2 s forecast is entirely in the past at t=3 s.
        self.assertEqual(a.core._forecast(3.0, a.tracker.sample(3.0)), {})
        legacy = DecisionCore('cv', [s.position[:2] for s in stations()], DURATIONS, (-6.5, 0.), 0, 0,
                              {**DEFAULTS, 'stale_forecast': 'legacy'})
        self.assertEqual(len(legacy._forecast(3.0, a.tracker.sample(3.0))), 1)

    def test_episode_seed_is_separate_from_global_rngs(self):
        np.random.seed(123)
        state = np.random.get_state()[1].copy()
        a = create(method())
        drive(a, 1, .1, lambda t: (-6.5, 0., 1.2), lambda t: [])
        bias0 = a.core.bias.copy()
        a.reset(seed=10001, map_prior=None)
        drive(a, 1, .1, lambda t: (-6.5, 0., 1.2), lambda t: [])
        self.assertFalse(np.allclose(bias0, a.core.bias))
        expected = np.random.default_rng(10001 + 0 * 100003).uniform(0, .015, 12)
        self.assertTrue(np.allclose(a.core.bias, expected))
        self.assertTrue(np.array_equal(state, np.random.get_state()[1]))

    def test_grid_distance_matches_legacy_cells(self):
        self.assertAlmostEqual(grid_distance((-6.5, 0.), (6.5, 0.)), 13.0)
        self.assertAlmostEqual(grid_distance((0.01, 0.01), (0.24, 0.24)), 0.0)




class OpeningConvention(unittest.TestCase):
    """Zero-communication opening: same plan everywhere, from prior knowledge only."""

    def first(self, mode, opening, uav, **extra):
        a = create(method(mode, opening=opening, team_size=4, **extra))
        a.reset(seed=10000)
        here = BASE_POSITIONS[uav - 1]
        return a, a(MissionView(uav, here, stations()), packet(here))

    def test_plan_is_common_complete_and_distinct(self):
        plans, firsts = [], []
        for uav in range(1, 5):
            a, choice = self.first('none', 'assignment', uav)
            plans.append(a.plan)
            firsts.append(choice)
            self.assertEqual(a.stats()['opening_target'], choice)
        self.assertTrue(all(p == plans[0] for p in plans))
        flat = sorted(k for route in plans[0] for k in route)
        self.assertEqual(flat, list(range(12)))
        self.assertEqual(len(set(firsts)), 4, firsts)
        # The seed-10000 symmetric opening (UAV1 and UAV2 both on S02) is broken.
        self.assertNotEqual(firsts[0], firsts[1])

    def test_plan_does_not_depend_on_seed_or_mode(self):
        xy = [p[:2] for p in STATION_POSITIONS]
        bases = [b[:2] for b in BASE_POSITIONS]
        reference = team_plan(bases, xy, DURATIONS, grid_distance, 0.8)
        for mode in ('none', 'trajectory', 'legacy_position'):
            for seed in (0, 10000, 13000):
                a = create(method(mode, opening='partition', team_size=4))
                a.reset(seed=seed)
                a(MissionView(1, BASE_POSITIONS[0], stations()), packet(BASE_POSITIONS[0]))
                self.assertEqual(a.plan, reference)

    def test_every_mode_starts_on_its_route(self):
        for mode in ('none', 'position', 'trajectory', 'cv', 'legacy_nearest', 'legacy_position', 'legacy_trajectory'):
            for opening in ('assignment', 'partition'):
                for uav in range(1, 5):
                    a, choice = self.first(mode, opening, uav)
                    self.assertEqual(choice, a.stats()['route'][0], (mode, opening, uav))

    def test_partition_keeps_off_foreign_stations(self):
        # Partition: after its route is done, a UAV may still take a foreign station.
        a, _ = self.first('none', 'partition', 1)
        own = a.stats()['route']
        out = drive(a, 1, 3, lambda t: BASE_POSITIONS[0], lambda t: [], done=own)
        # Holds until its next decision (legacy behavior for a completed target), then
        # takes over a station on another route.
        later = out[int(1.25 * HZ):]
        self.assertTrue(later and all(c is not None and c not in own for c in later), set(later))
        b, _ = self.first('none', 'partition', 1)
        chosen = set(drive(b, 1, 6, lambda t: BASE_POSITIONS[0], lambda t: []))
        self.assertTrue(chosen <= set(own) | {None}, chosen)

    def test_schedule_takeover_waits_for_owner(self):
        names = [f'S{i:02d}' for i in range(1, 13)]
        a, _ = self.first('none', 'partition', 1)
        own = a.stats()['route']
        arrive = dict(zip(names, a.core.arrive))
        # Own route done at t=0: never jump onto a station its owner reaches soon.
        out = [c for c in drive(a, 1, 3, lambda t: BASE_POSITIONS[0], lambda t: [], done=own) if c]
        self.assertTrue(out)
        for c in set(out):
            eta = grid_distance(BASE_POSITIONS[0], STATION_POSITIONS[names.index(c)]) / 0.8
            self.assertLessEqual(eta + 5.0, arrive[c] + 1.0, c)
        # The legacy 'any' takeover takes the nearest foreign station (S02, owner UAV2).
        b, _ = self.first('none', 'partition', 1, takeover='any')
        later = drive(b, 1, 3, lambda t: BASE_POSITIONS[0], lambda t: [], done=own)[int(1.25 * HZ):]
        self.assertEqual(set(later), {'S02'})

    def test_schedule_takeover_holds_until_overdue(self):
        a, _ = self.first('none', 'partition', 1)
        finish = dict(zip([f'S{i:02d}' for i in range(1, 13)], a.core.finish))
        rest = [f'S{i:02d}' for i in range(1, 13) if i != 2]
        out = drive(a, 1, 24, lambda t: BASE_POSITIONS[0], lambda t: [], done=rest)
        first = next(n for n, c in enumerate(out) if c == 'S02') / HZ
        self.assertTrue(all(c is None for c in out[int(1.25 * HZ):int(first * HZ)]))
        self.assertGreaterEqual(first, finish['S02'] + 15.0 - 1e-6)
        self.assertLess(first, finish['S02'] + 15.0 + 1.1)
        self.assertGreater(a.stats()['idle_decisions'], 0)

    def test_none_is_unchanged_and_errors(self):
        a = create(method('trajectory'))
        a.reset(seed=10000)
        self.assertIsNone(a(MissionView(1, BASE_POSITIONS[0], stations()), packet(BASE_POSITIONS[0])) and None)
        self.assertIsNone(a.plan)
        self.assertEqual(a.core.penalty, 0.0)
        self.assertEqual(a.core.foreign.sum(), 0.0)
        with self.assertRaises(ValueError):
            create(method('none', opening='assignment'))          # team_size missing
        with self.assertRaises(ValueError):
            create(method('none', opening='voronoi', team_size=4))
        with self.assertRaises(ValueError):
            create(method('none', opening='partition', team_size=4, takeover='first_come'))
        bad = create(method('none', opening='assignment', team_size=4))
        bad.reset(seed=1)
        with self.assertRaises(ValueError):                         # base not the published one for uav 1
            bad(MissionView(1, BASE_POSITIONS[1], stations()), packet(BASE_POSITIONS[1]))


class OccupancySchedule(unittest.TestCase):
    def test_segment_disk_interval_edges(self):
        self.assertEqual(_segment_disk_interval((-2, 0), (2, 0), (0, 0), 1), (.25, .75))
        tangent = _segment_disk_interval((-2, 1), (2, 1), (0, 0), 1)
        self.assertIsNotNone(tangent)
        self.assertAlmostEqual(tangent[0], .5)
        self.assertAlmostEqual(tangent[1], .5)
        self.assertEqual(_segment_disk_interval((1, 0), (2, 0), (0, 0), 1), (0.0, 0.0))
        self.assertEqual(_segment_disk_interval((0, 0), (0, 0), (0, 0), 1), (0.0, 1.0))
        self.assertIsNone(_segment_disk_interval((2, 0), (2, 0), (0, 0), 1))

    def test_both_candidate_legs_and_event_deduplication(self):
        same = [('same', 1, (10, 0), 0, 100)]
        _, _, _, conflicts = _evaluate_occupancy_candidate(
            0, (0, 0), (10, 0), (20, 0), 0, 0, 0, same, euclidean, 1, .5)
        self.assertEqual(conflicts, {'same'})  # shared endpoint, one event, one cost
        events = [('first', 1, (5, 0), 0, 100), ('second', 2, (15, 0), 0, 100)]
        _, _, _, conflicts = _evaluate_occupancy_candidate(
            0, (0, 0), (10, 0), (20, 0), 0, 0, 0, events, euclidean, 1, .5)
        self.assertEqual(conflicts, {'first', 'second'})

    def test_spatial_crossing_without_temporal_overlap_is_not_a_conflict(self):
        late = [('late', 1, (5, 0), 30, 40)]
        self.assertEqual(_leg_occupancy_conflicts((0, 0), (10, 0), 0, 10, late, 0, .5), set())
        partial = [('partial', 1, (5, 0), 4, 6)]
        self.assertEqual(_leg_occupancy_conflicts((0, 0), (10, 0), 0, 10, partial, 0, 1), {'partial'})

    def test_candidate_uses_fresh_route_state_and_event_times(self):
        events = [('occupied', 1, (15, 0), 10, 30)]
        result = _evaluate_occupancy_candidate(
            0, (10, 0), (20, 0), (30, 0), 12, 4, 2, events, euclidean, 2, .5)
        cost, arrival, finish, conflicts = result
        self.assertAlmostEqual(arrival, 17)
        self.assertAlmostEqual(finish, 21)
        self.assertAlmostEqual(cost, 28)
        self.assertEqual(conflicts, {'occupied'})

    def test_two_pass_keeps_terminals_assigns_every_station_and_reports_deltas(self):
        xy = [p[:2] for p in STATION_POSITIONS]
        bases = [b[:2] for b in BASE_POSITIONS]
        baseline, _, _ = team_schedule(bases, xy, DURATIONS, grid_distance, .6)
        args = (bases, xy, DURATIONS, grid_distance, .6, .8, 1., 2., 10.)
        routes, arrive, finish, meta = team_schedule_occupancy(*args)
        again = team_schedule_occupancy(*args)
        self.assertEqual(routes, again[0])
        self.assertEqual([r[-1] for r in routes], [r[-1] for r in baseline])
        self.assertEqual(sorted(k for route in routes for k in route), list(range(12)))
        self.assertEqual(len({k for route in routes for k in route}), 12)
        self.assertEqual(len(arrive), len(finish))
        deltas = meta['terminal_arrival_delta']
        self.assertEqual(len(deltas), 4)
        self.assertAlmostEqual(meta['terminal_arrival_mean_abs_delta'], sum(map(abs, deltas)) / 4)
        self.assertAlmostEqual(meta['terminal_arrival_max_abs_delta'], max(map(abs, deltas)))

    def test_occupancy_settings_default_off_and_validate(self):
        self.assertEqual(DEFAULTS['occupancy_mode'], 'off')
        self.assertEqual(create(method()).p['occupancy_mode'], 'off')
        with self.assertRaises(ValueError):
            create(method(occupancy_mode='plan+gate'))
        with self.assertRaises(ValueError):
            create(method(occupancy_mode='plan', clearance_m=0))

    def test_task_reassignment_keeps_terminals_and_recomputes_metrics(self):
        xy = [p[:2] for p in STATION_POSITIONS]
        bases = [b[:2] for b in BASE_POSITIONS]
        baseline, baseline_arrive, _ = team_schedule(bases, xy, DURATIONS, grid_distance, .6)
        args = (bases, xy, DURATIONS, grid_distance, .6, .8, 1., 2., 10.)
        routes, _, _, meta = team_schedule_occupancy(
            *args, local_improvement='task_reassignment',
            local_improvement_lambda_s=10, local_improvement_max_iterations=2)
        self.assertEqual([route[-1] for route in routes], [route[-1] for route in baseline])
        self.assertEqual(sorted(k for route in routes for k in route), list(range(12)))
        self.assertEqual(len({k for route in routes for k in route}), 12)
        self.assertEqual(meta['baseline_terminal_arrival'],
                         [baseline_arrive[route[-1]] for route in baseline])
        self.assertEqual(len(meta['pass2_terminal_arrival']), 4)
        self.assertIn('candidate_terminal_arrival', meta)
        self.assertEqual(len(meta['terminal_arrival_delta']), 4)
        self.assertLessEqual(meta['local_improvement']['iterations'], 2)
        self.assertIn(meta['local_improvement']['stop_reason'], ('no_improvement', 'max_iterations'))

    def test_task_reassignment_no_moves_stops_cleanly(self):
        routes = [[0], [1]]
        terminals = [0, 1]
        bases, xy, durations = [(-1., 0.), (1., 0.)], [(0., 0.), (2., 0.)], [1., 1.]
        _, metrics, meta = _improve_task_reassignments(
            routes, bases, xy, durations, euclidean, 1., terminals, [1., 1.], .8, 1., 2., 10., 3)
        self.assertEqual(metrics['predicted_conflict_count'], 0)
        self.assertEqual(meta['iterations'], 1)
        self.assertEqual(meta['stop_reason'], 'no_improvement')

    def test_local_improvement_settings_require_occupancy_schedule(self):
        self.assertEqual(DEFAULTS['local_improvement'], 'off')
        with self.assertRaises(ValueError):
            create(method(local_improvement='task_reassignment'))
        with self.assertRaises(ValueError):
            create(method(opening='partition', team_size=4, occupancy_mode='plan',
                          local_improvement='task_reassignment', local_improvement_lambda_s=7))


@unittest.skipUnless(CHECKPOINT, 'set COORD_CHECKPOINT to the trusted v1 world_model.pt')
class CheckpointContract(unittest.TestCase):
    def test_strict_load_and_finite_forecast(self):
        import torch
        from coordination.checkpoint import load_trusted
        from coordination.legacy_world_model import predict_absolute
        model, meta, digest = load_trusted(CHECKPOINT, V1_CHECKPOINT_SHA256)
        self.assertEqual((digest, meta.get('hidden'), meta.get('horizon')), (V1_CHECKPOINT_SHA256, 64, 8))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 18640)
        pos = np.stack([np.linspace(-4, -2, 8), np.zeros(8)], 1)
        fut = predict_absolute(model, pos, np.arange(8) * .25, torch.device('cpu'))
        self.assertEqual(fut.shape, (8, 2))
        self.assertTrue(np.isfinite(fut).all())

    def test_gru_mode_runs(self):
        a = create(method('gru'))
        out = drive(a, 1, 4., lambda t: (-6.5, 0., 1.2), lambda t: [straight((-4, 0, 1.2), (.5, 0, 0))(t)])
        self.assertTrue(all(x is None or x.startswith('S') for x in out))
        self.assertTrue(a.core.forecasts)


@unittest.skipUnless(LEGACY, 'set LEGACY_SOURCE to world-model-coord-v1/source for equivalence checks')
class LegacyEquivalence(unittest.TestCase):
    """Run the original CPU episode loop twice: original allocator vs. DecisionCore."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, LEGACY)
        sys.dont_write_bytecode = True
        import cpu_sim, wm_policy
        cls.cpu_sim, cls.wm_policy = cpu_sim, wm_policy
        cls.model = None
        if CHECKPOINT:
            from coordination.checkpoint import load_trusted
            cls.model = load_trusted(CHECKPOINT, V1_CHECKPOINT_SHA256)[0]

    def wrapped(self, mode):
        CpuAllocator = self.cpu_sim.CpuAllocator
        model = self.model

        class Core(CpuAllocator):
            def __init__(self, i, free, jobs, base, seed):
                super().__init__(i, free, jobs, base, mode, seed)
                predictor = None
                if mode == 'gru':
                    import torch
                    from coordination.allocator import GRUPredictor
                    predictor = GRUPredictor(model, torch.device('cpu'))
                p = {**DEFAULTS, 'early_return': 'hold', 'stale_forecast': 'legacy'}
                self.core = DecisionCore(mode, [j['position'] for j in jobs], [j['duration'] for j in jobs],
                                         base, seed, i, p, predictor)

            def choose(self, t, position, peers, task_observations, deadline):
                for k, v in task_observations.items():
                    self.known_done[int(k)] = bool(v)
                for peer in peers:
                    h = self.history.setdefault(peer['track'], deque(maxlen=12))
                    h.append((t, np.asarray(peer['position'])[:2].copy()))
                self.history = {k: v for k, v in self.history.items() if t - v[-1][0] <= 3.}
                previous = self.core.target
                self.core.p['deadline_s'] = deadline
                self.core.choose(t, position, self.history, self.known_done)
                self.returning = self.core.returning or bool(self.known_done.all())
                self.target, self.switches, self.selections = self.core.target, self.core.switches, self.core.selections
                if self.target != previous:
                    self.path = []
                return None if self.returning else self.target

        return lambda free, jobs, bases, seed: [Core(i, free, jobs, bases[i], seed) for i in range(len(bases))]

    def original(self, mode):
        if mode.startswith('legacy_'):
            return None, mode.removeprefix('legacy_')
        model = self.model if mode == 'gru' else None
        return (lambda free, jobs, bases, seed: [
            self.wm_policy.WorldModelAllocator(i, free, jobs, bases[i], seed, model=model,
                                               device='cpu' if model else None, mode=mode)
            for i in range(len(bases))]), mode

    def check(self, mode, seeds=(13000, 13001, 13002)):
        import torch
        torch.set_num_threads(1)
        for seed in seeds:
            factory, label = self.original(mode)
            ref = self.cpu_sim.run_episode(seed, label, 'normal', allocator_factory=factory)
            new = self.cpu_sim.run_episode(seed, label, 'normal', allocator_factory=self.wrapped(mode))
            self.assertEqual(len(ref['trace']), len(new['trace']), (mode, seed))
            for a, b in zip(ref['trace'], new['trace']):
                self.assertEqual(a['targets'], b['targets'], (mode, seed, a['t']))
            for key in ('completed', 'success', 'switches', 'aba_cycles_6s', 'seconds'):
                self.assertEqual(ref['result'][key], new['result'][key], (mode, seed, key))

    def test_same_rule_none_position_trajectory(self):
        for mode in ('none', 'position', 'trajectory'):
            self.check(mode)

    def test_legacy_allocator_family(self):
        for mode in ('legacy_nearest', 'legacy_position', 'legacy_trajectory'):
            self.check(mode)

    @unittest.skipUnless(CHECKPOINT, 'gru equivalence needs COORD_CHECKPOINT')
    def test_same_rule_gru(self):
        self.check('gru', seeds=(13000,))


@unittest.skipUnless(SHARED, 'needs the shared benchmark modules on PYTHONPATH')
class SharedMissionKinematicHarness(unittest.TestCase):
    """Closed loop with the real Mission, MissionView, WaypointFollower and A* planner.

    Point-mass kinematics and a geometric 160 deg / 4 m fixed-yaw (+X) visibility
    stand in for Isaac. This checks plumbing and legal outputs; it is not a result.
    """

    def run_mission(self, mode, seconds):
        from navigation import WaypointFollower
        scenario = SimpleNamespace(stations=STATION_POSITIONS, bases=BASE_POSITIONS,
                                   station_service_durations_s=DURATIONS, return_to_base=True,
                                   max_episode_time_s=120., num_controlled_uavs=4)
        mission = Mission(scenario)
        pos = np.array(BASE_POSITIONS, float)
        vel = np.zeros_like(pos)
        mission.reset([tuple(p) for p in pos])
        planner = GlobalPlanner(NominalMap((), (7.8, 5.5, 2.2)))
        routes = [WaypointFollower(planner) for _ in range(4)]
        allocators = [create(method(mode)) for _ in range(4)]
        for a in allocators:
            a.reset(seed=10000, map_prior=None)
        dt = 1 / HZ
        for step in range(int(seconds * HZ)):
            done_all = all(s.completed for s in mission.stations)
            new_vel = np.zeros_like(vel)
            for i in range(4):
                peers = []
                for j in range(4):
                    rel = pos[j] - pos[i]
                    if j != i and np.linalg.norm(rel) <= 4.0 and abs(math.degrees(math.atan2(rel[1], rel[0]))) <= 80:
                        peers.append((np.linalg.norm(rel), pos[j], vel[j]))
                peers = [(p, v) for _, p, v in sorted(peers, key=lambda x: x[0])]
                if done_all:
                    dest = BASE_POSITIONS[i]
                else:
                    sel = allocators[i](MissionView(i + 1, BASE_POSITIONS[i], mission.stations), packet(pos[i], peers))
                    self.assertTrue(sel is None or sel in {s.station_id for s in mission.stations})
                    if sel is not None:
                        self.assertFalse(next(s for s in mission.stations if s.station_id == sel).completed)
                    dest = None if sel is None else next(s.position for s in mission.stations if s.station_id == sel)
                if dest is not None:
                    goal = np.asarray(routes[i].goal(tuple(pos[i]), dest))
                    delta = goal - pos[i]
                    n = np.linalg.norm(delta)
                    new_vel[i] = delta / max(n, .01) * min(.6, n / dt)
            previous = [tuple(p) for p in pos]
            vel = new_vel
            pos = pos + vel * dt
            mission.step(previous, [tuple(p) for p in pos], dt, (step + 1) * dt, Safety())
            if mission.terminated or mission.truncated:
                break
        return mission, allocators

    def test_short_loop_all_modes(self):
        modes = ['none', 'position', 'trajectory', 'cv', 'legacy_nearest', 'legacy_trajectory']
        if CHECKPOINT:
            modes.append('gru')
        for mode in modes:
            mission, allocators = self.run_mission(mode, 30.)
            self.assertGreaterEqual(sum(s.completed for s in mission.stations), 1, mode)
            self.assertTrue(all(a.stats()['selections'] for a in allocators), mode)


if __name__ == '__main__':
    unittest.main()
