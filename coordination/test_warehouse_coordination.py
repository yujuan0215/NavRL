"""CPU unit tests for Task 7 warehouse_multi compatibility (NOT RUN offline)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'benchmark') not in sys.path:
    sys.path.insert(0, str(ROOT / 'benchmark'))

from planner import NominalMap
from coordination.allocator import CoordinationAllocator, DEFAULTS
from coordination.rules import (
    NominalAStarRouter,
    _leg_occupancy_conflicts,
    euclidean,
    team_schedule_occupancy,
)
from coordination.gru_schema import ObjectType


def _warehouse_map_with_shelf():
    # Single shelf blocking y=0 between x=-2 and x=2.
    shelves = (('shelf_0', 0.0, 0.0, 4.0, 1.2, 2.5),)
    bounds = (8.0, 6.0, 3.0)
    return NominalMap(shelves=shelves, bounds=bounds)


class WarehouseCoordinationTests(unittest.TestCase):
    def test_open_multi_defaults_unchanged(self):
        self.assertEqual(DEFAULTS['distance'], 'legacy_grid_manhattan')
        self.assertEqual(DEFAULTS['peers'], 'all_valid_slots')
        self.assertEqual(DEFAULTS['occupancy_mode'], 'off')

    def test_astar_distance_exceeds_straight_line_around_shelf(self):
        nominal = _warehouse_map_with_shelf()
        router = NominalAStarRouter(nominal)
        start = (-1.0, -1.5)
        end = (1.0, 1.5)
        astar_d = router.distance(start, end)
        straight_d = euclidean(start, end)
        self.assertGreater(astar_d, straight_d)
        polyline = router.polyline(start, end)
        self.assertGreater(len(polyline), 2)
        for p0, p1 in zip(polyline[:-1], polyline[1:]):
            self.assertTrue(router.planner.clear_segment(p0, p1))

    def test_polyline_occupancy_detects_corridor_station(self):
        nominal = _warehouse_map_with_shelf()
        router = NominalAStarRouter(nominal)
        start = (-1.0, -1.5)
        end = (1.0, 1.5)
        polyline = router.polyline(start, end)
        # Pick an intermediate waypoint on the detour around the shelf as an occupied station.
        corridor_station = polyline[1]
        events = [(('station', 1, 0), 1, corridor_station, 0.0, 100.0)]
        travel_s = router.distance(start, end) / 0.6
        straight_conflicts = _leg_occupancy_conflicts(
            start, end, 0.0, travel_s, events, owner=0, clearance_m=0.8, path_fn=None
        )
        poly_conflicts = _leg_occupancy_conflicts(
            start, end, 0.0, travel_s, events, owner=0, clearance_m=0.8, path_fn=router.polyline
        )
        self.assertEqual(straight_conflicts, set())
        self.assertIn(('station', 1, 0), poly_conflicts)

    def test_team_schedule_consistency_with_nominal_astar(self):
        nominal = _warehouse_map_with_shelf()
        router = NominalAStarRouter(nominal)
        bases = [(-6.0, -2.5), (-6.0, 2.5), (6.0, -2.5), (6.0, 2.5)]
        stations = [(-4.0, -2.0), (-4.0, 2.0), (4.0, -2.0), (4.0, 2.0)]
        durations = [3.0, 5.0, 3.0, 5.0]
        r1, a1, f1, _ = team_schedule_occupancy(
            bases, stations, durations, router.distance, 0.6,
            0.8, 1.0, 2.0, 10.0, path_fn=router.polyline,
        )
        r2, a2, f2, _ = team_schedule_occupancy(
            bases, stations, durations, router.distance, 0.6,
            0.8, 1.0, 2.0, 10.0, path_fn=router.polyline,
        )
        self.assertEqual(r1, r2)
        self.assertEqual(a1, a2)
        self.assertEqual(f1, f2)

    def test_typed_peer_uav_filters_scripted_obstacles_and_requires_fields(self):
        cfg = {'coordination': {'mode': 'none', 'peers': 'typed_peer_uav', 'opening': 'none'}}
        alloc = CoordinationAllocator(cfg)
        alloc.reset(seed=1, map_prior=None)
        stations = [
            SimpleNamespace(station_id=f'S{i:02d}', position=(float(i), 0.0, 1.2),
                            service_duration=3.0, completed=False)
            for i in range(4)
        ]
        view = SimpleNamespace(uav_id=1, base=(0.0, 0.0, 1.2), stations=stations)
        ego = np.zeros(13, dtype=np.float32)
        dyn = np.zeros((5, 10), dtype=np.float32)
        dyn[0, :3] = [1.0, 0.0, 0.0]
        dyn[1, :3] = [2.0, 0.0, 0.0]
        valid = np.array([True, True, False, False, False])

        with self.assertRaises(ValueError):
            alloc(view, {'ego': ego, 'dynamic': dyn, 'dynamic_valid': valid})

        obs_typed = {
            'ego': ego,
            'dynamic': dyn,
            'dynamic_valid': valid,
            'object_type': np.array([
                int(ObjectType.SCRIPTED_OBSTACLE),
                int(ObjectType.PEER_UAV),
                0, 0, 0,
            ]),
            'sensor_origin_world': np.array([0.0, 0.0, 1.2], dtype=np.float32),
        }
        alloc(view, obs_typed)
        self.assertEqual(len(alloc.tracker.tracks), 1)
        self.assertEqual(list(alloc.tracker.visible_slots.keys()), [1])

    def test_nominal_astar_allocator_requires_map_prior(self):
        cfg = {'coordination': {'mode': 'none', 'distance': 'nominal_astar', 'opening': 'partition', 'team_size': 4}}
        alloc = CoordinationAllocator(cfg)
        alloc.reset(seed=1, map_prior=None)
        stations = [
            SimpleNamespace(station_id=f'S{i:02d}', position=(float(i), 0.0, 1.2),
                            service_duration=3.0, completed=False)
            for i in range(4)
        ]
        view = SimpleNamespace(uav_id=1, base=(-6.5, 0.0, 1.2), stations=stations)
        obs = {'ego': np.zeros(13, dtype=np.float32),
               'dynamic': np.zeros((5, 10), dtype=np.float32),
               'dynamic_valid': np.zeros(5, dtype=bool)}
        with self.assertRaises(ValueError):
            alloc(view, obs)


if __name__ == '__main__':
    unittest.main()
