"""Offline schedule reconstruction for warehouse traces (xinti 2026-12-25)."""
import numpy as np

from coordination.allocator import DEFAULTS, published_bases
from coordination.rules import DecisionCore, NominalAStarRouter, team_schedule_occupancy

SPEED = 0.6
_ROUTER = None


def shelves():
    from scenario import _placements
    return _placements(4, 12)[0]


def schedule_wh(j):
    global _ROUTER
    if _ROUTER is None:
        _ROUTER = NominalAStarRouter(shelves())
    xy = [s[:2] for s in j['stations']]
    dur = j['station_service_durations_s']
    bases = published_bases(4)
    routes, arrive, finish, _ = team_schedule_occupancy(
        bases, xy, dur, _ROUTER.distance, SPEED, DEFAULTS['clearance_m'], DEFAULTS['pre_arrival_s'],
        DEFAULTS['linger_s'], DEFAULTS['occupancy_penalty_s'], local_improvement='task_reassignment',
        local_improvement_lambda_s=10.0, local_improvement_max_iterations=20, path_fn=_ROUTER.polyline)
    want = [s['route'] for s in j['allocator_stats']]
    got = [[j['station_ids'][k] for k in r] for r in routes]
    if want != got:
        raise RuntimeError(f'warehouse schedule mismatch: {want} vs {got}')
    p = {**DEFAULTS, 'opening': 'partition', 'takeover': 'expected_conflict', 'team_size': 4,
         'distance': 'legacy_grid_manhattan', 'plan_speed_mps': SPEED, 'cost_speed_mps': SPEED}
    core = DecisionCore('none', xy, dur, bases[0], 0, 0, p, None, plan=routes, schedule=(arrive, finish))
    core.team_bases = [np.asarray(b, float) for b in bases]
    return core


if __name__ == '__main__':
    import json, sys
    for f in sys.argv[1:]:
        try:
            schedule_wh(json.load(open(f))); print('ok', f)
        except Exception as e:
            print('fail', f, str(e)[:200])
