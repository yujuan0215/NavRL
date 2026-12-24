"""E5 'unseen teammate' analysis (xinti 2026-12-24).

For every expected_conflict decision, compare the lateness a UAV estimated for a
teammate with the teammate's true lateness (the same phase fit applied to its
true position), split by whether that teammate was in the UAV's view then.

usage: e5_unseen.py RUN_ROOT [RUN_ROOT ...]   (expects RUN_ROOT/<cond>/<arm>/seed*/traces)
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

from coordination.allocator import DEFAULTS, published_bases
from coordination.rules import DecisionCore, grid_distance, team_schedule_occupancy

SPEED = 0.6


def schedule(j):
    xy = [s[:2] for s in j['stations']]
    dur = j['station_service_durations_s']
    bases = published_bases(4)
    routes, arrive, finish, _ = team_schedule_occupancy(
        bases, xy, dur, grid_distance, SPEED, DEFAULTS['clearance_m'], DEFAULTS['pre_arrival_s'],
        DEFAULTS['linger_s'], DEFAULTS['occupancy_penalty_s'], local_improvement='task_reassignment',
        local_improvement_lambda_s=10.0, local_improvement_max_iterations=20)
    want = [s['route'] for s in j['allocator_stats']]
    got = [[j['station_ids'][k] for k in r] for r in routes]
    if want != got:
        raise RuntimeError(f'schedule reconstruction mismatch: {want} vs {got}')
    p = {**DEFAULTS, 'opening': 'partition', 'takeover': 'expected_conflict', 'team_size': 4,
         'distance': 'legacy_grid_manhattan', 'plan_speed_mps': SPEED, 'cost_speed_mps': SPEED}
    core = DecisionCore('none', xy, dur, bases[0], 0, 0, p, None, plan=routes, schedule=(arrive, finish))
    core.team_bases = [np.asarray(b, float) for b in bases]
    return core


def main(roots):
    rows = defaultdict(list)          # (arm, visible) -> abs errors
    late_rows = defaultdict(list)     # same, only the truly late teammate (d_true > 5 s)
    for root in roots:
        for f in sorted(glob.glob(f'{root}/*/*/seed*/traces/seed*.json')):
            arm = f.split('/')[-4]
            j = json.load(open(f))
            if j['allocator_stats'][0].get('takeover', '').startswith('expected_conflict') is False:
                continue
            z = np.load(f[:-5] + '.npz')
            core = schedule(j)
            dt = j['dt_s']
            truth, vis, slot = z['truth'], z['peer_visible_mask'], z['slot_uav']
            for i, st in enumerate(j['allocator_stats']):
                for t, u, d_est, sigma, src in st.get('ec_lateness', []):
                    k = min(len(truth) - 1, int(round(t / dt)))
                    d_true, _ = core._phase_lateness(u, truth[k, u, :2], t)
                    seen = bool((vis[k, i] & (slot[k, i] == u)).any())
                    err = abs(d_est - d_true)
                    rows[(arm, seen)].append(err)
                    if d_true > 5.0:
                        late_rows[(arm, seen)].append(err)
    arms = sorted({a for a, _ in rows})
    print(f"{'arm':10s} {'view':8s} {'n':>6s} {'MAE_s':>7s} {'late_n':>7s} {'late_MAE_s':>10s}")
    for a in arms:
        for seen in (True, False):
            e, le = rows.get((a, seen), []), late_rows.get((a, seen), [])
            print(f"{a:10s} {'visible' if seen else 'unseen':8s} {len(e):6d} "
                  f"{np.mean(e) if e else float('nan'):7.2f} {len(le):7d} "
                  f"{np.mean(le) if le else float('nan'):10.2f}")


if __name__ == '__main__':
    main(sys.argv[1:])
