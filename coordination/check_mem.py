"""Replay a recorded episode through DecisionCore(takeover=expected_conflict_filter)."""
import json, sys, numpy as np
from coordination.allocator import DEFAULTS, published_bases
from coordination.rules import DecisionCore, grid_distance, team_schedule_occupancy
f = sys.argv[1]
j = json.load(open(f)); z = np.load(f[:-5] + '.npz')
xy = [s[:2] for s in j['stations']]; dur = j['station_service_durations_s']; bases = published_bases(4)
routes, arrive, finish, _ = team_schedule_occupancy(bases, xy, dur, grid_distance, 0.6, DEFAULTS['clearance_m'], DEFAULTS['pre_arrival_s'], DEFAULTS['linger_s'], DEFAULTS['occupancy_penalty_s'], local_improvement='task_reassignment', local_improvement_lambda_s=10.0, local_improvement_max_iterations=20)
p = {**DEFAULTS, 'opening': 'partition', 'takeover': sys.argv[2], 'team_size': 4, 'distance': 'legacy_grid_manhattan', 'plan_speed_mps': 0.6, 'cost_speed_mps': 0.6}
i = 1
core = DecisionCore('none', xy, dur, bases[i], 0, i, p, None, plan=routes, schedule=(arrive, finish))
core.team_bases = [np.asarray(b, float) for b in bases]
assert core.takeover == 'expected_conflict'
T = z['t']; nt = 0.0; picks = []
for k in range(len(T)):
    if T[k] + 1e-9 < nt: continue
    nt += 0.25
    m = z['valid'][k, i] & (z['object_type'][k, i] == 1)
    core.obs_ego = z['ego'][k, i].astype(float)
    core.obs_dets = [z['sensor_origin_world'][k, i, :2] + z['dynamic'][k, i, s, :2] for s in np.flatnonzero(m)]
    sel = core.choose(float(T[k]), z['ego'][k, i, :3].astype(float), {}, z['completed'][k])
    picks.append(sel)
print('steps', len(picks), 'decisions', core.ec_takeover_checks, 'last log', core.ec_log[-3:])
print('distinct targets', sorted({x for x in picks if x is not None}), 'own route', routes[i])
from coordination.e5_filter_eval import knots_of, dp_lateness
from coordination.e5_unseen import schedule as _sch
kn = knots_of(_sch(j))
errs = []
for t, u, d, *_ in core.ec_log:
    st, lab = dp_lateness(kn[u], T, z['truth'][:, u, :2]) if u not in globals().setdefault('_dp', {}) else _dp[u]
    _dp[u] = (st, lab)
    errs.append(abs(d - lab[min(len(lab) - 1, int(round(t / 0.25)))]))
print('online MAE vs DP label', round(float(np.mean(errs)), 2), 'n', len(errs))
