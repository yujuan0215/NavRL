"""Replay one episode on all 4 UAVs; public estimators must agree exactly."""
import json, sys, numpy as np
from collections import defaultdict
from coordination.allocator import DEFAULTS, published_bases
from coordination.rules import DecisionCore, grid_distance, team_schedule_occupancy
f, tk = sys.argv[1], sys.argv[2]
j = json.load(open(f)); z = np.load(f[:-5] + '.npz')
xy = [s[:2] for s in j['stations']]; dur = j['station_service_durations_s']; bases = published_bases(4)
routes, arrive, finish, _ = team_schedule_occupancy(bases, xy, dur, grid_distance, 0.6, DEFAULTS['clearance_m'], DEFAULTS['pre_arrival_s'], DEFAULTS['linger_s'], DEFAULTS['occupancy_penalty_s'], local_improvement='task_reassignment', local_improvement_lambda_s=10.0, local_improvement_max_iterations=20)
p = {**DEFAULTS, 'opening': 'partition', 'takeover': tk, 'team_size': 4, 'distance': 'legacy_grid_manhattan', 'plan_speed_mps': 0.6, 'cost_speed_mps': 0.6}
cores = []
for i in range(4):
    c = DecisionCore('none', xy, dur, bases[i], 0, i, p, None, plan=routes, schedule=(arrive, finish))
    c.team_bases = [np.asarray(b, float) for b in bases]; cores.append(c)
T = z['t']; nt = 0.0; states = defaultdict(dict)
for k in range(len(T)):
    if T[k] + 1e-9 < nt: continue
    nt += 0.25
    for i, c in enumerate(cores):
        m = z['valid'][k, i] & (z['object_type'][k, i] == 1)
        c.obs_ego = z['ego'][k, i].astype(float)
        c.obs_dets = [z['sensor_origin_world'][k, i, :2] + z['dynamic'][k, i, s, :2] for s in np.flatnonzero(m)]
        c.choose(float(T[k]), z['ego'][k, i, :3].astype(float), {}, z['completed'][k])
    if k % 62 == 0 and T[k] > 3:
        for i, c in enumerate(cores):
            st = c._team_state(float(T[k]), z['ego'][k, i, :3], {}, z['completed'][k])
            states[round(float(T[k]), 1)][i] = tuple(round(st[u][1], 3) for u in range(4))
bad = [t for t, v in states.items() if len(set(v.values())) > 1]
print(tk, 'checked', len(states), 'times; disagreeing', len(bad))
if states:
    t0 = sorted(states)[len(states) // 2]; print('example t', t0, states[t0])
import numpy as _np
sp = [max(v[u] for v in vals.values() if True) - min(v[u] for v in vals.values()) for vals in states.values() for u in range(4)]
print("mean spread", _np.mean(sp), "frac>2s", _np.mean(_np.array(sp) > 2), "mv_events", [c.mv_events for c in cores])
print("veto", [getattr(c, "veto_count", 0) for c in cores])
