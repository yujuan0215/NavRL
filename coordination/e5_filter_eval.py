"""Offline: lateness filter vs each arm's own estimate on the same decision samples.

usage: e5_filter_eval.py RUN_ROOT [key=value ...]
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

from coordination.e5_unseen import schedule
from coordination.lateness_filter import LatenessFilter

PEER = 1  # ObjectType.PEER_UAV
import os
RETURN_LEG = os.environ.get('RETURN_LEG', '1') == '1'


def knots_of(core):
    out = {}
    for u, route in enumerate(core.plan):
        ts, xy = [0.0], [np.asarray(core.team_bases[u][:2], float)]
        for k in route:
            ts += [float(core.arrive[k]), float(core.finish[k])]
            xy += [core.jobs[k], core.jobs[k]]
        if RETURN_LEG and route:
            base = np.asarray(core.team_bases[u][:2], float)
            ts.append(ts[-1] + float(np.abs(xy[-1] - base).sum()) / 0.45)
            xy.append(base)
        out[u] = (np.array(ts), np.array(xy, float))
    return out


def dp_lateness(kn_u, T, xy, dt=0.25, max_step=2):
    """Ground-truth lag by monotone phase alignment (Viterbi): schedule phase tau
    never goes backwards, advances at most max_step bins per step, tau <= t."""
    steps = np.arange(0.0, T[-1] + 1e-9, dt)
    idx = np.minimum(np.searchsorted(T, steps), len(T) - 1)
    P = np.arange(0.0, T[-1] + 1e-9, dt)
    tk, kxy = kn_u
    X = np.stack((np.interp(P, tk, kxy[:, 0]), np.interp(P, tk, kxy[:, 1])), 1)
    n, m = len(steps), len(P)
    cost = np.full(m, np.inf); cost[0] = 0.0
    back = np.zeros((n, m), np.int32)
    for s in range(n):
        if s:
            best = cost.copy(); arg = np.arange(m)
            for a in range(1, max_step + 1):
                sh = np.full(m, np.inf); sh[a:] = cost[:-a]
                better = sh < best
                best[better] = sh[better]; arg[better] = np.arange(m)[better] - a
            cost = best; back[s] = arg
        e = np.linalg.norm(X - xy[idx[s]], axis=1) + 0.002 * (steps[s] - P)
        e[P > steps[s] + 1e-9] = np.inf
        cost = cost + e
    j = int(np.argmin(cost)); path = np.zeros(n, np.int32)
    for s in range(n - 1, -1, -1):
        path[s] = j; j = back[s, j]
    return steps, steps - P[path]


def yaw_of(q):
    return np.arctan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
                      1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def run(root, kw):
    rows = defaultdict(list)
    files = sorted(glob.glob(f'{root}/*/*/seed*/traces/seed*.json'))
    for f in files:
        arm = f.split('/')[-4]
        j = json.load(open(f))
        if j['allocator_stats'][0].get('takeover', '').startswith('expected_conflict') is False:
            continue
        z = np.load(f[:-5] + '.npz')
        core = schedule(j)
        kn = knots_of(core)
        T = z['t']
        ego, truth = z['ego'], z['truth']
        dyn, val, typ, org = z['dynamic'], z['valid'], z['object_type'], z['sensor_origin_world']
        vis, slot = z['peer_visible_mask'], z['slot_uav']
        dp = {u: dp_lateness(kn[u], T, truth[:, u, :2]) for u in kn}
        if 'completed' not in z.files:
            raise RuntimeError('no completed array')
        for i, st in enumerate(j['allocator_stats']):
            log = st.get('ec_lateness', [])
            if not log:
                continue
            others = [u for u in kn if u != i]
            routes = {u: [(k, float(core.finish[k])) for k in core.plan[u]] for u in others}
            filt = LatenessFilter({u: kn[u] for u in others}, routes=routes, **kw)
            want = defaultdict(list)
            for t, u, d_est, *_ in log:
                want[int(np.searchsorted(T, t - 1e-6))].append((t, u, d_est))
            next_t = 0.0
            for k in range(len(T)):
                if T[k] + 1e-9 >= next_t:
                    next_t += filt.dt
                    m = val[k, i] & (typ[k, i] == PEER)
                    dets = [org[k, i, :2] + dyn[k, i, s, :2] for s in np.flatnonzero(m)]
                    filt.step(float(T[k]), ego[k, i, :2], float(yaw_of(ego[k, i, 3:7])), dets, z['completed'][k])
                for t, u, d_est in want.get(k, []):
                    d_old, _ = core._phase_lateness(u, truth[k, u, :2], t)
                    st_, lag_ = dp[u]
                    d_true = float(lag_[min(len(lag_) - 1, int(round(t / 0.25)))])
                    seen = bool((vis[k, i] & (slot[k, i] == u)).any())
                    est = filt.estimate(u)
                    rows[(arm, 'oldlabel', seen, False)].append(abs(d_old - d_true))
                    late = d_true > 5.0
                    for name, e in (('arm', d_est), ('filt_med', est[0]), ('filt_mean', est[3])):
                        rows[(arm, name, seen, False)].append(abs(e - d_true))
                        if late:
                            rows[(arm, name, seen, True)].append(abs(e - d_true))
    arms = sorted({a for a, *_ in rows})
    print(f"{'arm':8s} {'est':7s} {'vis_MAE':>8s} {'unseen_MAE':>10s} {'unseen_late':>11s} {'n_unseen':>8s}")
    for a in arms:
        for name in ('oldlabel', 'arm', 'filt_med', 'filt_mean'):
            g = lambda s, l: rows.get((a, name, s, l), [])
            print(f"{a:8s} {name:7s} {np.mean(g(True, False)):8.2f} {np.mean(g(False, False)):10.2f} "
                  f"{np.mean(g(False, True)):11.2f} {len(g(False, False)):8d}")


if __name__ == '__main__':
    kw = {}
    for a in sys.argv[2:]:
        k, v = a.split('=')
        kw[k] = float(v)
    run(sys.argv[1], kw)
