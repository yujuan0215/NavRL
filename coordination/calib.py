"""Calibration of lateness uncertainty (xinti 2026-12-25).

A. the sigma each closed-loop arm actually handed to the expected-conflict rule
   (allocator_stats[*].ec_lateness = (t, u, d, sigma, source)), vs the DP lag label.
B. the grid filter's own posterior sd (private and public), replayed offline.
Calibrated: |err| <= 1 sd about 68 %, <= 2 sd about 95 %; RMSE in each sd bin ~ bin sd.

usage: calib.py OUT.json ROOT [ROOT ...]
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

from coordination.e5_filter_eval import dp_lateness, knots_of, yaw_of
from coordination.e5_unseen import schedule
from coordination.lateness_filter import LatenessFilter

TEST = set(range(30014, 30020))
BINS = (0, 1, 3, 6, 12, 1e9)


def episode(f):
    j = json.load(open(f))
    if not str(j['allocator_stats'][0].get('takeover', '')).startswith('expected_conflict'):
        return None
    z = np.load(f[:-5] + '.npz')
    core = schedule(j)
    kn = knots_of(core)
    T, truth = z['t'], z['truth']
    vis, slot = z['peer_visible_mask'], z['slot_uav']
    lab = {u: dp_lateness(kn[u], T, truth[:, u, :2])[1] for u in kn}
    dt = j['dt_s']
    A = []
    for i, st in enumerate(j['allocator_stats']):
        for t, u, d, s, src in st.get('ec_lateness', []):
            k = min(len(T) - 1, int(round(t / dt)))
            y = float(lab[u][min(len(lab[u]) - 1, int(round(t / 0.25)))])
            A.append((src, bool((vis[k, i] & (slot[k, i] == u)).any()), d - y, max(s, 1e-3), y))
    B = []
    seed = j['seed']
    if seed in TEST:
        routes = {u: [(k, float(core.finish[k])) for k in core.plan[u]] for u in kn}
        ego, comp = z['ego'], z['completed']
        dyn, val, typ, org = z['dynamic'], z['valid'], z['object_type'], z['sensor_origin_world']
        pub = LatenessFilter(kn, routes=routes, overdue_s=15.0, use_vision=0.0)
        priv = {i: LatenessFilter({u: kn[u] for u in kn if u != i}, routes={u: routes[u] for u in kn if u != i},
                                  overdue_s=15.0) for i in range(4)}
        nt, ns = 0.0, 0.0
        for k in range(len(T)):
            if T[k] + 1e-9 < nt:
                continue
            nt += 0.25
            t = float(T[k])
            pub.step(t, ego[k, 0, :2], 0.0, [], comp[k])
            for i in range(4):
                m = val[k, i] & (typ[k, i] == 1)
                priv[i].step(t, ego[k, i, :2], float(yaw_of(ego[k, i, 3:7])),
                             [org[k, i, :2] + dyn[k, i, q, :2] for q in np.flatnonzero(m)], comp[k])
            if t + 1e-9 >= ns:
                ns += 1.0
                li = min(len(lab[0]) - 1, int(round(t / 0.25)))
                for i in range(4):
                    for u in kn:
                        if u == i:
                            continue
                        seen = bool((vis[k, i] & (slot[k, i] == u)).any())
                        y = float(lab[u][li])
                        med, sd, _, _ = priv[i].estimate(u)
                        B.append(('filter_private', seen, med - y, max(sd, 0.25), y))
                        med, sd, _, _ = pub.estimate(u)
                        B.append(('filter_public', seen, med - y, max(sd, 0.25), y))
    return A, B


def _one(f):
    try:
        return f, episode(f)
    except Exception as e:
        print('skip', f, str(e)[:100], flush=True)
        return f, None


def summarize(rows):
    out = {}
    g = defaultdict(list)
    for src, seen, e, s, y in rows:
        g[(src, 'seen' if seen else 'unseen')].append((e, s, y))
        g[(src, 'all')].append((e, s, y))
    for (src, part), v in sorted(g.items()):
        a = np.array(v)
        e, s = np.abs(a[:, 0]), a[:, 1]
        r = dict(n=len(a), mae=float(e.mean()), mean_sigma=float(s.mean()), cover1=float((e <= s).mean()),
                 cover2=float((e <= 2 * s).mean()), median_z=float(np.median(e / s)))
        rel = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = (s >= lo) & (s < hi)
            if m.sum() >= 50:
                rel.append((lo, hi, int(m.sum()), float(s[m].mean()), float(np.sqrt((a[m, 0] ** 2).mean()))))
        r['reliability'] = rel
        out[f'{src}|{part}'] = r
    return out


def main(out, roots):
    from multiprocessing import Pool
    import os
    seen, files = set(), []
    for r in roots:
        for f in sorted(glob.glob(r + '/*/*/seed*/traces/seed*.json')):
            rp = os.path.realpath(f)
            if rp not in seen:
                seen.add(rp); files.append(f)
    A, B = [], []
    with Pool(6) as pool:
        for f, res in pool.imap_unordered(_one, files):
            if res:
                A += res[0]; B += res[1]
    res = dict(closed_loop_sigma=summarize(A), filter_sd=summarize(B))
    json.dump(res, open(out, 'w'), indent=1)
    for part in res:
        print('==', part)
        for k, r in res[part].items():
            print(f"{k:28s} n={r['n']:7d} MAE {r['mae']:5.2f}  sigma {r['mean_sigma']:5.2f}  <=1sd {r['cover1']:.2f}  <=2sd {r['cover2']:.2f}  med|z| {r['median_z']:.2f}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
