"""Accuracy vs consistency of lateness estimators, offline on recorded traces (xinti 2026-12-25).

For every episode, ego i and teammate u, estimators run at 4 Hz on what ego i could know
and are scored at 1 Hz against the DP lag label:
  private (own detections + public board):  KF, PF, grid filter
  public  (board + schedule only):          KF, PF, grid filter   (identical on every ego)
  schedule (d = 0)
Reports MAE (all / unseen & late) and the cross-ego spread (max - min over the 3 egos
estimating the same teammate at the same second) = how inconsistent the team picture is.

usage: kfpf_eval.py OUT.json ROOT_GLOB [ROOT_GLOB ...]   (test seeds 30014-30019 only)
"""
import glob
import json
import sys
from collections import defaultdict

import numpy as np

from coordination.e5_filter_eval import dp_lateness, knots_of, yaw_of
from coordination.e5_unseen import schedule
from coordination.lateness_filter import LatenessFilter
from coordination.mem_dataset2 import phase_fit

PEER = 1
DT = 0.25
TEST = set(range(30014, 30020))


def assign(kn, others, dets, t):
    """greedy phase-fit association of anonymous detections to teammates (err < 1 m)."""
    cand = []
    for u in others:
        for j, z in enumerate(dets):
            lg, er = phase_fit(kn[u], z, t)
            cand.append((er, u, j, lg))
    out, uu, jj = {}, set(), set()
    for er, u, j, lg in sorted(cand, key=lambda c: c[:2]):
        if er > 1.0 or u in uu or j in jj:
            continue
        uu.add(u); jj.add(j); out[u] = (lg, er, dets[j])
    return out


class KF:
    def __init__(self, route, q=1.0):
        self.m, self.P, self.q, self.route, self.seen = 0.0, 4.0, q, route, set()

    def step(self, t, done, det=None):
        self.P += self.q * DT
        for k, fin in self.route:
            if done[k] and k not in self.seen:
                self.seen.add(k)
                self._upd(t - fin, 4.0)
            elif not done[k]:
                if fin <= t < fin + 15.0:
                    self.m = max(self.m, t - fin)
                break
        if det is not None:
            lg, er, _ = det
            self._upd(lg, 1.0 + er ** 2)

    def _upd(self, z, R):
        K = self.P / (self.P + R)
        self.m += K * (z - self.m)
        self.P *= 1 - K

    def est(self):
        return max(0.0, self.m)


class PF:
    def __init__(self, kn, route, rng, n=300):
        self.kn, self.route, self.rng, self.n = kn, route, rng, n
        self.d = np.zeros(n)
        self.s = rng.random(n) < 0.3
        self.w = np.ones(n) / n
        self.seen = set()

    def step(self, t, done, det=None):
        sw = self.rng.random(self.n)
        self.s = np.where(self.s, sw >= DT / 20.0, sw < DT / 200.0)
        self.d = self.d + DT * self.s
        lik = np.ones(self.n)
        for k, fin in self.route:
            if done[k] and k not in self.seen:
                self.seen.add(k)
                lik *= 0.8 * np.exp(-0.5 * ((self.d - (t - fin)) / 2.0) ** 2) + 0.2
            elif not done[k]:
                if fin + 15.0 > t and t - fin > -5.0:
                    lik *= 0.01 + 0.99 / (1 + np.exp(-np.clip((self.d - (t - fin) + 1.0) / 0.25, -50, 50)))
                break
        if det is not None:
            z = det[2]
            tk, xy = self.kn
            w = np.maximum(t - self.d, 0.0)
            X = np.stack((np.interp(w, tk, xy[:, 0]), np.interp(w, tk, xy[:, 1])), 1)
            lik *= np.exp(-0.5 * (np.linalg.norm(X - z, axis=1) / 0.6) ** 2) + 1e-6
        self.w *= lik
        tot = self.w.sum()
        if tot <= 0 or not np.isfinite(tot):
            self.w[:] = 1.0 / self.n
        else:
            self.w /= tot
        if 1.0 / (self.w ** 2).sum() < self.n / 2:
            idx = self.rng.choice(self.n, self.n, p=self.w)
            self.d = np.maximum(0.0, self.d[idx] + self.rng.normal(0, 0.25, self.n))
            self.s = self.s[idx]
            self.w[:] = 1.0 / self.n

    def est(self):
        o = np.argsort(self.d)
        c = np.cumsum(self.w[o])
        return float(self.d[o][min(len(c) - 1, np.searchsorted(c, 0.5))])


def episode(f):
    j = json.load(open(f))
    z = np.load(f[:-5] + '.npz')
    wh = '/mem_wh/' in f
    if wh:
        from coordination.wh_sched import schedule_wh
        core = schedule_wh(j)
    else:
        core = schedule(j)
    kn = knots_of(core)
    T = z['t']
    ego, truth, comp = z['ego'], z['truth'], z['completed']
    dyn, val, typ, org = z['dynamic'], z['valid'], z['object_type'], z['sensor_origin_world']
    vis, slot = z['peer_visible_mask'], z['slot_uav']
    routes = {u: [(k, float(core.finish[k])) for k in core.plan[u]] for u in kn}
    lab = {u: dp_lateness(kn[u], T, truth[:, u, :2])[1] for u in kn}
    rng = np.random.default_rng(0)
    # public estimators: one copy, the same for every ego
    pub = {u: dict(kf_pub=KF(routes[u]), pf_pub=PF(kn[u], routes[u], rng)) for u in kn}
    gpub = LatenessFilter(kn, routes=routes, overdue_s=15.0, use_vision=0.0)
    priv = {}
    for i in range(4):
        others = [u for u in kn if u != i]
        priv[i] = dict(grid=LatenessFilter({u: kn[u] for u in others},
                                           routes={u: routes[u] for u in others}, overdue_s=15.0),
                       kf={u: KF(routes[u]) for u in others},
                       pf={u: PF(kn[u], routes[u], rng) for u in others})
    rows = []   # (sec, i, u, label, visible, {name: est})
    nt, ns = 0.0, 0.0
    for k in range(len(T)):
        if T[k] + 1e-9 < nt:
            continue
        nt += DT
        t = float(T[k])
        done = comp[k]
        gpub.step(t, ego[k, 0, :2], 0.0, [], done)
        for u in kn:
            pub[u]['kf_pub'].step(t, done)
            pub[u]['pf_pub'].step(t, done)
        score = t + 1e-9 >= ns
        if score:
            ns += 1.0
        for i in range(4):
            m = val[k, i] & (typ[k, i] == PEER)
            dets = [org[k, i, :2] + dyn[k, i, q, :2] for q in np.flatnonzero(m)]
            P = priv[i]
            P['grid'].step(t, ego[k, i, :2], float(yaw_of(ego[k, i, 3:7])), dets, done)
            others = list(P['kf'])
            a = assign(kn, others, dets, t) if dets else {}
            for u in others:
                P['kf'][u].step(t, done, a.get(u))
                P['pf'][u].step(t, done, a.get(u))
            if score:
                li = min(len(lab[0]) - 1, int(round(t / DT)))
                for u in others:
                    e = dict(schedule=0.0, kf=P['kf'][u].est(), pf=P['pf'][u].est(), grid=P['grid'].estimate(u)[0],
                             kf_pub=pub[u]['kf_pub'].est(), pf_pub=pub[u]['pf_pub'].est(), grid_pub=gpub.estimate(u)[0])
                    seen = bool((vis[k, i] & (slot[k, i] == u)).any())
                    rows.append((round(t), i, u, float(lab[u][li]), seen, e))
    return ('warehouse' if wh else 'open'), rows


def _one(f):
    try:
        return episode(f)
    except Exception as e:
        print('skip', f, str(e)[:120], flush=True)
        return None


def main(out, globs):
    from multiprocessing import Pool
    files = []
    for g in globs:
        for f in sorted(glob.glob(g + '/*/*/seed*/traces/seed*.json')):
            if int(f.split('seed')[-1].split('.')[0]) in TEST:
                files.append(f)
    print(len(files), 'episodes', flush=True)
    err = defaultdict(lambda: defaultdict(list))
    spread = defaultdict(lambda: defaultdict(list))
    with Pool(8) as pool:
        for n, res in enumerate(pool.imap_unordered(_one, files)):
            if res is None:
                continue
            env, rows = res
            groups = defaultdict(list)
            for sec, i, u, y, seen, e in rows:
                for name, v in e.items():
                    err[env][name].append((abs(v - y), seen, y > 5.0))
                    groups[(sec, u, name)].append(v)
            for (sec, u, name), vs in groups.items():
                if len(vs) > 1:
                    spread[env][name].append(max(vs) - min(vs))
            print('done', n, flush=True)
    res = {}
    for env in err:
        res[env] = {}
        for name, v in err[env].items():
            a = np.array(v, float)
            sp = np.array(spread[env][name])
            res[env][name] = dict(mae=float(a[:, 0].mean()), unseen_late=float(a[(a[:, 1] == 0) & (a[:, 2] == 1), 0].mean()),
                                  spread_mean=float(sp.mean()), spread_gt5=float((sp > 5).mean()), n=len(a))
    json.dump(res, open(out, 'w'), indent=1)
    for env in res:
        print(f'== {env}')
        for name, r in sorted(res[env].items(), key=lambda x: x[1]['unseen_late']):
            print(f"{name:10s} MAE {r['mae']:5.2f}  unseen-late {r['unseen_late']:5.2f}  spread {r['spread_mean']:5.2f}s  spread>5s {r['spread_gt5']:.3f}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
