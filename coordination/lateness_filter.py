"""Communication-free lateness filter (xinti 2026-12-24).

Per teammate, a grid posterior over schedule lag d (s) with two motion states:
moving (lag constant) and stalled (lag grows at 1 s/s). Start delays and mid-route
stalls are the same thing: being stalled. Evidence, all from the ego's own sensor:

* detection z assigned to teammate u: Pd(r) * N(|X_u(d) - z|; sigma_m)
* no detection for u:                  1 - Pd(r) * in_view(X_u(d))   (negative evidence)

X_u(d) is u's nominal position on the public schedule at time t - d. Pd(r) and the
view cone are the ego's own sensor model (calibrated from its own logs). Nothing
about unobserved teammates enters except the published schedule.
"""
import numpy as np

PD_TABLE = ((1.0, 0.95), (2.0, 0.65), (4.0, 0.40))   # (max range m, detection prob)


def detect_prob(r):
    out = np.zeros_like(r)
    lo = 0.0
    for hi, p in PD_TABLE:
        out[(r >= lo) & (r < hi)] = p
        lo = hi
    return out


class LatenessFilter:
    def __init__(self, knots, dt=0.25, max_lag=150.0, half_fov_deg=80.0, sigma_m=0.6,
                 stall_hazard=1 / 200.0, resume_hazard=1 / 20.0, p_stall0=0.3, neg_power=0.0,
                 pd_scale=1.0, routes=None, progress_sigma_s=2.0, takeover_p=0.2, use_vision=1.0, overdue_s=15.0):
        """knots: {u: (times[], xy[N,2])} piecewise-linear public schedule per teammate.
        routes: {u: [(station, finish_s), ...]} the public plan, for progress evidence."""
        self.routes = routes or {}
        self.progress_sigma = progress_sigma_s
        self.takeover_p = takeover_p
        self.use_vision = use_vision
        self.done_seen = None
        self.overdue_s = overdue_s
        self.knots = knots
        self.dt = dt
        self.lags = np.arange(0.0, max_lag + 1e-9, dt)
        n = len(self.lags)
        self.half_fov = np.radians(half_fov_deg)
        self.sigma_m = sigma_m
        self.h1, self.h2 = stall_hazard * dt, resume_hazard * dt
        self.neg_power = neg_power
        self.pd_scale = pd_scale
        self.move, self.stall = {}, {}
        for u in knots:
            m, s = np.zeros(n), np.zeros(n)
            m[0], s[0] = 1.0 - p_stall0, p_stall0
            self.move[u], self.stall[u] = m, s
        self.t = None

    def positions(self, u, t):
        tk, xy = self.knots[u]
        when = np.maximum(t - self.lags, 0.0)
        return np.stack((np.interp(when, tk, xy[:, 0]), np.interp(when, tk, xy[:, 1])), 1)

    def _predict(self):
        for u in self.move:
            m, s = self.move[u], self.stall[u]
            new_s = s * (1 - self.h2) + m * self.h1
            new_m = m * (1 - self.h1) + s * self.h2
            shifted = np.zeros_like(new_s)
            shifted[1:] = new_s[:-1]
            shifted[-1] += new_s[-1]
            self.move[u], self.stall[u] = new_m, shifted

    def _progress(self, t, done):
        """Station-completion evidence (public task board, seen by every UAV).

        * own-plan station k of u still open at t   -> d > t - finish_k  (soft step)
        * k observed to complete now (first time)  -> d ~ N(t - finish_k, sigma),
          mixed with takeover_p in case another UAV did it."""
        done = np.asarray(done, bool)
        new = np.zeros_like(done) if self.done_seen is None else done & ~self.done_seen
        self.done_seen = done.copy()
        for u in self.move:
            for k, fin in self.routes.get(u, ()):
                if new[k] and t > 0.5:
                    g = np.exp(-0.5 * ((self.lags - (t - fin)) / self.progress_sigma) ** 2)
                    self._update(u, (1 - self.takeover_p) * g + self.takeover_p)
                elif not done[k]:
                    if t >= fin + self.overdue_s:
                        continue  # the shared rule lets the owner drop it; no evidence
                    lo = t - fin
                    if lo > -5.0:
                        # truncation, not a repeated soft push: ~1 for d >= lo - 1
                        step = 1.0 / (1.0 + np.exp(-np.clip((self.lags - lo + 1.0) / 0.25, -50, 50)))
                        self._update(u, 0.01 + 0.99 * step)
                    break  # only the first open station of u's plan

    def step(self, t, ego_xy, ego_yaw, detections, done=None, assigned=None):
        """Advance to time t and fold in this tick's anonymous detections (list of xy)."""
        if self.t is not None:
            for _ in range(max(0, int(round((t - self.t) / self.dt)))):
                self._predict()
        self.t = t
        if done is not None and self.routes:
            self._progress(t, done)
        if not self.use_vision:
            return
        ego_xy = np.asarray(ego_xy, float)
        dets = [np.asarray(z, float)[:2] for z in detections]
        fixed = {}
        if assigned:  # identity-resolved detections (e.g. from the belief model's pointer)
            for u, z in assigned.items():
                if u in self.move:
                    fixed[u] = np.asarray(z, float)[:2]
            dets = [z for z in dets if all(np.linalg.norm(z - f) > 0.5 for f in fixed.values())]
        miss, hit = {}, {}
        for u in self.move:
            X = self.positions(u, t)
            rel = X - ego_xy
            r = np.linalg.norm(rel, axis=1)
            ang = np.abs((np.arctan2(rel[:, 1], rel[:, 0]) - ego_yaw + np.pi) % (2 * np.pi) - np.pi)
            pd = np.clip(self.pd_scale * detect_prob(r) * (ang <= self.half_fov), 0.0, 0.99)
            miss[u] = (1.0 - pd) ** self.neg_power
            hit[u] = [np.maximum(pd, 0.05) * np.exp(-0.5 * (np.linalg.norm(X - z, axis=1) / self.sigma_m) ** 2)
                      + 1e-6 for z in dets]
        # greedy association by marginal-likelihood ratio
        for u, z in fixed.items():
            hit[u].append(np.maximum(0.05, 1e-3) * np.exp(-0.5 * (np.linalg.norm(self.positions(u, t) - z, axis=1) / self.sigma_m) ** 2) + 1e-6)
        pairs = []
        for u in self.move:
            if u in fixed:
                continue
            w = self.move[u] + self.stall[u]
            m0 = float(w @ miss[u]) + 1e-12
            for j in range(len(dets)):
                pairs.append((float(w @ hit[u][j]) / m0, u, j))
        used_u, used_j = set(fixed), set()
        for u in fixed:
            self._update(u, hit[u][-1])
        for ratio, u, j in sorted(pairs, reverse=True):
            if u in used_u or j in used_j or ratio < 1e-3:
                continue
            used_u.add(u); used_j.add(j)
            self._update(u, hit[u][j])
        for u in self.move:
            if u not in used_u:
                self._update(u, miss[u])

    def _update(self, u, lik):
        m, s = self.move[u] * lik, self.stall[u] * lik
        z = m.sum() + s.sum()
        if z <= 0 or not np.isfinite(z):
            return
        self.move[u], self.stall[u] = m / z, s / z

    def lag_xy(self, u, t, d):
        tk, xy = self.knots[u]
        w = max(0.0, t - d)
        return np.array([np.interp(w, tk, xy[:, 0]), np.interp(w, tk, xy[:, 1])])

    def estimate(self, u):
        w = self.move[u] + self.stall[u]
        c = np.cumsum(w)
        med = float(self.lags[min(len(c) - 1, int(np.searchsorted(c, 0.5)))])
        mean = float(w @ self.lags)
        sd = float(np.sqrt(max(0.0, w @ (self.lags - mean) ** 2)))
        return med, sd, float(self.stall[u].sum()), mean
