"""Closed-loop predictors for E5 (xinti 2026-12-23).

``BeliefV3Online`` rebuilds, at every 0.25 s allocator sample, exactly the
features the Task 4 dataset builder produced offline (see trans_dataset /
trans_train_v2.prepare_split) from the allocator's own LocalTracker, its own
ego history, the shared station flags and the public zero-communication
schedule, then runs the v3 belief model.  No simulator truth is read.

``PrivilegedRegistry`` is the E1 privileged reference: allocator instances in
the same process publish their true position and current target, and a
privileged allocator reads its teammates' entries.  This is equivalent to
perfect communication and is a reference, never a legal method.
"""

from collections import deque

import numpy as np

from .trans_dataset import _schedule_prior_at_time


class BeliefV3Online:
    def __init__(self, checkpoint_path, device="cpu", track_max_age_s=3.0, tolerance_s=0.03):
        import torch
        from .trans_model_v3 import load_task4_v3_checkpoint
        self.torch = torch
        self.device = torch.device(device)
        self.model, ck = load_task4_v3_checkpoint(checkpoint_path, self.device)
        self.norm = ck["normalization"]
        self.H = self.model.history_length
        self.P = self.model.peer_capacity
        self.K = self.model.station_count
        self.dt = self.model.dt_s
        self.max_age = float(track_max_age_s)
        self.tol = float(tolerance_s)
        self.ego = deque(maxlen=400)   # every allocator call (62 Hz), ~6 s
        self.routes = None
        self.tracker = None
        self.last = None

    def configure_mission(self, bases, stations_xyz, routes, arrive, finish, speed, own_index, layout_id=0):
        self.bases, self.routes, self.arrive, self.finish = bases, routes, arrive, finish
        self.stations = np.asarray(stations_xyz, np.float32)
        self.speed, self.own, self.layout_id = float(speed), int(own_index), int(layout_id)
        self.others = [u for u in range(len(routes)) if u != self.own][:self.P]

    def _n(self, x, key):
        s = self.norm[key]
        return ((np.asarray(x, np.float32) - np.asarray(s["mean"], np.float32)) / np.asarray(s["scale"], np.float32)).astype(np.float32)

    def push_ego(self, t, ego13):
        self.ego.append((float(t), np.asarray(ego13, np.float32).copy()))

    def predict(self, t, done):
        if self.routes is None or not self.ego or self.tracker is None:
            return None
        H, P, K = self.H, self.P, self.K
        # same linear interpolation at anchor - k*dt as the offline builder (gru_dataset._interpolate)
        et = np.array([x[0] for x in self.ego]); ev = np.stack([x[1] for x in self.ego])
        q = np.clip(t - np.arange(H - 1, -1, -1) * self.dt, et[0], et[-1])
        ego = np.stack([np.interp(q, et, ev[:, c]) for c in range(13)], -1).astype(np.float32)
        ego_valid = np.ones(H, bool)
        tr = self.tracker
        visible = set(tr.visible)
        active = {i: list(k.input_history) for i, k in tr.tracks.items()
                  if k.input_history and t - k.last_seen <= self.max_age + 1e-9}
        order = sorted(active, key=lambda i: (i not in visible, -active[i][-1][0], i))[:P]
        hist_t = t - np.arange(H - 1, -1, -1) * self.dt
        raw = np.zeros((P, H, 6), np.float32); hv = np.zeros((P, H), bool); vis = np.zeros(P, bool)
        for s, i in enumerate(order):
            vis[s] = i in visible
            h = [x for x in active[i] if x[0] <= t + 1e-8]
            if not h:
                continue
            ht = np.array([x[0] for x in h])
            for j, rt in enumerate(hist_t):
                n = int(np.argmin(np.abs(ht - rt)))
                if abs(ht[n] - rt) <= self.tol:
                    raw[s, j, :3], raw[s, j, 3:] = h[n][1], h[n][2]
                    hv[s, j] = True
        ok = hv.any(-1)
        last_from_end = np.argmax(hv[:, ::-1], -1)
        last_idx = H - 1 - last_from_end
        age = np.where(ok, last_from_end, H)
        lp = raw[np.arange(P), last_idx, :3]; lv = raw[np.arange(P), last_idx, 3:]
        peer_n = self._n(raw, "input__peer_observation")
        last_n = peer_n[np.arange(P), last_idx]
        offset = np.where(ok[:, None], (lp - ego[-1, :3]) / 5.0, 0.0).astype(np.float32)
        prior = np.stack([_schedule_prior_at_time(u, t, self.bases, self.stations, self.routes,
                                                  self.arrive, self.finish, self.speed) for u in self.others])
        if len(self.others) < P:
            prior = np.concatenate([prior, np.zeros((P - len(self.others), 8), np.float32)])
        T = lambda x, dt=None: self.torch.as_tensor(x[None], device=self.device) if dt is None else self.torch.as_tensor(x[None], dtype=dt, device=self.device)
        b = dict(ego_history=T(self._n(ego, "input__ego_state")), ego_valid=T(ego_valid),
                 peer_history=T(peer_n), peer_valid=T(hv), peer_visible=T(vis),
                 track_last_norm=T(last_n.astype(np.float32)), track_offset=T(offset),
                 track_last_pos=T(lp.astype(np.float32)), track_last_vel=T(lv.astype(np.float32)),
                 track_age=T(age.astype(np.int64)), track_ok=T(ok),
                 station_pos=T(self._n(self.stations[:K], "input__station_positions")),
                 station_done=T(np.asarray(done, bool)[:K]),
                 schedule_prior=T(self._n(prior, "input__schedule_prior")),
                 prior_pos=T(prior[:, :3].astype(np.float32)), prior_vel=T(prior[:, 3:5].astype(np.float32)),
                 layout_id=self.torch.tensor([self.layout_id], device=self.device))
        with self.torch.no_grad():
            o = self.model(b)
        f = lambda k: o[k][0].float().cpu().numpy()
        res = dict(track_traj=f("track_traj"), track_ok=ok, track_ids=order,
                   pointer=self.torch.softmax(o["pointer_logits"][0], -1).cpu().numpy(),
                   mean=f("position"), intent=self.torch.softmax(o["intent_logits"][0], -1).cpu().numpy(),
                   others=list(self.others))
        self.last = res
        return res


class PrivilegedRegistry:
    """Process-wide store of every allocator's true state (reference only)."""
    _store = {}

    @classmethod
    def publish(cls, key, uav, t, position, target):
        cls._store.setdefault(key, {})
        entry = cls._store[key].setdefault(uav, {"hist": deque(maxlen=12)})
        entry["hist"].append((float(t), np.asarray(position[:2], float).copy()))
        entry["target"] = target

    @classmethod
    def teammates(cls, key, uav):
        return {u: e for u, e in cls._store.get(key, {}).items() if u != uav}

    @classmethod
    def reset(cls, key):
        cls._store.pop(key, None)


class PrivilegedView:
    """Per-allocator handle on the registry (bound in the allocator's _start)."""

    def bind(self, key, uav):
        self.key, self.uav = key, uav

    def teammates(self):
        return PrivilegedRegistry.teammates(self.key, self.uav)
