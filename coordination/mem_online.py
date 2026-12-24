"""Online inference of the memory lateness model (xinti 2026-12-24).

Builds exactly the inputs of coordination/mem_dataset.py from what this UAV knows
(own pose, anonymous peer detections, public schedule, public station board) and
returns each teammate's predicted schedule lag. Checkpoint: env NAVRL_MEM_CKPT."""
import os

import numpy as np
import torch

from .mem_train import Net

W, NDET = 60, 3


def _interp(kn, when):
    tk, xy = kn
    when = np.maximum(when, 0.0)
    return np.stack((np.interp(when, tk, xy[..., 0]), np.interp(when, tk, xy[..., 1])), -1)


def _phase_fit(kn, z, t):
    lags = np.arange(0.0, max(t, 0.0) + 1e-6, 0.5)
    err = np.linalg.norm(_interp(kn, t - lags) - z[None], axis=1)
    i = int(np.argmin(err + 0.02 * lags))
    return lags[i], err[i]


class MemEstimator:
    def __init__(self, knots, owner, finish, identity, ckpt=None, window=60, events='times', public=False):
        self.public = public
        if public:
            window = 2
            ckpt = ckpt or os.environ.get('NAVRL_PUBMEM_CKPT')
        self.knots, self.owner, self.finish, self.me = knots, np.asarray(owner), np.asarray(finish, float), identity
        self.window, self.events = window, events
        self.others = sorted(knots)
        ckpt = ckpt or os.environ['NAVRL_MEM_CKPT']
        self.net = Net(22)
        self.net.load_state_dict(torch.load(ckpt, map_location='cpu'))
        self.net.eval()
        self.tokens = {u: [] for u in self.others}   # (tau, feature[21])
        self.next_sec = 0.0
        self.done_time = np.full(len(finish), np.inf)

    def push(self, t, ego, dets, done):
        done = np.asarray(done, bool)
        self.done_time[done & ~np.isfinite(self.done_time)] = t
        if t + 1e-9 < self.next_sec:
            return
        tau = self.next_sec
        while self.next_sec <= t + 1e-9:
            self.next_sec += 1.0
        q = ego[3:7]
        yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
        exy = np.asarray(ego[:2], float)
        for u in self.others:
            df = np.zeros((NDET, 5), np.float32)
            for k, z in enumerate(dets[:NDET]):
                z = np.asarray(z, float)[:2]
                lg, er = _phase_fit(self.knots[u], z, tau)
                df[k] = (*(z - exy), 1.0, lg, er)
            sx = _interp(self.knots[u], np.array([tau]))[0]
            feat = np.concatenate([exy, [np.cos(yaw), np.sin(yaw)], sx, df.ravel()]).astype(np.float32)
            self.tokens[u].append((tau, feat))
            if len(self.tokens[u]) > W:
                self.tokens[u].pop(0)

    def estimate(self, t):
        if not self.tokens[self.others[0]]:
            return {u: 0.0 for u in self.others}
        wins, msks, stns = [], [], []
        dt = self.done_time
        for u in self.others:
            tok = self.tokens[u][-self.window:]
            win = np.zeros((self.window, 22), np.float32)
            msk = np.zeros(self.window, bool)
            n = len(tok)
            win[self.window - n:, 0] = [(a - t) / 60.0 for a, _ in tok]
            win[self.window - n:, 1:] = np.stack([f for _, f in tok])
            msk[self.window - n:] = True
            win[:, 1:3] /= 10.0
            win[:, 5:7] /= 10.0
            det = win[:, 7:].reshape(self.window, 3, 5)
            det[..., :2] /= 4.0
            det[..., 3] /= 30.0
            det[..., 4] = np.minimum(det[..., 4], 10.0) / 10.0
            win[:, 7:] = det.reshape(self.window, 15)
            fin = np.isfinite(dt) & (dt <= t)
            stn = np.stack([self.owner == u, self.owner == self.me, (self.finish - t) / 60.0, fin,
                            np.where(fin, dt - t, 0.0) / 60.0 if self.events == 'times'
                            else np.zeros(len(dt))], 1).astype(np.float32)
            if self.public:
                win[:] = 0.0; msk[:] = False; stn[:, 1] = 0.0
            wins.append(win); msks.append(msk); stns.append(stn)
        with torch.no_grad():
            y = self.net(torch.as_tensor(np.stack(wins)), torch.as_tensor(np.stack(msks)),
                         torch.as_tensor(np.stack(stns)), torch.full((len(self.others),), t / 60.0)).numpy()
        return {u: float(v) for u, v in zip(self.others, y)}
