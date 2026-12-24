"""Memory-length ablation dataset (xinti 2026-12-24).

One sample per (episode, ego i, teammate u, t on a 1 s grid). Inputs are only what
ego i can know: its own pose and anonymous peer detections, the public schedule, and
the public station board. Target: teammate u's schedule lag at t (monotone phase
alignment of its true track; label only).

  time tokens  (1 Hz, last 60 s): age, ego xy, yaw cos/sin, u's scheduled xy at tau,
               up to 3 detections: rel xy, valid, phase-fit lag to u, fit error
  station tokens (12): owner==u, owner==ego, finish_k - t, done, done_time - t
  global: t

usage: mem_dataset.py OUT.npz ROOT [ROOT ...]
"""
import glob
import json
import sys

import numpy as np

from coordination.e5_filter_eval import dp_lateness, knots_of, yaw_of
from coordination.e5_unseen import schedule
from coordination.lateness_filter import LatenessFilter

W = 60
NDET = 3
PEER = 1


def interp_xy(kn, when):
    tk, xy = kn
    when = np.maximum(when, 0.0)
    return np.stack((np.interp(when, tk, xy[:, 0]), np.interp(when, tk, xy[:, 1])), -1)


def phase_fit(kn, z, t):
    lags = np.arange(0.0, max(t, 0.0) + 1e-6, 0.5)
    pts = interp_xy(kn, t - lags)
    err = np.linalg.norm(pts - z[None], axis=1)
    i = int(np.argmin(err + 0.02 * lags))
    return lags[i], err[i]


def episode(f):
    j = json.load(open(f))
    z = np.load(f[:-5] + '.npz')
    core = __import__("coordination.wh_sched", fromlist=["x"]).schedule_wh(j) if "/mem_wh/" in f else schedule(j)
    kn = knots_of(core)
    T = z['t']
    ego, truth, comp = z['ego'], z['truth'], z['completed']
    dyn, val, typ, org = z['dynamic'], z['valid'], z['object_type'], z['sensor_origin_world']
    vis, slot = z['peer_visible_mask'], z['slot_uav']
    seconds = np.arange(0.0, T[-1] + 1e-9, 1.0)
    fi = np.minimum(np.searchsorted(T, seconds), len(T) - 1)
    done_time = np.full(12, np.inf)
    for k in range(12):
        if comp[:, k].any():
            done_time[k] = T[np.argmax(comp[:, k])]
    owner = np.full(12, -1)
    for u, r in enumerate(core.plan):
        for k in r:
            owner[k] = u
    finish = np.array([float(core.finish[k]) for k in range(12)])
    lag = {u: dp_lateness(kn[u], T, truth[:, u, :2]) for u in kn}
    out = []
    for i in range(4):
        # per-second ego features + detections (shared across teammates)
        e_xy = ego[fi, i, :2]
        e_yaw = yaw_of(ego[fi, i, 3:7])
        dets = []
        for s, k in enumerate(fi):
            m = np.flatnonzero(val[k, i] & (typ[k, i] == PEER))[:NDET]
            dets.append([org[k, i, :2] + dyn[k, i, q, :2] for q in m])
        # the filter, run at 4 Hz, as a reference estimate on the same samples
        others = [u for u in kn if u != i]
        filt = LatenessFilter({u: kn[u] for u in others},
                              routes={u: [(k, float(core.finish[k])) for k in core.plan[u]] for u in others},
                              overdue_s=15.0)
        f_est = {u: np.zeros(len(seconds)) for u in others}
        nt, s_ptr = 0.0, 0
        for k in range(len(T)):
            if T[k] + 1e-9 >= nt:
                nt += 0.25
                m = val[k, i] & (typ[k, i] == PEER)
                filt.step(float(T[k]), ego[k, i, :2], float(yaw_of(ego[k, i, 3:7])),
                          [org[k, i, :2] + dyn[k, i, q, :2] for q in np.flatnonzero(m)], comp[k])
            while s_ptr < len(seconds) and fi[s_ptr] == k:
                for u in others:
                    f_est[u][s_ptr] = filt.estimate(u)[0]
                s_ptr += 1
        for u in others:
            sched_xy = interp_xy(kn[u], seconds)
            dfeat = np.zeros((len(seconds), NDET, 5), np.float32)
            for s in range(len(seconds)):
                for q, zz in enumerate(dets[s]):
                    lg, er = phase_fit(kn[u], zz, seconds[s])
                    dfeat[s, q] = (*(zz - e_xy[s]), 1.0, lg, er)
            tok = np.concatenate([e_xy, np.cos(e_yaw)[:, None], np.sin(e_yaw)[:, None], sched_xy,
                                  dfeat.reshape(len(seconds), -1)], 1).astype(np.float32)
            st_lag, lab = lag[u]
            for s in range(2, len(seconds)):
                t = seconds[s]
                win = np.zeros((W, tok.shape[1] + 1), np.float32)
                lo = max(0, s - W + 1)
                n = s - lo + 1
                win[W - n:, 0] = (seconds[lo:s + 1] - t)
                win[W - n:, 1:] = tok[lo:s + 1]
                seen_mask = np.zeros(W, bool); seen_mask[W - n:] = True
                stn = np.stack([owner == u, owner == i, finish - t, done_time <= t,
                                np.where(done_time <= t, done_time - t, 0.0)], 1).astype(np.float32)
                k = fi[s]
                y = float(lab[min(len(lab) - 1, int(round(t / 0.25)))])
                visible = bool((vis[k, i] & (slot[k, i] == u)).any())
                out.append((win, seen_mask, stn, t, y, visible, f_est[u][s], i, u))
    return out


def _one(f):
    import zlib
    seed = int(f.split('seed')[-1].split('.')[0])
    env = 1 if '/mem_wh/' in f else 0
    try:
        ep = episode(f)
    except Exception as e:
        print('skip', f, e, flush=True)
        return []
    print(f, len(ep), flush=True)
    eid = zlib.crc32(f.encode()) % 1000000
    return [r + (seed, eid, env) for r in ep]


def main(dst, roots):
    from multiprocessing import Pool
    files = [f for root in roots for f in sorted(glob.glob(f'{root}/*/*/seed*/traces/seed*.json'))]
    with Pool(8) as pool:
        rows = [r for ep in pool.imap(_one, files) for r in ep]
    win, msk, stn, t, y, vis, fe, ii, uu, sd, eid, env = map(np.array, zip(*rows))
    np.savez_compressed(dst, win=win.astype(np.float16), msk=msk, stn=stn, t=t.astype(np.float32),
                        y=y.astype(np.float32), vis=vis, filt=fe.astype(np.float32),
                        ego=ii.astype(np.int8), mate=uu.astype(np.int8), seed=sd, ep=eid, env=env.astype(np.int8))
    print('samples', len(y), 'warehouse', int(env.sum()))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
