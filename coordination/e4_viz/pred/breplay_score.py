"""Score belief_replay outputs: ADE over the 2 s horizon, split by visible / unseen and by
whether the teammate is the late (delayed) UAV.  Baseline: schedule position (lag 0).
usage: breplay_score.py TRACE.json REPLAY.npz [REPLAY.npz ...]  (trace list via @file also ok)"""
import json
import sys

import numpy as np

from coordination.e5_filter_eval import knots_of
from coordination.e5_unseen import schedule


def interp(kn, t):
    ts, xy = kn
    t = np.clip(t, ts[0], ts[-1])
    return np.stack([np.interp(t, ts, xy[:, 0]), np.interp(t, ts, xy[:, 1])], -1)


rows = []
pairs = sys.argv[1:]
for trace, rep in zip(pairs[0::2], pairs[1::2]):
    j = json.load(open(trace)); z = np.load(rep)
    core = schedule(j); kn = knots_of(core)
    I, SEL, DONE = z["intent"], z["selection"], z["completed"]
    K = len(j["stations"])
    late = int(np.argmax([s.get("start_delay_s") or 0.0 for s in j["allocator_stats"]]))
    t, M, S, TR = z["t"], z["mean"], z["seen"], z["truth"]
    F = M.shape[3]
    for o in range(4):
        for r, u in enumerate(z["others"][o]):
            for i in range(len(t) - F):
                fut = TR[i + 1:i + 1 + F, u]
                e_model = np.linalg.norm(M[o, i, r] - fut, axis=-1).mean()
                e_sched = np.linalg.norm(interp(kn[u], t[i] + 0.25 * np.arange(1, F + 1)) - fut, axis=-1).mean()
                # how long since o last saw u
                seen_idx = np.flatnonzero(S[o, :i + 1, r])
                since = 99.0 if not len(seen_idx) else (i - seen_idx[-1]) * 0.25
                tgt = int(SEL[i, u])
                if 0 <= tgt < K and not DONE[i, tgt]:
                    top = int(np.argmax(I[o, i, r]))
                    nxt = next((k for k in core.plan[u] if not DONE[i, k]), -1)
                    hit_m, hit_s = float(top == tgt), float(nxt == tgt)
                else:
                    hit_m = hit_s = np.nan
                rows.append((u == late, since, e_model, e_sched, hit_m, hit_s))
R = np.array(rows, float)
bins = [("visible", R[:, 1] == 0), ("unseen<2s", (R[:, 1] > 0) & (R[:, 1] <= 2)),
        ("unseen 2-10s", (R[:, 1] > 2) & (R[:, 1] <= 10)), ("unseen>10s/never", R[:, 1] > 10)]
print("ADE over 2 s horizon (m): transformer | schedule   [n]      next-station top-1: transformer | schedule")
for who, wm in (("on-plan teammates", R[:, 0] == 0), ("LATE teammate", R[:, 0] == 1)):
    print(who)
    for name, bm in bins:
        m = wm & bm
        if m.sum():
            print(f"   {name:17s} {R[m, 2].mean():5.2f} | {R[m, 3].mean():5.2f}   [{int(m.sum())}]      {np.nanmean(R[m, 4]):.2f} | {np.nanmean(R[m, 5]):.2f}")
