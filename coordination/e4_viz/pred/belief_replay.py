"""Replay the v3 belief Transformer offline on a recorded E5 trace (xinti 2026-12-25).

For every observer UAV, rebuild its LocalTracker and the online predictor from the
trace's own recorded observations (ego, anonymous detections, station board) and run
the model every 0.25 s.  Nothing from simulator truth enters the model; truth is only
saved next to it for scoring and visualisation.

usage: belief_replay.py TRACE.json CKPT OUT.npz
saves: t (N,), others (4,3), mean (4,N,3,F,2) predicted teammate xy over the horizon,
       intent (4,N,3,C), truth (N,4,2), seen (4,N,3) teammate currently visible to observer
"""
import json
import sys

import numpy as np

from coordination.belief_online import BeliefV3Online
from coordination.tracking import LocalTracker
from coordination.trans_dataset import _public_schedule_for_episode

trace, ck, out = sys.argv[1], sys.argv[2], sys.argv[3]
raw = dict(np.load(trace[:-5] + ".npz")); meta = json.load(open(trace))
meta["_seed"] = meta["seed"]; meta["_source_strategy"] = "coordination_open_multi_occupancy_local"
n = raw["ego"].shape[1]
coord = meta["method_config"]["coordination"]
T = raw["t"]
grid = np.arange(0.0, T[-1] - 1e-6, 0.25)
res = {}
for obs in range(n):
    pred = BeliefV3Online(ck, "cpu")
    bases, routes, arrive, finish, speed, router = _public_schedule_for_episode(
        meta, n, np.asarray(meta["stations"], np.float32), meta["seed"])
    pred.configure_mission(bases, meta["stations"], routes, arrive, finish, speed, obs, 0)
    tr = LocalTracker(float(coord.get("track_max_age_s", 3.0)), float(coord.get("association_gate_m", 0.8)),
                      float(coord.get("gate_growth_mps", 0.5)), int(coord.get("history_len", 12)))
    pred.tracker = tr
    M, I, S, ts = [], [], [], []
    nxt = 0.0
    for f in range(len(T)):
        t = float(T[f])
        tr.update(t, raw["ego"][f, obs], raw["dynamic"][f, obs], raw["valid"][f, obs],
                  object_type=raw["object_type"][f, obs], sensor_origin=raw["sensor_origin_world"][f, obs])
        pred.push_ego(t, raw["ego"][f, obs])
        if t + 1e-9 < nxt:
            continue
        while nxt <= t + 1e-9:
            nxt += 0.25
        tr.sample(t)
        r = pred.predict(t, raw["station_completed"][f])
        if r is None:
            continue
        ts.append(t)
        M.append(r["mean"][:len(r["others"]), :, :2])
        I.append(r["intent"][:len(r["others"])])
        vis = raw["valid"][f, obs] & (raw["object_type"][f, obs] == 1)
        su = set(int(u) for u in raw["slot_uav"][f, obs][vis] if u >= 0)
        S.append([u in su for u in r["others"]])
    res[obs] = dict(t=np.array(ts), mean=np.array(M), intent=np.array(I), seen=np.array(S), others=r["others"])
    print("observer", obs, "predictions", len(ts), flush=True)
# align on a common time grid (observers can start one tick apart)
tc = res[0]["t"]
for obs in range(1, n):
    m = min(len(tc), len(res[obs]["t"])); tc = tc[:m]
m = len(tc)
idx = [np.searchsorted(T, x) for x in tc]
np.savez_compressed(out, t=tc, others=np.array([res[o]["others"] for o in range(n)]),
                    mean=np.stack([res[o]["mean"][:m] for o in range(n)]),
                    intent=np.stack([res[o]["intent"][:m] for o in range(n)]),
                    seen=np.stack([res[o]["seen"][:m] for o in range(n)]),
                    truth=raw["truth"][idx][:, :, :2], selection=raw["selection"][idx],
                    completed=raw["completed"][idx], dt=0.25)
print("saved", out, "steps", m)
