"""Export held-out replay episodes for the animated HTML demo. usage: export_demo.py OUT.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viz_report as V

def r2(a): return np.round(np.asarray(a, float), 2).tolist()

eps = []
for seed in range(30040, 30060):
    run = V.Run(V.trace_path("filte", seed))
    z = np.load(f"{V.W}/breplay/ho_s42_seed{seed}.npz")
    t = z["t"]; T = len(t); F = z["mean"].shape[3]
    yaw = [[V.yaw_of(run.z["ego"][run.f(tt), u, 3:7]) for u in range(4)] for tt in t]
    vis = [[run.visible(tt, o) for o in range(4)] for tt in t]
    sched = [[r2([run.sched_xy(u, tt + .25 * (q + 1)) for q in range(F)]) for u in range(4)] for tt in t]
    since = np.full((4, T, 3), 99.0)
    for o in range(4):
        for r in range(3):
            last = -1
            for i in range(T):
                if z["seen"][o, i, r]: last = i
                since[o, i, r] = 99.0 if last < 0 else (i - last) * float(z["dt"])
    eps.append(dict(seed=seed, dt=float(z["dt"]), t=r2(t), others=z["others"].tolist(),
                    truth=r2(z["truth"]), yaw=r2(yaw), pred=r2(z["mean"]), seen=z["seen"].astype(int).tolist(),
                    since=r2(since), vis=vis, sched=sched, completed=z["completed"].astype(int).tolist(),
                    selection=z["selection"].tolist(),
                    stations=r2(run.st), station_ids=run.j["station_ids"], bases=r2(run.bases),
                    late=run.late, delay=round(float(run.delay), 1), outcome=run.end))
    print(seed, T, run.late, run.delay, run.end, flush=True)
json.dump(dict(fov_deg=2 * V.FOV, range_m=V.RNG, xl=V.XL, yl=V.YL, horizon=F, episodes=eps),
          open(sys.argv[1], "w"), separators=(",", ":"))
