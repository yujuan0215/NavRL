import json, glob, numpy as np, collections
B = "/workspace/xinti-wm-fix-20261223/e5/mem_wh/D+L/"
for arm in ("schede", "pubfe", "pubme", "prive"):
  for f in sorted(glob.glob(B + arm + "/seed*/traces/seed*.json")):
    j = json.load(open(f)); o = j["outcome"]
    if o["mission_success"] or o["timeout"]: continue
    z = np.load(f[:-5] + ".npz"); tr = z["truth"][:, :, :2]; t = z["t"]; sel = z["outer_assignment_station"]; dt = j["dt_s"]
    st = np.asarray(j["stations"])[:, :2]; ids = j["station_ids"]; comp = z["completed"]
    D = np.linalg.norm(tr[-1][:, None] - tr[-1][None], axis=-1) + np.eye(4) * 99; a, b = np.unravel_index(D.argmin(), (4, 4))
    out = []
    for u in (a, b):
        sp = np.linalg.norm(np.diff(tr[:, u], axis=0), axis=1) / dt
        k = len(sp) - 1
        while k > 0 and sp[k] < 0.1: k -= 1
        n = int(np.linalg.norm(st - tr[-1, u], axis=1).argmin())
        dwell = t[-1] - t[k]
        # which station was u last servicing / heading to
        tg = int(sel[-1, u]); out.append(f"U{u} tgt={ids[tg] if tg>=0 else -1} near={ids[n]}({np.linalg.norm(st[n]-tr[-1,u]):.2f}m, done={bool(comp[-1,n])}) still={dwell:.1f}s")
    print(arm, o["seed"], " | ".join(out))
