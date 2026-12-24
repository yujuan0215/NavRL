import json, glob, sys, numpy as np, collections
root = sys.argv[1]; rows = []
for f in sorted(glob.glob(root + "/*/*/seed*/traces/seed*.json")):
    j = json.load(open(f)); o = j["outcome"]
    if o["mission_success"] or o["timeout"]:
        continue
    arm = f.split("/")[-4]; z = np.load(f[:-5] + ".npz")
    tr = z["truth"][:, :, :2]; t = z["t"]; sel = z["outer_assignment_station"]; comp = z["completed"]
    st = np.asarray(j["stations"])[:, :2]; bs = np.asarray(j["bases"])[:, :2]
    D = np.linalg.norm(tr[:, :, None] - tr[:, None], axis=-1) + np.eye(4) * 99
    K = len(t) - 1; lo = max(0, K - int(3 / j["dt_s"]))
    k = lo + int(D[lo:K + 1].reshape(-1, 16).min(1).argmin())   # closest approach in last 3 s
    a, b = np.unravel_index(D[k].argmin(), (4, 4)); w = int(1.0 / j["dt_s"])
    vel = [(tr[k, u] - tr[max(0, k - w), u]) / (t[k] - t[max(0, k - w)]) for u in (a, b)]
    sp = [float(np.linalg.norm(v)) for v in vel]
    if min(sp) < 0.08: geom = "one-hovering"
    else:
        c = float(vel[0] @ vel[1] / sp[0] / sp[1]); geom = "head-on" if c < -0.5 else ("same-dir" if c > 0.5 else "crossing")
    nopen = int((~comp[k].astype(bool)).sum())
    tg = [int(sel[k, u]) for u in (a, b)]
    def where(u):
        p = tr[k, u]; ds = np.linalg.norm(st - p, axis=1).min(); db = np.linalg.norm(bs - p, axis=1).min()
        return "station" if ds < 1.0 else ("base" if db < 1.0 else "transit")
    def role(u, g):
        if g < 0 or nopen == 0: return "return"
        return "alloc"
    roles = [role(u, g) for u, g in zip((a, b), tg)]
    same = tg[0] >= 0 and tg[0] == tg[1]
    seen = [bool((z["slot_uav"][max(0, k - 2 * w):k + 1, x] == y).any()) for x, y in ((a, b), (b, a))]
    late = [u for u in range(4) if o["path_length_by_uav_m"][u] < 1.0]
    rows.append(dict(arm=arm, seed=o["seed"], kind="coll" if o["uav_to_uav_collision"] else "oob", t=round(float(t[k]), 1), dmin=round(float(D[k].min()), 2),
                     pair=f"{a}-{b}", roles="/".join(sorted(roles)), same=same, geom=geom, where="/".join(sorted(where(u) for u in (a, b))),
                     nopen=nopen, seen=seen, late_in_pair=any(u in late for u in (a, b)), sp=[round(s, 2) for s in sp]))
for r in rows: print(r)
print()
for key in ("kind", "roles", "same", "geom", "where", "late_in_pair"):
    print(key, dict(collections.Counter(r[key] for r in rows)))
print("seen both", sum(all(r["seen"]) for r in rows), "neither", sum(not any(r["seen"]) for r in rows), "of", len(rows))
