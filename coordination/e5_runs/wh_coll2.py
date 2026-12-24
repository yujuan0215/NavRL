import json, glob, numpy as np, collections
B = "/workspace/xinti-wm-fix-20261223/e5/"
def spacing(root):
    out = []
    for f in glob.glob(B + root + "/*/schede/seed*/traces/seed*.json"):
        st = np.asarray(json.load(open(f))["stations"])[:, :2]
        d = np.linalg.norm(st[:, None] - st[None], axis=-1) + np.eye(len(st)) * 99
        out.append((d.min(1) < 1.5).mean())
    return np.mean(out)
print("frac stations with neighbour <1.5m: open", round(spacing("mem_fault"), 2), "warehouse", round(spacing("mem_wh"), 2))
fail = collections.defaultdict(dict)
for f in glob.glob(B + "mem_wh/*/*/seed*/traces/seed*.json"):
    arm = f.split("/")[-4]
    if arm not in ("schede", "prive", "pubfe", "pubme"): continue
    j = json.load(open(f)); o = j["outcome"]
    if o["mission_success"]: continue
    z = np.load(f[:-5] + ".npz"); tr = z["truth"][-1, :, :2]; st = np.asarray(j["stations"])[:, :2]
    D = np.linalg.norm(tr[:, None] - tr[None], axis=-1) + np.eye(4) * 99; a, b = np.unravel_index(D.argmin(), (4, 4))
    na = np.linalg.norm(st - tr[a], axis=1).argmin(); nb = np.linalg.norm(st - tr[b], axis=1).argmin()
    fail[o["seed"]][arm] = (round(float(z["t"][-1]), 1), f"{a}-{b}", int(na) == int(nb), round(float(np.linalg.norm(st[na] - st[nb])), 2), "timeout" if o["timeout"] else "")
for s in sorted(fail): print(s, len(fail[s]), fail[s])
