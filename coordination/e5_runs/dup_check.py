import glob, json, sys, numpy as np
from collections import defaultdict
root = sys.argv[1]
out = defaultdict(list); dis = defaultdict(list)
for f in sorted(glob.glob(f'{root}/*/*/seed*/traces/seed*.json')):
    arm = f.split('/')[-4]
    z = np.load(f[:-5] + '.npz'); sel = z['selection']; comp = z['completed']
    dup = 0; n = 0
    for k in range(0, len(sel), 8):
        s = [x for x in sel[k] if x >= 0 and not comp[k, x]]
        n += 1; dup += len(s) != len(set(s))
    out[arm].append(dup / n)
    j = json.load(open(f))
    est = defaultdict(dict)
    for i, st in enumerate(j['allocator_stats']):
        for t, u, d, *_ in st.get('ec_lateness', []):
            est[(round(t), u)][i] = d
    for key, v in est.items():
        if len(v) >= 2:
            dis[arm].append(np.ptp(list(v.values())))
for a in sorted(out):
    print(f"{a:8s} dup_frac {np.mean(out[a]):.3f}  est_spread_mean {np.mean(dis[a]) if dis[a] else float('nan'):.2f}s  spread>5s {np.mean(np.array(dis[a])>5) if dis[a] else float('nan'):.2f}")
