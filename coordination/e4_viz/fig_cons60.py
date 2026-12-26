import glob, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = "/workspace/xinti-wm-fix-20261223/e5"
sets = [("all60", a) for a in ["pubfe","schpe","prive","ppsf","schede","pspe","filte"]] + [("noplan", "noplan"), ("noplan", "noplancv")]
col = {"pubfe":"#1f77b4","schpe":"#1f77b4","ppsf":"#2ca02c","prive":"#7f7f7f","schede":"#ff7f0e","pspe":"#d62728","filte":"#d62728","noplan":"#000000","noplancv":"#000000"}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d; return c-h, c+h
fig, ax = plt.subplots(figsize=(7.4, 4.8))
for r, a in sets:
    fs = sorted(glob.glob(f"{W}/{r}/D+L/{a}/seed*/traces/seed*.json"))
    succ = []; dups = []
    for f in fs:
        o = json.load(open(f))["outcome"]; succ.append(bool(o["mission_success"]))
        z = np.load(f[:-5] + ".npz"); sel = z["selection"]; comp = z["completed"]; d = n = 0
        for k in range(0, len(sel), 8):
            s = [x for x in sel[k] if x >= 0 and not comp[k, x]]; n += 1; d += len(s) != len(set(s))
        dups.append(d / max(n, 1))
    k, n = sum(succ), len(succ); lo, hi = wilson(k, n); x = np.mean(dups) * 100; y = k / n * 100
    ax.errorbar(x, y, yerr=[[y - lo*100], [hi*100 - y]], fmt="o", color=col[a], ms=8, capsize=3, zorder=3)
    off = {"schpe": (-78, 2), "pubfe": (10, 0), "prive": (10, -14), "noplancv": (6, 6), "noplan": (6, -14), "pspe": (6, 6), "filte": (6, -14)}.get(a, (6, 4))
    ax.annotate(f"{a} {k}/{n}", (x, y), xytext=off, textcoords="offset points", fontsize=9)
    print(f"{a:9s} {k}/{n} dup {x:.2f}%")
ax.set_xscale("symlog", linthresh=1); ax.set_xlim(-0.2, 100)
ax.set_xlabel("duplicate-claim time fraction (%, symlog)"); ax.set_ylabel("mission success (%), 95% Wilson CI")
ax.grid(alpha=.3); ax.set_title("Open D+L, 60 seeds: team consistency, not accuracy, drives success\n(noplan = no prior plan, 20 seeds)", fontsize=10)
fig.tight_layout(); fig.savefig("/workspace/xinti-wm-fix-20261223/figs/consistency_vs_success_60.png", dpi=150)
