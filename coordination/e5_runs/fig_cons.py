import glob, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = "/workspace/xinti-wm-fix-20261223/e5"
roots = {"cmp20b": ["base","schede","cve","beliefe","filte","meme","prive","pubfe"], "abl20": ["schpe","pspe","pvfe","ppsf","ppsm"], "memce": ["meme"], "e1_360": ["mvfe"]}
lab = {"memce/meme": "memce", "e1_360/mvfe": "mvfe(360)"}
pts = []
for r, arms in roots.items():
    for a in arms:
        fs = sorted(glob.glob(f"{W}/{r}/D+L/{a}/seed*/traces/seed*.json"))
        if len(fs) < 20: continue
        succ = []; dups = []
        for f in fs:
            o = json.load(open(f))["outcome"]; succ.append(o["mission_success"])
            z = np.load(f[:-5] + ".npz"); sel = z["selection"]; comp = z["completed"]; d = n = 0
            for k in range(0, len(sel), 8):
                s = [x for x in sel[k] if x >= 0 and not comp[k, x]]; n += 1; d += len(s) != len(set(s))
            dups.append(d / n)
        pts.append((lab.get(f"{r}/{a}", a), np.mean(dups) * 100, np.mean(succ) * 100, len(fs)))
pub = {"pubfe","schpe","pvfe","ppsf","ppsm","mvfe(360)"}
fig, ax = plt.subplots(figsize=(7, 4.6))
groups = []
for p in sorted(pts, key=lambda p: p[1]):
    for g in groups:
        if abs(g[-1][1] - p[1]) < 1.2 and g[-1][2] == p[2]:
            g.append(p); break
    else:
        groups.append([p])
pts_l = [(" / ".join(q[0] for q in g), np.mean([q[1] for q in g]), g[0][2], g[0][3], g) for g in groups]
for name, d, s, n, g in pts_l:
    for q in g:
        c0 = q[0]
        c = "#1f77b4" if c0 in ("pubfe","schpe","pvfe") else ("#2ca02c" if c0.startswith("pps") else ("#7f7f7f" if c0 == "prive" else "#d62728"))
        ax.scatter(q[1], q[2], s=70, color=c, zorder=3)
    ax.annotate(name, (d, s), xytext=(6, -13) if name == "memce" else (6, 5), textcoords="offset points", fontsize=9)
if False:
  for name, d, s, n in pts:
      c = "#1f77b4" if name in ("pubfe","schpe","pvfe") else ("#2ca02c" if name.startswith("pps") else ("#7f7f7f" if name == "prive" else "#d62728"))
      ax.scatter(d, s, s=70, color=c, zorder=3); ax.annotate(name, (d, s), xytext=(5, 4), textcoords="offset points", fontsize=9)
ax.set_xlabel("duplicate-claim time fraction (%)"); ax.set_ylabel("mission success (%) , 20 seeds"); ax.grid(alpha=.3); ax.set_xlim(-0.8, 22)
ax.set_title("Open D+L: team-consistent estimates succeed, private self-knowledge fails")
fig.tight_layout(); fig.savefig("/workspace/xinti-wm-fix-20261223/figs/consistency_vs_success.png", dpi=150)
for p in sorted(pts, key=lambda p: -p[2]): print("%-10s dup %5.2f%%  succ %3.0f%%  n=%d" % p)
