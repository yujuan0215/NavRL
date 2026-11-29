"""Aggregate results.jsonl over seeds -> markdown tables + figures."""
import json, sys, collections, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "results.jsonl")]
ORDER = ["oracle_ff", "oracle_gru_sort", "mask_ff", "mask_gru", "mask_gru_peek", "mask_gru_ro", "null360_gru", "null360_gru@fov90"]
KEYS = ["success", "coll_dyn", "coll_stat", "timeout", "t_goal", "vis_rel", "gaze_hidden",
        "aim_hidden", "hidden_run", "head_dev", "side_corner", "slow_corner", "yaw_rate", "peek_gain", "peek_corner"]

def agg(sel):
    g = collections.defaultdict(list)
    for r in sel:
        g[r["cond"]].append(r)
    out = {}
    for c, rs in g.items():
        out[c] = {k: (sum(r[k] for r in rs) / len(rs),
                      (sum((r[k] - sum(x[k] for x in rs) / len(rs)) ** 2 for r in rs) / max(len(rs) - 1, 1)) ** .5,
                      len(rs)) for k in KEYS}
    return out

final = [r for r in rows if "it" not in r]
lines = []
for w in sorted({r["wind"] for r in final}):
    A = agg([r for r in final if r["wind"] == w])
    lines.append(f"\n### wind std = {w} m/s^2  (mean ± sd over seeds)\n")
    lines.append("| cond | " + " | ".join(KEYS) + " |")
    lines.append("|---" * (len(KEYS) + 1) + "|")
    for c in ORDER:
        if c in A:
            lines.append(f"| {c} | " + " | ".join(f"{A[c][k][0]:.3f}±{A[c][k][1]:.3f}" for k in KEYS) + " |")
md = "\n".join(lines)
print(md)
open("summary.md", "w").write(md + "\n")

# fig 1: success & gaze at wind 0 ; fig 2: success vs wind ; fig 3: emergence over training
A0 = agg([r for r in final if r["wind"] == 0.0])
cs = [c for c in ORDER if c in A0]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, (k, lab) in enumerate([("success", "success rate"), ("gaze_hidden", "gaze error to hidden threat (deg)"),
                              ("peek_gain", "uncertain area cleared per step")]):
    ax[i].bar(range(len(cs)), [A0[c][k][0] for c in cs], yerr=[A0[c][k][1] for c in cs], color="#2a7f7f")
    ax[i].set_xticks(range(len(cs))); ax[i].set_xticklabels(cs, rotation=30, ha="right"); ax[i].set_title(lab)
ax[1].axhline(90, ls="--", c="gray")
plt.tight_layout(); plt.savefig("fig_rq1_main.png", dpi=150)

fig, ax = plt.subplots(figsize=(5, 4))
for c in ORDER[:7]:
    ws = sorted({r["wind"] for r in final if r["cond"] == c})
    if ws:
        ax.plot(ws, [agg([r for r in final if r["wind"] == w])[c]["success"][0] for w in ws], "o-", label=c)
ax.set_xlabel("wind std (m/s^2)"); ax.set_ylabel("success"); ax.legend(); plt.tight_layout()
plt.savefig("fig_wind.png", dpi=150)

ck = [r for r in rows if "it" in r]
if ck:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for c in ORDER[:7]:
        its = sorted({r["it"] for r in ck if r["cond"] == c})
        if not its: continue
        m = lambda k: [sum(r[k] for r in ck if r["cond"] == c and r["it"] == i) /
                       len([r for r in ck if r["cond"] == c and r["it"] == i]) for i in its]
        ax[0].plot(its, m("success"), "o-", label=c); ax[1].plot(its, m("peek_gain"), "o-", label=c)
    ax[0].set_title("success over training"); ax[1].set_title("peek gain over training")
    ax[0].legend(); plt.tight_layout(); plt.savefig("fig_emergence.png", dpi=150)
