"""2 x 2 x 3 tables for the shared-warehouse runs.  python summarize_shared.py results_shared.jsonl [prefix]"""
import collections, json, math, statistics as st, sys

path = sys.argv[1] if len(sys.argv) > 1 else "results_shared.jsonl"
rows = [json.loads(l) for l in open(path)]
g = collections.defaultdict(list)
for r in rows:
    g[r["cond"]].append(r)
pre = "sh90" if any(k.startswith("sh90") for k in g) else "sh"
K = ["success", "coll_dyn", "timeout", "t_goal", "danger_surprise", "coll_unseen",
     "look_side", "lateral", "stop_frac", "speed_appr", "yaw_rate"]


def ms(c, k):
    v = [r[k] for r in g.get(c, []) if r[k] == r[k]]
    if not v:
        return "—"
    return f"{st.mean(v):.3f}±{st.stdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def welch(a, b, k):
    x = [r[k] for r in g.get(a, []) if r[k] == r[k]]; y = [r[k] for r in g.get(b, []) if r[k] == r[k]]
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    se = math.sqrt(st.variance(x) / len(x) + st.variance(y) / len(y))
    return (st.mean(x) - st.mean(y)) / se if se > 0 else float("nan")


conds = [f"{pre}_{s}{p}" for s in ("base", "corner", "transp", "heavy") for p in ("", "_peek")] + \
        [f"{pre}_base_fix", f"{pre}_corner_fix"]
print("| cond | n | " + " | ".join(K) + " |")
print("|" + "---|" * (len(K) + 2))
for c in conds:
    if c in g:
        print(f"| {c} | {len(g[c])} | " + " | ".join(ms(c, k) for k in K) + " |")
print("\nscene effect (vs base) and reward effect (peek vs none), Welch t:")
for s in ("corner", "transp", "heavy"):
    for p in ("", "_peek"):
        a, b = f"{pre}_{s}{p}", f"{pre}_base{p}"
        print(f"  {a} vs {b}: " + ", ".join(f"{k} t={welch(a, b, k):.2f}" for k in ("success", "look_side", "stop_frac", "lateral")))
for s in ("base", "corner", "transp", "heavy"):
    a, b = f"{pre}_{s}_peek", f"{pre}_{s}"
    print(f"  {a} vs {b}: " + ", ".join(f"{k} t={welch(a, b, k):.2f}" for k in ("success", "look_side", "stop_frac", "danger_surprise")))
for s in ("base", "corner"):
    a, b = f"{pre}_{s}", f"{pre}_{s}_fix"
    print(f"  {a} vs {b}: " + ", ".join(f"{k} t={welch(a, b, k):.2f}" for k in ("success", "coll_dyn", "danger_surprise", "coll_unseen")))
for p in ("", "_peek"):
    c = f"{pre}_transp{p}"
    if c in g:
        tr = [r["look_side_transp"] for r in g[c]]; op = [r["look_side_opaque"] for r in g[c]]
        d = [a - b for a, b in zip(op, tr)]
        print(f"  {c}: look_side opaque {st.mean(op):.3f} vs transparent {st.mean(tr):.3f}  (per-seed diff {[round(x, 3) for x in d]})")
