"""Batch 3D-A table (same metrics as the 2D runs) + free head vs locked head tests + 2D / rule references.

python summarize_3d.py [results_3d.jsonl] [results_3d_nolook.jsonl]
"""
import collections, json, math, statistics as st, sys

res = sys.argv[1] if len(sys.argv) > 1 else "results_3d.jsonl"
nol = sys.argv[2] if len(sys.argv) > 2 else "results_3d_nolook.jsonl"
K = ("success", "ret", "coll_dyn", "coll_stat", "timeout", "t_goal", "look_side", "stop_frac", "speed_appr")
REF_2D = {"s3_lane_base": "2D sh90_base 88.4% / ret 14.0", "s3_lane_base_fix": "2D sh90_base_fix 88.2% / 13.8",
          "s3_lane_trig": "2D sh90_trig 95.1% / 15.9", "s3_lane_trig_fix": "2D sh90_trig_fix 85.8% / 12.7"}


def load(path):
    g = collections.defaultdict(list)
    try:
        for line in open(path):
            r = json.loads(line)
            g[r["cond"]].append(r)
    except FileNotFoundError:
        pass
    return g


g, gn = load(res), load(nol)


def vals(grp, c, k):
    return [r[k] for r in grp.get(c, []) if r.get(k) is not None and r[k] == r[k]]


def ms(v):
    if not v:
        return "—"
    return f"{st.mean(v):.3f}±{st.stdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def welch(x, y):
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    se = math.sqrt(st.variance(x) / len(x) + st.variance(y) / len(y))
    return (st.mean(x) - st.mean(y)) / se if se > 0 else float("nan")


conds = [c for s in ("static", "lane_base", "lane_trig", "cross", "canon") for c in (f"s3_{s}", f"s3_{s}_fix")]
print("| cond | n | " + " | ".join(K) + " | no_look success | drop | 2D reference |")
print("|" + "---|" * (len(K) + 5))
for c in conds:
    if c not in g:
        continue
    s, sn = vals(g, c, "success"), vals(gn, c, "success")
    drop = f"{(st.mean(sn) - st.mean(s)) * 100:+.1f}" if s and sn else "—"
    print(f"| {c} | {len(g[c])} | " + " | ".join(ms(vals(g, c, k)) for k in K) +
          f" | {ms(sn)} | {drop} | {REF_2D.get(c, '')} |")

print("\nWelch t, free head vs locked head:")
for s in ("lane_base", "lane_trig", "cross", "canon"):
    a, b = f"s3_{s}", f"s3_{s}_fix"
    if a in g and b in g:
        print(f"  {a} vs {b}: " + ", ".join(f"{k} t={welch(vals(g, a, k), vals(g, b, k)):.2f}"
                                            for k in ("success", "ret", "look_side", "stop_frac", "t_goal")))
print("\nPer-seed success:")
for c in conds:
    if c in g:
        print(f"  {c}: {[round(x, 3) for x in vals(g, c, 'success')]}")
