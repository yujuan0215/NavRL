"""Batch E table: free head vs head locked toward the goal on the drone-triggered corner scene (sh90_trig).

python summarize_e.py [results_shared90e.jsonl] [results_shared90e_nolook.jsonl]
Rule references (batch D, results_rules_trig.jsonl, return under the same crash penalty):
  crash 10: best non-looking rule 11.54 (react_mem), stop-and-look 12.98, oracle 17.50
  crash 20: best non-looking rule  9.55 (react_mem), stop-and-look 12.25, oracle 17.50
"""
import collections, json, math, statistics as st, sys

res = sys.argv[1] if len(sys.argv) > 1 else "results_shared90e.jsonl"
nol = sys.argv[2] if len(sys.argv) > 2 else "results_shared90e_nolook.jsonl"
K = ("success", "ret", "coll_dyn", "timeout", "t_goal", "look_side", "stop_frac", "speed_appr")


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


conds = ["sh90_trig_rc20", "sh90_trig_rc20_fix", "sh90_trig_rc20_pbrs1", "sh90_trig", "sh90_trig_fix"]
print("| cond | n | " + " | ".join(K) + " | no_look success | drop |")
print("|" + "---|" * (len(K) + 4))
for c in conds:
    if c not in g:
        continue
    s, sn = vals(g, c, "success"), vals(gn, c, "success")
    drop = f"{(st.mean(sn) - st.mean(s)) * 100:+.1f}" if s and sn else "—"
    print(f"| {c} | {len(g[c])} | " + " | ".join(ms(vals(g, c, k)) for k in K) + f" | {ms(sn)} | {drop} |")

print("\nWelch t (free head vs locked head / pbrs vs none):")
for a, b in [("sh90_trig_rc20", "sh90_trig_rc20_fix"), ("sh90_trig", "sh90_trig_fix"),
             ("sh90_trig_rc20_pbrs1", "sh90_trig_rc20"), ("sh90_trig_rc20_pbrs1", "sh90_trig_rc20_fix")]:
    if a in g and b in g:
        print(f"  {a} vs {b}: " + ", ".join(f"{k} t={welch(vals(g, a, k), vals(g, b, k)):.2f}"
                                            for k in ("success", "ret", "look_side", "stop_frac")))
