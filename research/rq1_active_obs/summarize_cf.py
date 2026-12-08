"""Paired counterfactual table: success with normal sensing vs with a counterfactual (no_side / no_look).

python summarize_cf.py BASE.jsonl CF.jsonl [label]
Rows are paired by checkpoint (same 2048 episodes). Drop = counterfactual - normal, in success points.
e.g. python summarize_cf.py results_shared.jsonl results_shared_noside.jsonl no_side
"""
import collections, json, statistics as st, sys

base_path, cf_path = sys.argv[1], sys.argv[2]
label = sys.argv[3] if len(sys.argv) > 3 else "cf"


def by_ckpt(path):
    d = {}
    for line in open(path):
        r = json.loads(line)
        d[r["ckpt"].replace("\\", "/")] = r
    return d


base, cf = by_ckpt(base_path), by_ckpt(cf_path)
g = collections.defaultdict(list)
for ck, r in cf.items():
    if ck in base:
        g[r["cond"]].append((base[ck]["success"], r["success"], base[ck].get("lateral", float("nan"))))

print(f"| cond | n | normal success | {label} success | drop (points) | per-seed drop | seeds that drop | lateral |y| |")
print("|---|---|---|---|---|---|---|---|")
for c in sorted(g):
    v = g[c]
    d = [(b2 - b1) * 100 for b1, b2, _ in v]
    sd = f"±{st.stdev(d):.1f}" if len(d) > 1 else ""
    print(f"| {c} | {len(v)} | {st.mean(b for b, _, _ in v):.3f} | {st.mean(x for _, x, _ in v):.3f} | "
          f"{st.mean(d):+.1f}{sd} | {', '.join(f'{x:+.1f}' for x in d)} | {sum(x < -1.0 for x in d)}/{len(d)} | "
          f"{st.mean(l for _, _, l in v):.2f} |")
missing = sorted(set(cf) - set(base))
if missing:
    print(f"\n{len(missing)} counterfactual rows have no matching normal row (e.g. {missing[0]})")
