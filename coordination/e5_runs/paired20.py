import glob, json, sys, math, collections
root = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else "pubfe"
S = collections.defaultdict(dict); K = collections.defaultdict(collections.Counter)
for f in glob.glob(root + "/*/*/seed*/traces/seed*.json"):
    arm = f.split("/")[-4]; o = json.load(open(f))["outcome"]
    S[arm][o["seed"]] = bool(o["mission_success"])
    if not o["mission_success"]:
        K[arm]["coll" if o["uav_to_uav_collision"] else "timeout" if o["timeout"] else "other"] += 1
def mcn(b, c):
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)
for a in sorted(S):
    v = S[a]; line = f"{a:8s} {sum(v.values()):2d}/{len(v):2d} fails {dict(K[a])}"
    if a != ref and ref in S:
        common = set(v) & set(S[ref]); b = sum(S[ref][s] and not v[s] for s in common); c = sum(v[s] and not S[ref][s] for s in common)
        line += f"  vs {ref}: {b}-{c} p={mcn(b, c):.3f} (n={len(common)})"
    print(line)
