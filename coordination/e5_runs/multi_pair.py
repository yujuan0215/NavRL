import glob, json, math, collections, sys
# usage: multi_pair.py REF root1 root2 ...   (arms merged; later roots win on name clash)
ref = sys.argv[1]; S = collections.defaultdict(dict); K = collections.defaultdict(collections.Counter)
for root in sys.argv[2:]:
    for f in glob.glob(root + "/*/*/seed*/traces/seed*.json"):
        arm = f.split("/")[-4]; o = json.load(open(f))["outcome"]; S[arm][o["seed"]] = bool(o["mission_success"])
        if not o["mission_success"]: K[arm]["coll" if o["uav_to_uav_collision"] else "timeout" if o["timeout"] else "other"] += 1
def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
for a in sorted(S, key=lambda a: -sum(S[a].values())):
    v = S[a]; line = f"{a:8s} {sum(v.values()):2d}/{len(v):2d} {dict(K[a])}"
    for r in ref.split(","):
        if a != r and r in S:
            cm = set(v) & set(S[r]); b = sum(S[r][s] and not v[s] for s in cm); c = sum(v[s] and not S[r][s] for s in cm)
            line += f" | vs {r} {b}-{c} p={mcn(b,c):.3f} n={len(cm)}"
    print(line)
