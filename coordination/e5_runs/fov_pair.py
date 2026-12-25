import glob, json, math, collections
def load(root):
    S = collections.defaultdict(dict)
    for f in glob.glob(root + "/*/*/seed*/traces/seed*.json"):
        arm = f.split("/")[-4]; o = json.load(open(f))["outcome"]; S[arm][o["seed"]] = bool(o["mission_success"])
    return S
def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
A = load("/workspace/xinti-wm-fix-20261223/e5/cmp20b"); B = load("/workspace/xinti-wm-fix-20261223/e5/e1_360")
for a in sorted(B):
    if a not in A: continue
    cm = set(A[a]) & set(B[a]); b = sum(A[a][s] and not B[a][s] for s in cm); c = sum(B[a][s] and not A[a][s] for s in cm)
    print(f"{a:7s} 160:{sum(A[a][s] for s in cm):2d} 360:{sum(B[a][s] for s in cm):2d} (n={len(cm)}) 160-only {b} 360-only {c} p={mcn(b,c):.3f}")
