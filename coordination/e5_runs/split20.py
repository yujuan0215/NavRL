import glob, json, sys, collections
for root in sys.argv[1:]:
    S = collections.defaultdict(lambda: [0, 0, 0, 0])
    for f in glob.glob(root + "/*/*/seed*/traces/seed*.json"):
        arm = f.split("/")[-4]; o = json.load(open(f))["outcome"]; h = 2 if o["seed"] >= 30012 else 0
        S[arm][h] += bool(o["mission_success"]); S[arm][h + 1] += 1
    print(root, {a: f"train {v[0]}/{v[1]} held {v[2]}/{v[3]}" for a, v in sorted(S.items()) if v[1]})
