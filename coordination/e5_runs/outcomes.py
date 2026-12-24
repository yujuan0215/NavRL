import json, glob, collections, sys
root = sys.argv[1]
rows = collections.defaultdict(list)
fails = collections.defaultdict(list)
for f in glob.glob(root + "/raw/*/*/*/seed*/traces/*.json"):
    parts = f.split("/raw/")[1].split("/")
    cond, split, strat = parts[0], parts[1], parts[2]
    o = json.load(open(f))["outcome"]
    rows[(strat, cond)].append(o["mission_success"])
    if not o["mission_success"]:
        kind = "collision" if o["uav_to_uav_collision"] else ("timeout" if o["timeout"] else ("oob" if o["out_of_bounds"] else ("static" if o["static_obstacle_collision"] else "other")))
        fails[(strat, cond)].append((o["seed"], kind, round(o["duration_s"], 1), o["completed_stations"]))
for k in sorted(rows):
    v = rows[k]
    print(f"{k[0]:48s} {k[1]:4s} success {sum(v):2d}/{len(v):2d}  fails {collections.Counter(x[1] for x in fails[k])}  {[(s,d,c) for s,_,d,c in fails[k]][:6]}")
