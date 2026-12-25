import glob, json
W="/workspace/xinti-wm-fix-20261223/e5"
P={json.load(open(f))["outcome"]["seed"]:json.load(open(f))["outcome"]["mission_success"] for f in glob.glob(W+"/cmp20b/D+L/pubfe/seed*/traces/seed*.json")}
for f in sorted(glob.glob(W+"/abl20/D+L/pvfe/seed*/traces/seed*.json")):
    j=json.load(open(f)); o=j["outcome"]; v=[st.get("veto_count",-1) for st in j["allocator_stats"]]
    print(o["seed"], "pvfe", int(o["mission_success"]), "pubfe", int(P[o["seed"]]), "veto", v, "coll" if o["uav_to_uav_collision"] else ("timeout" if o["timeout"] else ""))
