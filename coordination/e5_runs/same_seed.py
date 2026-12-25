import glob, json, numpy as np
W="/workspace/xinti-wm-fix-20261223/e5"
R={"filte":"cmp20b","meme":"cmp20b","pspe":"abl20","schede":"cmp20b","schpe":"abl20","pubfe":"cmp20b"}
D={}
for a,r in R.items():
    D[a]={}
    for f in glob.glob(f"{W}/{r}/D+L/{a}/seed*/traces/seed*.json"):
        o=json.load(open(f))["outcome"]; z=np.load(f[:-5]+".npz")
        D[a][o["seed"]]=(o["mission_success"], len(z["selection"]), int(z["completed"][-1].sum()))
for s in sorted(D["filte"]):
    print(s, " ".join(f"{a}:{int(D[a][s][0])}/{D[a][s][1]}" for a in R))
