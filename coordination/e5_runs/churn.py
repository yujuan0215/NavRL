import glob, json, numpy as np
W = "/workspace/xinti-wm-fix-20261223/e5/all40/D+L"
for a in ["pubfe","schpe","ppsf","prive","schede","filte","pspe"]:
    sw = []; tk = []; rp = []; ok = []
    for f in glob.glob(f"{W}/{a}/seed*/traces/seed*.json"):
        j = json.load(open(f)); st = j["allocator_stats"]
        dur = j["outcome"]["steps"] * j.get("dt_s", 0.016) / 60
        sw.append(sum(s.get("switches", 0) for s in st) / max(dur, 1e-3))
        tk.append(sum(s.get("takeovers", 0) for s in st) / max(dur, 1e-3))
        rp.append(sum(s.get("replans", 0) for s in st) / max(dur, 1e-3))
        ok.append(j["outcome"]["mission_success"])
    sw, tk, rp, ok = map(np.array, (sw, tk, rp, ok))
    print(f"{a:7s} switches/min {sw.mean():5.2f}  takeovers/min {tk.mean():5.2f}  replans/min {rp.mean():5.2f}  | switches/min in failures {sw[~ok].mean() if (~ok).any() else np.nan:5.2f} successes {sw[ok].mean():5.2f}")
