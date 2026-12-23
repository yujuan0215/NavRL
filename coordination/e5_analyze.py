"""Summarise E5 closed-loop runs (xinti 2026-12-23).

For every arm x condition: mission success, collisions split into the
allocation phase (some station still open, the allocator is in control) and
the return phase (all stations done, the shared runner flies everyone home),
stations completed, mission time of successful runs, allocator switches /
replans / waits.  Arms are compared with the baseline on the same seeds:
exact McNemar test on paired success and paired allocation-phase collisions.
"""

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path


def load(root):
    rows = []
    for f in glob.glob(f"{root}/*/*/seed*/traces/seed*.json"):
        cond, arm = Path(f).parts[-5], Path(f).parts[-4]
        j = json.load(open(f))
        o = j["outcome"]
        ts = j["station_completion_timestamps_s"]
        ts = [x for x in (ts.values() if isinstance(ts, dict) else ts) if x is not None]
        all_done = o["completed_stations"] == len(j["stations"])
        coll = bool(o["uav_to_uav_collision"])
        stats = [s for s in (j.get("allocator_stats") or []) if s]
        rows.append(dict(cond=cond, arm=arm, seed=o["seed"], success=bool(o["mission_success"]), collision=coll,
                         coll_alloc=coll and not all_done, coll_return=coll and all_done,
                         other_fail=(not o["mission_success"]) and not coll, stations=o["completed_stations"],
                         time=o["duration_s"], last_done=max(ts) if ts else None,
                         min_sep=o["minimum_inter_uav_separation_m"],
                         switches=sum(s.get("switches", 0) for s in stats),
                         replans=sum(s.get("replans", 0) for s in stats),
                         waits=sum(s.get("waits", 0) for s in stats)))
    return rows


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarise(rows, baseline="base"):
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["cond"])].append(r)
        by[(r["arm"], "all")].append(r)
    out = {}
    for (arm, cond), rs in sorted(by.items()):
        n = len(rs)
        succ = [r for r in rs if r["success"]]
        out[f"{arm}/{cond}"] = dict(
            episodes=n, success=sum(r["success"] for r in rs),
            collision_alloc_phase=sum(r["coll_alloc"] for r in rs), collision_return_phase=sum(r["coll_return"] for r in rs),
            other_failures=sum(r["other_fail"] for r in rs),
            mean_stations=round(sum(r["stations"] for r in rs) / n, 2),
            mean_time_success=round(sum(r["time"] for r in succ) / len(succ), 1) if succ else None,
            mean_switches=round(sum(r["switches"] for r in rs) / n, 1), mean_replans=round(sum(r["replans"] for r in rs) / n, 1),
            mean_waits=round(sum(r["waits"] for r in rs) / n, 1))
    paired = {}
    base = {(r["cond"], r["seed"]): r for r in rows if r["arm"] == baseline}
    for arm in sorted({r["arm"] for r in rows} - {baseline}):
        pairs = [(base[(r["cond"], r["seed"])], r) for r in rows if r["arm"] == arm and (r["cond"], r["seed"]) in base]
        if not pairs:
            continue
        for key in ("success", "coll_alloc"):
            b = sum(1 for x, y in pairs if x[key] and not y[key])
            c = sum(1 for x, y in pairs if y[key] and not x[key])
            paired[f"{arm}_vs_{baseline}/{key}"] = dict(pairs=len(pairs), only_baseline=b, only_arm=c, mcnemar_p=round(mcnemar(b, c), 4))
    return out, paired


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--baseline", default="base")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = [r for root in a.roots for r in load(root)]
    table, paired = summarise(rows, a.baseline)
    print(f"{'arm/cond':16s} {'n':>3s} {'succ':>5s} {'collA':>6s} {'collR':>6s} {'other':>6s} {'stations':>8s} {'t_succ':>7s} {'switch':>7s} {'replan':>7s} {'wait':>6s}")
    for k, v in table.items():
        print(f"{k:16s} {v['episodes']:3d} {v['success']:5d} {v['collision_alloc_phase']:6d} {v['collision_return_phase']:6d} "
              f"{v['other_failures']:6d} {v['mean_stations']:8.2f} {str(v['mean_time_success']):>7s} {v['mean_switches']:7.1f} "
              f"{v['mean_replans']:7.1f} {v['mean_waits']:6.1f}")
    for k, v in paired.items():
        print(k, v)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(table=table, paired=paired, rows=rows), indent=2))


if __name__ == "__main__":
    main()
