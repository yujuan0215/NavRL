"""Summarize isaac_runs/eval_* and smoke_* (RQ1 adapter on the shared warehouse_single mission).

  python summarize_isaac.py [isaac_runs dir]  ->  prints markdown tables, writes summary_isaac.json
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / 'isaac_runs'


def outcome(r):
    if r['static_obstacle_collision']:
        return 'shelf'
    if r['scripted_dynamic_obstacle_collision']:
        return 'mover'
    if r['out_of_bounds']:
        return 'oob'
    if r['mission_success']:
        return 'success'
    if r['timeout']:
        return 'timeout'
    return 'incomplete'


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def fmt(x, n=2):
    return '—' if x is None else f'{x:.{n}f}'


def summarize(run):
    eps = json.loads((run / 'episodes.json').read_text())
    prov = json.loads((run / 'rq1_run.json').read_text())
    outs = [outcome(r) for r in eps]
    succ = [r for r, o in zip(eps, outs) if o == 'success']
    alt = [r['altitude'] for r in eps]
    s = dict(
        run=run.name, config=prov['config'], cond=eps[0]['adapter']['cond'], n=len(eps),
        success=outs.count('success'), shelf=outs.count('shelf'), mover=outs.count('mover'), oob=outs.count('oob'),
        timeout=outs.count('timeout'),
        arrival_s=mean([r['duration_s'] for r in succ]), path_m=mean([r['path_length_by_uav_m'][0] for r in succ]),
        min_static=min(r['minimum_static_clearance_m'] for r in eps),
        min_dynamic=min(r['minimum_dynamic_clearance_m'] for r in eps),
        mean_min_static=mean([r['minimum_static_clearance_m'] for r in eps]),
        mean_min_dynamic=mean([r['minimum_dynamic_clearance_m'] for r in eps]),
        z_mid=mean([a['mean_mid'] for a in alt]), z_max=max(a['max'] for a in alt),
        band_frac=mean([a['frac_mid_in_collision_band'] for a in alt]),
        dz_near=mean([a['median_abs_dz_mover_within_1m'] for a in alt]),
        near_ticks=sum(a['ticks_mover_within_1m'] for a in alt),
        yaw_max=max(r['max_abs_yaw_rad'] for r in eps),
        goal_mismatch_frac=sum(r['adapter']['goal_mismatch_ticks'] for r in eps) / sum(r['steps'] for r in eps),
        decision_hz=sum(r['adapter']['decisions'] for r in eps) / sum(r['steps'] / 62 for r in eps),
        gaps=sorted({g for r in eps for g in r['adapter']['decision_gap_ticks']}),
        obs_range=[min(r['adapter']['obs_min'] for r in eps), max(r['adapter']['obs_max'] for r in eps)],
        per_seed=[f"{r['seed']}:{o}@{r['duration_s']:.1f}s,x={r['final_position'][0]:.1f},z={r['final_position'][2]:.2f}"
                  for r, o in zip(eps, outs)],
        failure_x=[r['final_position'][0] for r, o in zip(eps, outs) if o != 'success'],
    )
    return s


def main():
    runs = sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / 'episodes.json').exists()
                  and p.name.startswith(('eval_', 'smoke_')))
    rows = [summarize(p) for p in runs]
    print('| run | n | success | shelf | mover | OOB | timeout | arrival s | path m | min static clr (mean / min) m | min dyn clr (mean / min) m | z mid | z max | frac mid in band | |dz| mover<1 m |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for s in rows:
        print(f"| {s['run']} | {s['n']} | {s['success']} | {s['shelf']} | {s['mover']} | {s['oob']} | {s['timeout']} | "
              f"{fmt(s['arrival_s'])} | {fmt(s['path_m'])} | {fmt(s['mean_min_static'])} / {fmt(s['min_static'])} | "
              f"{fmt(s['mean_min_dynamic'])} / {fmt(s['min_dynamic'])} | {fmt(s['z_mid'])} | {fmt(s['z_max'])} | "
              f"{fmt(s['band_frac'])} | {fmt(s['dz_near'])} |")
    print()
    for s in rows:
        print(f"{s['run']}: decision {s['decision_hz']:.2f} Hz gaps {s['gaps']}, obs range {fmt(s['obs_range'][0])}..{fmt(s['obs_range'][1])}, "
              f"yaw max {s['yaw_max']:.3f} rad, runner goal != S01 on {100 * s['goal_mismatch_frac']:.0f}% of ticks")
        print('   ' + ' '.join(s['per_seed']))
    (ROOT / 'summary_isaac.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
