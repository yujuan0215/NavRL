"""Tables from isaac_train/runs/: throughput benchmarks and training curves.

  ~/miniforge3/bin/python summarize_s1.py bench bench_n128 bench_n256 bench_n512
  ~/miniforge3/bin/python summarize_s1.py curve RUN [--every 10]      (RUN = runs/<name>/<cond>_s<seed>)
  ~/miniforge3/bin/python summarize_s1.py report NAME [NAME ...]      (NAME = s1_{yaw|fix}_{h}[_variant]_s<seed>; or 'all')
  ~/miniforge3/bin/python summarize_s1.py training NAME [NAME ...]    (start-x distribution, timeout rate over training)
  ~/miniforge3/bin/python summarize_s1.py traj NAME [NAME ...]        (junctions: wait in front, or time the crossing)
  ~/miniforge3/bin/python summarize_s1.py ceiling EVAL_RUN            (ceiling exits; eval run made with --tick-diag)
  ~/miniforge3/bin/python summarize_s1.py altcmp BASE_EVAL BASE_SHARED ALT_EVAL ALT_SHARED   (altitude filter off / on)
  ~/miniforge3/bin/python summarize_s1.py altall all                  (zoff_/zon_ runs of after_s1.sh, every model)
  ~/miniforge3/bin/python summarize_s1.py stress NAME [NAME ...]      (stress_<k>_NAME runs of run_718.sh, box speed x k)
  ~/miniforge3/bin/python summarize_s1.py slit NAME [NAME ...]        (h100: episodes over a box through the top slit)
  ~/miniforge3/bin/python summarize_s1.py oobcurve NAME [NAME ...]    (ceiling / floor / wall exits per 100 training it)
  ~/miniforge3/bin/python summarize_s1.py evaltable EVAL_DIR [...]    (7.20 per-evaluation row + mean over seeds _s<d>)
  ~/miniforge3/bin/python summarize_s1.py boxhits EVAL_DIR [...]      (box collisions: box, place, visibility, motion)
  ~/miniforge3/bin/python summarize_s1.py logstd RUN [RUN ...]        (action std per 100 iterations from checkpoints)
"""
import argparse
import csv
import json
import os
from pathlib import Path

RUNS = Path(os.environ.get('RQ1_RUNS', Path(__file__).resolve().parent / 'runs'))   # RQ1_RUNS=runs_best for 7.17


def gpu_peak(path):
    if not path.exists():
        return None, None
    rows = [r for r in csv.reader(open(path)) if len(r) >= 2]
    mem = [float(r[1]) for r in rows]
    return (max(mem) if mem else None), (min(mem) if mem else None)


def bench(names):
    print('| N | env-only decisions/s | training decisions/s | s / iteration | 400 iterations (h) | GPU mem peak (MiB, whole GPU) | torch peak reserved (GB) |')
    print('|---|---|---|---|---|---|---|')
    for name in names:
        b = json.loads((RUNS / name / 'bench.json').read_text())
        peak, low = gpu_peak(RUNS / name / 'gpu_mem.csv')
        print(f"| {b['num_envs']} | {b['env_only_decisions_per_s']:.0f} | {b['train_decisions_per_s']:.0f} | "
              f"{b['train_sec_per_iter']:.2f} | {b['est_run_hours_400_iters']:.2f} | {peak:.0f} | "
              f"{b['torch_max_reserved_gb']:.2f} |")


def curve(run, every):
    run = Path(run)
    if not run.is_absolute():
        run = RUNS / run
    log = [json.loads(line) for line in open(run / 'log.jsonl')]
    env = {r['it']: r for r in map(json.loads, open(run / 'env_log.jsonl'))}
    f = lambda v, d=2: '—' if v is None else f'{v:.{d}f}'
    print('| it | wall min | episodes | succ | coll shelf | coll box | out of bounds | timeout | arrival s | mid z | max z | mid frac above box | mean abs yaw | w_scale |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    its = sorted(env)
    pick = [i for i in its if i % every == every - 1 or i == its[-1]]
    for i in pick:
        win = [env[j] for j in range(max(0, i - every + 1), i + 1) if j in env]
        n = sum(r['episodes'] for r in win)
        w = lambda k: (sum((r[k] or 0) * r['episodes'] for r in win if r[k] is not None) /
                       max(sum(r['episodes'] for r in win if r[k] is not None), 1))
        print(f"| {i} | {env[i]['wall'] / 60:.0f} | {n} | {f(w('succ'), 3)} | {f(w('coll_shelf'), 3)} | "
              f"{f(w('coll_box'), 3)} | {f(w('oob'), 3)} | {f(w('timeout'), 3)} | {f(w('arrival_s'), 1)} | "
              f"{f(w('mid_z'))} | {f(w('max_z'))} | {f(w('frac_mid_above_box'), 3)} | {f(w('mean_abs_yaw'))} | "
              f"{env[i]['w_scale']:.2f} |")
    print(f"\ntrain.py log: {len(log)} iterations, last: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                                                         for k, v in log[-1].items()}))


def runner_oob_kind(e):
    """Shared-runner out-of-bounds kind from the final position (runs before run_s1_shared.oob_kind used a strict
    z > 2.2 on the rounded last position and labelled ceiling exits at exactly 2.2 as side)."""
    if not e['out_of_bounds']:
        return None
    z = e['final_position'][2]
    return 'ceiling' if z >= 2.2 - 0.005 else 'floor' if z <= 0.35 + 0.005 else 'side'


def inner(name):
    """The training directory of run NAME: NAME/NAME, or its only subdirectory with an env_log.jsonl."""
    d = RUNS / name / name
    if d.exists():
        return d
    subs = [q.parent for q in (RUNS / name).glob('*/env_log.jsonl')]
    assert len(subs) == 1, (name, subs)
    return subs[0]


def learned_iteration(env_log, window=10, level=0.5):
    """First iteration whose trailing `window`-iteration (episode-weighted) training success is >= level."""
    rows = [json.loads(line) for line in open(env_log)]
    for i in range(len(rows)):
        win = [r for r in rows[max(0, i - window + 1):i + 1] if r['succ'] is not None]
        n = sum(r['episodes'] for r in win)
        if i >= window - 1 and n and sum(r['succ'] * r['episodes'] for r in win) / n >= level:
            return rows[i]['it']
    return None


RETREAT_M, RETREAT_BEFORE_X = 1.0, -2.0


def retreats(name, set_='heldout', cond='normal', eval_dir=None):
    """Hesitate-and-back-off episodes: before first reaching x = -2, the drone moved back toward the base (-x) by more
    than 1 m from the furthest x it had reached (per-decision trajectory of the eval run)."""
    import torch
    d = RUNS / (eval_dir or f'{name}_eval')
    t = torch.load(d / 'trajectories.pt', weights_only=False)
    tr = t['traj']
    eps = json.loads((d / 'episodes.json').read_text())
    n = k = 0
    for r in eps:
        if r['set'] != set_ or r['cond'] != cond:
            continue
        n += 1
        act = tr[:, r['env'], 6] > 0
        x = tr[:int(act.sum()), r['env'], 0]
        reach = (x >= RETREAT_BEFORE_X).nonzero()
        x = x[:int(reach[0, 0])] if len(reach) else x
        if len(x) and float((x.cummax(0).values - x).max()) > RETREAT_M:
            k += 1
    return k, n


def run_report(name):
    """One row per run: shared runner (12 seeds), held-out 200 (normal + no_look), height, heading, junctions."""
    ev = json.loads((RUNS / f'{name}_eval' / 'summary.json').read_text())
    early = json.loads((RUNS / name / 'rq1_train.json').read_text()).get('early_stop')
    sh = json.loads((RUNS / f'{name}_shared' / 'summary.json').read_text())
    sh_eps = json.loads((RUNS / f'{name}_shared' / 'episodes.json').read_text())
    run = inner(name)
    li = learned_iteration(run / 'env_log.jsonl')
    env = [json.loads(line) for line in open(run / 'env_log.jsonl')]
    tail = [r for r in env[-50:] if r['succ'] is not None]
    tail_succ = sum(r['succ'] * r['episodes'] for r in tail) / max(sum(r['episodes'] for r in tail), 1)
    kinds = [runner_oob_kind(e) for e in sh_eps if e['out_of_bounds']]
    arr = [e['duration_s'] for e in sh_eps if e['mission_success']]
    h, nl = ev['heldout/normal'], ev['heldout/no_look']
    j = h.get('junction') or dict(approaches=0, frac_look_20deg=None, frac_looks_toward_box_side=None)
    return dict(
        name=name, iters=len(env), learned_it=li, hovering=li is None, early_stop=early, train_succ_last50=tail_succ,
        shared_succ=sh['mission_success_rate'], shared_n=len(sh_eps),
        shared_static=sh['static_obstacle_collision_rate'], shared_box=sh['scripted_dynamic_obstacle_collision_rate'],
        shared_oob=sh['out_of_bounds_rate'], shared_oob_ceiling=kinds.count('ceiling'),
        shared_oob_floor=kinds.count('floor'), shared_timeout=sh['timeout_rate'],
        shared_arrival_s=sum(arr) / len(arr) if arr else None,
        ho_succ=h['success'], ho_shelf=h['shelf'], ho_box=h['box'], ho_oob_ceiling=h['oob_ceiling'],
        ho_oob_floor=h['oob_floor'], ho_oob_side=h['oob_side'], ho_timeout=h['timeout'],
        ho_nolook_succ=nl['success'], shared_nolook_succ=ev['shared/no_look']['success'],
        arrival_s=h['arrival_s'], mid_z=h['mid_z'], frac_above=h['frac_mid_above_box'],
        frac_below=h['frac_mid_below_box'], max_z=h['max_z'], mean_abs_yaw=h['mean_abs_yaw'],
        junction_approaches=j['approaches'], junction_look20=j['frac_look_20deg'],
        junction_toward_box=j['frac_looks_toward_box_side'], shelves=ev['shelves'], retreat=retreats(name))


def expand(names):
    if names == ['all']:
        return sorted(p.name[:-len('_shared')] for p in RUNS.glob('s1_*_shared') if (p / 'summary.json').exists())
    return names


def training(names):
    """Training-side: start-x distribution of the drawn episodes, timeout rate per 100 iterations, early stop."""
    print('| run | variant | starts drawn | start x histogram [-6.5,-4.2,-1.9,0.4,2.7,5.0] (%) | at base (%) | '
          'timeout rate by iterations 0-99, 100-199, ... (%) | success rate, same windows (%) | early stop |')
    print('|---|---|---|---|---|---|---|---|')
    for name in expand(names):
        run = inner(name)
        env = [json.loads(line) for line in open(run / 'env_log.jsonl')]
        meta = json.loads((RUNS / name / 'rq1_train.json').read_text())
        hist = [0] * 5
        drawn = base = 0
        for r in env:
            if r.get('start_x_hist') is None:
                continue
            hist = [a + b for a, b in zip(hist, r['start_x_hist'])]
            drawn += r['start_drawn']
            base += (r['start_at_base'] or 0) * r['start_drawn']
        win = lambda k: [round(100 * sum((r[k] or 0) * r['episodes'] for r in env[i:i + 100]) /
                               max(sum(r['episodes'] for r in env[i:i + 100]), 1)) for i in range(0, len(env), 100)]
        es = meta.get('early_stop')
        print(f"| {name} | {meta.get('train', 'base')} | {drawn or '—'} | "
              f"{' / '.join(f'{100 * h / drawn:.0f}' for h in hist) if drawn else 'all at B01'} | "
              f"{f'{100 * base / drawn:.0f}' if drawn else '100'} | {' / '.join(map(str, win('timeout')))} | "
              f"{' / '.join(map(str, win('succ')))} | {'it %d (hovering)' % es['at_iteration'] if es else '—'} |")


CROSS = ((-2.0, 4, 'x=-2 (box 0)'), (2.0, 5, 'x=+2 (box 1)'))    # cross-aisle centre, traj column of its sweeping box
CROSS_HALF, APPROACH_M, SLOW, WAIT_DEC = 0.8, 1.5, 0.25, 5


def traj(names):
    """Per held-out (normal) episode, at each cross-aisle (x = -2, +2; open between shelf ends +-0.8 m): did the drone
    reach it, wait in front of it (>= 5 decisions = 0.48 s below 0.25 m/s within 1.5 m before its near edge), enter
    it, cross it; at entry: |y gap| to the box sweeping that cross-aisle and whether that box was moving away."""
    import torch
    for name in expand(names):
        t = torch.load(RUNS / f'{name}_eval' / 'trajectories.pt', weights_only=False)
        tr, cols = t['traj'], t['columns']
        eps = {r['env']: r for r in json.loads((RUNS / f'{name}_eval' / 'episodes.json').read_text())}
        dt = 6 / 62
        rows = [e for e, r in eps.items() if r['set'] == 'heldout' and r['cond'] == 'normal']
        print(f'\n{name}: {len(rows)} held-out episodes (normal)')
        route = {'main |y|<0.8': 0, 'side y>1.8': 0, 'side y<-1.8': 0, 'other': 0, 'never at x=-2': 0}
        for e in rows:
            x, y = tr[:, e, 0], tr[:, e, 1]
            act = tr[:, e, 6] > 0
            k = ((x >= -2.0) & act).nonzero()
            if len(k) == 0:
                route['never at x=-2'] += 1
                continue
            yy = float(y[k[0, 0]])
            route['main |y|<0.8' if abs(yy) < .8 else 'side y>1.8' if yy > 1.8 else 'side y<-1.8' if yy < -1.8 else 'other'] += 1
        print('route at x=-2:', route)
        print('| cross-aisle | reached approach | waited in front | mean wait s | never entered | entered | '
              'entered, backed out (ends before it) | crossed | mean abs y gap to sweeping box at entry (m) | '
              'box moving away at entry |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for cx, bcol, label in CROSS:
            edge = cx - CROSS_HALF
            n_app = n_wait = n_park = n_in = n_cross = n_back = 0
            waits, gaps, away = [], [], []
            for e in rows:
                x, y, act = tr[:, e, 0], tr[:, e, 1], tr[:, e, 6] > 0
                T = int(act.sum())
                x, y, by = x[:T], y[:T], tr[:T, e, bcol]
                inwin = (x >= edge - APPROACH_M) & (x < edge)
                if not inwin.any():
                    continue
                n_app += 1
                ent = (x >= edge).nonzero()
                k_in = int(ent[0, 0]) if len(ent) else T
                sp = torch.zeros(T)
                sp[1:] = ((x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2).sqrt() / dt
                slow = (inwin & (sp < SLOW))[:k_in].int().tolist()
                run = best = 0
                for v in slow:
                    run = run + 1 if v else 0
                    best = max(best, run)
                if best >= WAIT_DEC:
                    n_wait += 1
                    waits.append(best * dt)
                if not len(ent):
                    n_park += 1
                    continue
                n_in += 1
                if (x >= cx + CROSS_HALF).any():
                    n_cross += 1
                elif float(x[-1]) < edge:
                    n_back += 1
                gap = float(by[k_in] - y[k_in])
                vb = float(by[k_in] - by[max(k_in - 1, 0)])
                gaps.append(abs(gap))
                away.append((gap > 0) == (vb > 0) if vb != 0 else False)
            m = lambda v: f'{sum(v) / len(v):.2f}' if v else '—'
            print(f"| {label} | {n_app} | {n_wait} | {m(waits)} | {n_park} | {n_in} | {n_back} | {n_cross} | {m(gaps)} | "
                  f"{f'{100 * sum(away) / len(away):.0f}%' if away else '—'} |")


def report(names):
    if names == ['all']:
        names = sorted(p.name[:-len('_shared')] for p in RUNS.glob('s1_*_shared') if (p / 'summary.json').exists())
    rows = [run_report(n) for n in names]
    f = lambda v, d=2: '—' if v is None else f'{v:.{d}f}'
    pc = lambda v: '—' if v is None else f'{100 * v:.1f}'
    print('| run | learned it | train succ (last 50 it) | shared 12: succ / static / box / oob (ceil, floor) / timeout | '
          'held-out 200: succ / shelf / box / ceil / floor / side / timeout (%) | no_look succ held-out (%) | '
          'arrival s | mid z | mid above / below band (%) | mean abs yaw (rad) | junction look >20° / toward box (%) | '
          'back off > 1 m before x=-2 (held-out) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        n = r['shared_n']
        cnt = lambda k: round(r[k] * n)
        hov = f"hovering (stopped at it {r['early_stop']['at_iteration']})" if r['early_stop'] else 'hovering'
        print(f"| {r['name']} | {hov if r['hovering'] else r['learned_it']} | {pc(r['train_succ_last50'])} | "
              f"{cnt('shared_succ')}/{n} / {cnt('shared_static')} / {cnt('shared_box')} / {cnt('shared_oob')} "
              f"({r['shared_oob_ceiling']}, {r['shared_oob_floor']}) / {cnt('shared_timeout')} | "
              f"{pc(r['ho_succ'])} / {pc(r['ho_shelf'])} / {pc(r['ho_box'])} / {pc(r['ho_oob_ceiling'])} / "
              f"{pc(r['ho_oob_floor'])} / {pc(r['ho_oob_side'])} / {pc(r['ho_timeout'])} | {pc(r['ho_nolook_succ'])} | "
              f"{f(r['arrival_s'], 1)} | {f(r['mid_z'])} | {pc(r['frac_above'])} / {pc(r['frac_below'])} | "
              f"{f(r['mean_abs_yaw'])} | {pc(r['junction_look20'])} / {pc(r['junction_toward_box'])} | "
              f"{r['retreat'][0]}/{r['retreat'][1]} |")
    over = [(r['name'], r['shelves']['decisions_with_xy_over_a_shelf'], r['shelves']['max_z_any']) for r in rows]
    if rows:
        s = rows[0]['shelves']
        print(f"\nshelf top {s['shelf_top_m']:.2f} m, flight ceiling {s['flight_ceiling_m']} m; decisions with xy over a "
              f"shelf (held-out + shared, normal + no_look): {sum(o[1] for o in over)}; max z over all runs "
              f"{max(o[2] for o in over):.3f} m")
    return rows


def where(x, y):
    """Location label: inside a cross-aisle (x = -2 / +2, open between shelf ends +-0.8 m) or the gap to the next one."""
    for cx in (-2.0, 2.0):
        if abs(x - cx) <= 0.8:
            return f'in cross-aisle x={cx:+.0f}'
    ahead = [cx - 0.8 - x for cx in (-2.0, 2.0) if cx - 0.8 > x]
    behind = [x - cx - 0.8 for cx in (-2.0, 2.0) if cx + 0.8 < x]
    if ahead and (not behind or min(ahead) <= min(behind)):
        return f'{min(ahead):.1f} m before cross-aisle x={[c for c in (-2.0, 2.0) if c - 0.8 > x][0]:+.0f}'
    return f'{min(behind):.1f} m past cross-aisle x={[c for c in (-2.0, 2.0) if c + 0.8 < x][-1]:+.0f}'


def ceiling(eval_name, n_show=3, window_s=1.0):
    """Ceiling exits of the held-out (normal) episodes of an eval run made with --tick-diag (ticks.pt)."""
    import torch
    d = RUNS / eval_name
    t = torch.load(d / 'ticks.pt', weights_only=False)
    T, cols, dt = t['ticks'], t['columns'], t['dt']
    c = {k: i for i, k in enumerate(cols)}
    eps = json.loads((d / 'episodes.json').read_text())
    held = [r for r in eps if r['set'] == 'heldout' and r['cond'] == 'normal']
    ceil = [r for r in held if r['outcome'] == 'oob' and r['oob_kind'] == 'ceiling']
    print(f'{eval_name}: {len(ceil)} ceiling exits of {len(held)} held-out episodes')
    w = round(window_s / dt)
    print(f'| seed | t end s | exit (x, y, z) | where | vz cmd last {window_s:g} s mean / max | vz actual mean / max | '
          'climb start (last z<1.6) s before | nearest box: min clearance m (box) | box moving toward drone (% of window) | '
          'max box closing speed m/s | vy actual mean abs |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    rows = []
    for r in ceil:
        e, n = r['env'], r['ticks']
        seg = T[max(n - w, 0):n, e]
        z = T[:n, e, c['z']]
        low = (z < 1.6).nonzero()
        climb = (n - 1 - int(low[-1, 0])) * dt if len(low) else None
        k = int(seg[:, c['near_clear']].argmin())
        row = dict(seed=r['seed'], t=r['time_s'], final=r['final'], where=where(*r['final'][:2]),
                   vzc=(float(seg[:, c['vz_cmd']].mean()), float(seg[:, c['vz_cmd']].max())),
                   vz=(float(seg[:, c['vz']].mean()), float(seg[:, c['vz']].max())), climb=climb,
                   clear=float(seg[k, c['near_clear']]), box=int(seg[k, c['near_box']]),
                   toward=float(seg[:, c['box_toward']].mean()), closing=float(seg[:, c['box_closing']].max()),
                   vy=float(seg[:, c['vy']].abs().mean()))
        rows.append(row)
        print(f"| {row['seed']} | {row['t']:.1f} | ({row['final'][0]:.2f}, {row['final'][1]:.2f}, {row['final'][2]:.2f}) | "
              f"{row['where']} | {row['vzc'][0]:.2f} / {row['vzc'][1]:.2f} | {row['vz'][0]:.2f} / {row['vz'][1]:.2f} | "
              f"{'—' if climb is None else f'{climb:.1f}'} | {row['clear']:.2f} ({row['box']}) | {100 * row['toward']:.0f} | "
              f"{row['closing']:.2f} | {row['vy']:.2f} |")
    if not rows:
        return rows
    m = lambda k, f=lambda v: v: sum(f(r[k]) for r in rows) / len(rows)
    near = [r for r in rows if r['clear'] < 1.0]
    print(f"\nmean: vz cmd {m('vzc', lambda v: v[0]):.2f} (max {m('vzc', lambda v: v[1]):.2f}), vz actual "
          f"{m('vz', lambda v: v[0]):.2f}; nearest box < 1.0 m in the last {window_s:g} s: {len(near)}/{len(rows)}; "
          f"box moving toward the drone at some point: {sum(r['toward'] > 0 for r in rows)}/{len(rows)}; "
          f"climbing (mean vz cmd > 0.1) with a box < 1.0 m: {sum(r['clear'] < 1.0 and r['vzc'][0] > 0.1 for r in rows)}/{len(rows)}")
    from collections import Counter
    print('where:', dict(Counter(r['where'].split(' m ')[-1] if ' m ' in r['where'] else r['where'] for r in rows)))
    # same window statistics for the successful episodes, at their closest box approach
    succ = [r for r in held if r['outcome'] == 'success']
    if succ:
        peak = []
        for r in succ:
            e, n = r['env'], r['ticks']
            seg = T[:n, e]
            k = int(seg[:, c['near_clear']].argmin())
            peak.append((float(seg[max(k - w, 0):k + 1, c['vz_cmd']].mean()), float(seg[:n, c['z']].max())))
        print(f'successful episodes ({len(succ)}): mean vz cmd in the {window_s:g} s before the closest box approach '
              f'{sum(a for a, _ in peak) / len(peak):.2f}; mean max z {sum(b for _, b in peak) / len(peak):.2f} m')
    # representative z(t)
    show = sorted(rows, key=lambda r: r['t'])
    show = [show[0], show[len(show) // 2], show[-1]][:n_show] if len(show) >= 3 else show
    for r in show:
        e = next(x['env'] for x in ceil if x['seed'] == r['seed'])
        n = next(x['ticks'] for x in ceil if x['seed'] == r['seed'])
        pts = []
        for back in (3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0):
            i = max(n - 1 - round(back / dt), 0)
            v = T[i, e]
            pts.append(f"t-{back:.1f}s: z {v[c['z']]:.2f} vz_cmd {v[c['vz_cmd']]:+.2f} vz {v[c['vz']]:+.2f} "
                       f"x {v[c['x']]:.2f} y {v[c['y']]:.2f} box{int(v[c['near_box']])} {v[c['near_clear']]:.2f} m")
        print(f"\nseed {r['seed']} ({r['where']}):\n  " + '\n  '.join(pts))
    return rows


def altcmp(base_eval, base_shared, alt_eval, alt_shared):
    """Side by side, without / with --alt-safety: eval runs (shared 12 + held-out 200; run directory names) and
    shared-runner runs (12 seeds)."""
    pc = lambda v: '—' if v is None else f'{100 * v:.1f}'
    print('| seeds | altitude filter | success | shelf | box | ceiling | floor | side | timeout | mean arrival s |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for key in ('heldout/normal', 'shared/normal'):
        for label, name in (('off', base_eval), ('on', alt_eval)):
            h = json.loads((RUNS / name / 'summary.json').read_text())[key]
            arr_s = '—' if h['arrival_s'] is None else f"{h['arrival_s']:.1f}"
            print(f"| {key.split('/')[0]} ({h['n']}) | {label} | {pc(h['success'])} | {pc(h['shelf'])} | {pc(h['box'])} | "
                  f"{pc(h['oob_ceiling'])} | {pc(h['oob_floor'])} | {pc(h['oob_side'])} | {pc(h['timeout'])} | "
                  f"{arr_s} |")
    for label, name in (('off', base_shared), ('on', alt_shared)):
        eps = json.loads((RUNS / name / 'episodes.json').read_text())
        n = len(eps)
        cnt = lambda f: sum(1 for e in eps if f(e))
        arr = [e['duration_s'] for e in eps if e['mission_success']]
        print(f"| shared runner (12) | {label} | {cnt(lambda e: e['mission_success'])}/{n} | "
              f"{cnt(lambda e: e['static_obstacle_collision'])} | {cnt(lambda e: e['scripted_dynamic_obstacle_collision'])} | "
              f"{cnt(lambda e: runner_oob_kind(e) == 'ceiling')} | {cnt(lambda e: runner_oob_kind(e) == 'floor')} | "
              f"{cnt(lambda e: runner_oob_kind(e) == 'side')} | {cnt(lambda e: e['timeout'])} | "
              f"{sum(arr) / len(arr) if arr else float('nan'):.1f} |")


def altall(prefix_off='zoff_', prefix_on='zon_', names=None):
    """Altitude filter off / on for every queue model: held-out 200 and shared 12 (eval_s1), shared runner (12)."""
    names = names or sorted(p.name[len(prefix_on):-len('_shared')] for p in RUNS.glob(f'{prefix_on}*_shared')
                            if (p / 'summary.json').exists())
    pc = lambda v: '—' if v is None else f'{100 * v:.1f}'
    print('| run | seeds | filter | success | shelf | box | ceiling | floor | side | timeout | mean arrival s |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for n in names:
        for key in ('heldout/normal', 'shared/normal'):
            for label, d in (('off', f'{prefix_off}{n}_eval'), ('on', f'{prefix_on}{n}_eval')):
                h = json.loads((RUNS / d / 'summary.json').read_text())[key]
                arr = '—' if h['arrival_s'] is None else f"{h['arrival_s']:.1f}"
                print(f"| {n} | {key.split('/')[0]} | {label} | {pc(h['success'])} | {pc(h['shelf'])} | {pc(h['box'])} | "
                      f"{pc(h['oob_ceiling'])} | {pc(h['oob_floor'])} | {pc(h['oob_side'])} | {pc(h['timeout'])} | {arr} |")
        for label, d in (('off', f'{n}_shared'), ('on', f'{prefix_on}{n}_shared')):
            eps = json.loads((RUNS / d / 'episodes.json').read_text())
            cnt = lambda f: sum(1 for e in eps if f(e))
            arr = [e['duration_s'] for e in eps if e['mission_success']]
            print(f"| {n} | runner | {label} | {cnt(lambda e: e['mission_success'])}/{len(eps)} | "
                  f"{cnt(lambda e: e['static_obstacle_collision'])} | {cnt(lambda e: e['scripted_dynamic_obstacle_collision'])} | "
                  f"{cnt(lambda e: runner_oob_kind(e) == 'ceiling')} | {cnt(lambda e: runner_oob_kind(e) == 'floor')} | "
                  f"{cnt(lambda e: runner_oob_kind(e) == 'side')} | {cnt(lambda e: e['timeout'])} | "
                  f"{sum(arr) / len(arr) if arr else float('nan'):.1f} |")


def stress(names, ks=('k100', 'k125', 'k150', 'k200')):
    """Box-speed stress test (rq1_speed, evaluation only, full safety filter): stress_<k>_<model>_{eval,shared} runs.
    Held-out 200 + shared 12 (eval_s1), shared runner (12), each box's maximum speed over the evaluated episodes,
    head turns > 20 deg in the 1 s before each cross-aisle."""
    pc = lambda v: '—' if v is None else f'{100 * v:.1f}'
    print('| k | model | held-out 200: succ / shelf / box / ceil / floor / side / timeout (%) | shared 12 succ (%) | '
          'shared runner | arrival s (held-out) | box max speed m/s (box 0 / 1 / 2 / 3 / 4) | '
          'junction look >20° / toward box (%) |')
    print('|---|---|---|---|---|---|---|---|')
    agg = {}
    for k in ks:
        for n in names:
            ev = json.loads((RUNS / f'stress_{k}_{n}_eval' / 'summary.json').read_text())
            eps = json.loads((RUNS / f'stress_{k}_{n}_shared' / 'episodes.json').read_text())
            h, j = ev['heldout/normal'], ev['heldout/normal'].get('junction') or {}
            ok = sum(e['mission_success'] for e in eps)
            agg.setdefault(k, []).append((h['success'], ok, len(eps), ev['box_speed']['max_mps']))
            arr = '—' if h['arrival_s'] is None else f"{h['arrival_s']:.1f}"
            print(f"| {ev['box_speed']['speed_k']} | {n} | {pc(h['success'])} / {pc(h['shelf'])} / {pc(h['box'])} / "
                  f"{pc(h['oob_ceiling'])} / {pc(h['oob_floor'])} / {pc(h['oob_side'])} / {pc(h['timeout'])} | "
                  f"{pc(ev['shared/normal']['success'])} | {ok}/{len(eps)} | {arr} | "
                  f"{' / '.join(f'{v:.2f}' for v in ev['box_speed']['max_mps'])} | "
                  f"{pc(j.get('frac_look_20deg'))} / {pc(j.get('frac_looks_toward_box_side'))} |")
    print('\n| k | held-out success mean ± sd over models (%) | shared runner |')
    print('|---|---|---|')
    for k, rows in agg.items():
        v = [100 * r[0] for r in rows]
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1)) ** .5
        print(f'| {k} | {m:.1f} ± {sd:.1f} | {sum(r[1] for r in rows)}/{sum(r[2] for r in rows)} |')


SLIT_FREQ = (.7, .85, .45, .6, .75)


def slit(names):
    """Held-out (normal) episodes that flew over a moving box: at some decision the drone's xy is inside the box's
    padded footprint (0.22 + 0.2 m) and its z above the box's padded top (centre z(t) + half-height + 0.2), i.e.
    through the slit under the 2.2 m ceiling. Box motion rebuilt from the episode seed with the shared
    set_scenario rule (CUDA generator, frequencies x k): equal to the logged box0_y / box1_y to ~1e-5 m except at the
    final decision of an episode, which ends at its event tick (excluded). Sampled once per decision (0.097 s)."""
    import math
    import torch
    print('| run | mid-section decisions above the band (%) | held-out episodes over a box through the slit | '
          'of them success | z over a box min / mean (m) | reconstruction max err (m) |')
    print('|---|---|---|---|---|---|')
    for name in names:
        d = RUNS / f'{name}_eval'
        meta = json.loads((d / 'rq1_eval.json').read_text())

        def find(o, key):
            if isinstance(o, dict):
                if key in o:
                    return o[key]
                for v in o.values():
                    r = find(v, key)
                    if r is not None:
                        return r
        C = torch.tensor(find(meta, 'box_center'), dtype=torch.float64)
        A = torch.tensor(find(meta, 'box_amplitude'), dtype=torch.float64)
        D = torch.tensor(find(meta, 'box_dims'), dtype=torch.float64)
        summ = json.loads((d / 'summary.json').read_text())
        k = summ['box_speed']['speed_k']
        tr = torch.load(d / 'trajectories.pt', weights_only=False)['traj'].double()
        eps = [r for r in json.loads((d / 'episodes.json').read_text()) if r['set'] == 'heldout' and r['cond'] == 'normal']
        n_over = n_ok = 0
        err, zs = 0., []
        for r in eps:
            g = torch.Generator(device='cuda').manual_seed(r['seed'])
            ph = (torch.rand(5, generator=g, device='cuda') * 2 * math.pi).double().cpu()
            fr = (torch.tensor(SLIT_FREQ, device='cuda') *
                  (.8 + .4 * torch.rand(5, generator=g, device='cuda'))).double().cpu() * k
            e = r['env']
            T = int((tr[:, e, 6] > 0).sum())
            tt = (torch.arange(T, dtype=torch.float64) + 1) * 6 / 62
            P = C[None] + A[None] * torch.sin(ph[None] + fr[None] * tt[:, None])[..., None]
            if T > 1:
                err = max(err, float((P[:-1, :2, 1] - tr[:T - 1, e, 4:6]).abs().max()))
            x, y, z = tr[:T, e, 0, None], tr[:T, e, 1, None], tr[:T, e, 2, None]
            over = (((x - P[..., 0]).abs() < D[:, 0] / 2 + 0.2) & ((y - P[..., 1]).abs() < D[:, 1] / 2 + 0.2) &
                    (z > P[..., 2] + D[:, 2] / 2 + 0.2))
            if over.any():
                n_over += 1
                n_ok += r['outcome'] == 'success'
                zs += z.expand_as(over)[over].tolist()
        zz = f'{min(zs):.3f} / {sum(zs) / len(zs):.3f}' if zs else '—'
        print(f"| {name} | {100 * summ['heldout/normal']['frac_mid_above_box']:.1f} | {n_over}/{len(eps)} | {n_ok} | "
              f"{zz} | {err:.1e} |")


def oobcurve(names, every=100):
    """Training-side ceiling / floor / side-wall exit rates (% of finished episodes) per `every` iterations."""
    print(f'| run | ceiling exits per {every} it (%) | floor | side wall | success |')
    print('|---|---|---|---|---|')
    for name in names:
        env = [json.loads(line) for line in open(inner(name) / 'env_log.jsonl')]
        def win(key):       # '—' where the run predates the per-kind out-of-bounds log (7.17 and earlier)
            out = []
            for i in range(0, len(env), every):
                w = [r for r in env[i:i + every] if r.get(key) is not None]
                n = sum(r['episodes'] for r in w)
                out.append(f"{100 * sum(r[key] * r['episodes'] for r in w) / n:.1f}" if n else '—')
            return ' / '.join(out)
        print(f"| {name} | {win('oob_ceiling')} | {win('oob_floor')} | {win('oob_side')} | {win('succ')} |")


def junction_summary(eval_dir):
    """traj() numbers for one eval run (held-out, normal): per cross-aisle the episodes that waited in front, their
    mean wait (s), and the fraction of entries with the sweeping box moving away."""
    import torch
    d = RUNS / eval_dir
    t = torch.load(d / 'trajectories.pt', weights_only=False)
    tr = t['traj']
    eps = [r for r in json.loads((d / 'episodes.json').read_text()) if r['set'] == 'heldout' and r['cond'] == 'normal']
    dt = 6 / 62
    out = {}
    for cx, bcol, label in CROSS:
        edge = cx - CROSS_HALF
        waits, away = [], []
        for r in eps:
            e = r['env']
            x, y, act = tr[:, e, 0], tr[:, e, 1], tr[:, e, 6] > 0
            T = int(act.sum())
            x, y, by = x[:T], y[:T], tr[:T, e, bcol]
            inwin = (x >= edge - APPROACH_M) & (x < edge)
            if not inwin.any():
                continue
            ent = (x >= edge).nonzero()
            k_in = int(ent[0, 0]) if len(ent) else T
            sp = torch.zeros(T)
            sp[1:] = ((x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2).sqrt() / dt
            run = best = 0
            for v in (inwin & (sp < SLOW))[:k_in].int().tolist():
                run = run + 1 if v else 0
                best = max(best, run)
            if best >= WAIT_DEC:
                waits.append(best * dt)
            if len(ent):
                gap = float(by[k_in] - y[k_in])
                vb = float(by[k_in] - by[max(k_in - 1, 0)])
                away.append((gap > 0) == (vb > 0) if vb != 0 else False)
        out[cx] = dict(n_wait=len(waits), mean_wait=sum(waits) / len(waits) if waits else None,
                       away=sum(away) / len(away) if away else None, entries=len(away))
    return out


def evaltable(dirs):
    """7.20: one row per eval run (held-out 200 normal; no_look; junctions; back-offs) and the mean over the seeds."""
    import re
    import statistics as st
    pc = lambda v: '—' if v is None else f'{100 * v:.1f}'
    f1 = lambda v: '—' if v is None else f'{v:.2f}'
    print('| eval | held-out succ / shelf / box / ceil / floor / side / timeout (%) | no_look succ (%) | shared 12 succ (%) | '
          'arrival s | x=-2: waited / mean wait s / box leaving at entry (%) | x=+2: waited / mean wait s / leaving (%) | '
          'back off > 1 m before x=-2 |')
    print('|---|---|---|---|---|---|---|---|')
    groups = {}
    for d in dirs:
        ev = json.loads((RUNS / d / 'summary.json').read_text())
        h, nl, sh = ev['heldout/normal'], ev.get('heldout/no_look'), ev.get('shared/normal')
        j = junction_summary(d)
        rt = retreats(None, eval_dir=d)
        a, b = j[-2.0], j[2.0]
        print(f"| {d} | {pc(h['success'])} / {pc(h['shelf'])} / {pc(h['box'])} / {pc(h['oob_ceiling'])} / "
              f"{pc(h['oob_floor'])} / {pc(h['oob_side'])} / {pc(h['timeout'])} | {pc(nl and nl['success'])} | "
              f"{pc(sh and sh['success'])} | {f1(h['arrival_s'])} | {a['n_wait']} / {f1(a['mean_wait'])} / {pc(a['away'])} | "
              f"{b['n_wait']} / {f1(b['mean_wait'])} / {pc(b['away'])} | {rt[0]}/{rt[1]} |")
        groups.setdefault(re.sub(r'_s\d(?=_|$)', '_s*', d), []).append((h, nl, j, rt))
    print('\n| group (mean over seeds) | n | held-out succ mean ± sd | box | shelf | ceil + floor + side | timeout | no_look succ | '
          'arrival s | waited at x=-2 / x=+2 | leaving at entry x=-2 / x=+2 (%) | back off |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|')
    m = lambda xs: (sum(xs) / len(xs)) if xs else None
    for g, rows in groups.items():
        su = [100 * r[0]['success'] for r in rows]
        sd = st.stdev(su) if len(su) > 1 else 0.0
        arr = m([r[0]['arrival_s'] for r in rows if r[0]['arrival_s'] is not None])
        print(f"| {g} | {len(rows)} | {m(su):.1f} ± {sd:.1f} | {m([100 * r[0]['box'] for r in rows]):.1f} | "
              f"{m([100 * r[0]['shelf'] for r in rows]):.1f} | "
              f"{m([100 * (r[0]['oob_ceiling'] + r[0]['oob_floor'] + r[0]['oob_side']) for r in rows]):.1f} | "
              f"{m([100 * r[0]['timeout'] for r in rows]):.1f} | "
              f"{m([100 * r[1]['success'] for r in rows if r[1]]) or 0:.1f} | {f1(arr)} | "
              f"{sum(r[2][-2.0]['n_wait'] for r in rows)} / {sum(r[2][2.0]['n_wait'] for r in rows)} | "
              f"{pc(m([r[2][-2.0]['away'] for r in rows if r[2][-2.0]['away'] is not None]))} / "
              f"{pc(m([r[2][2.0]['away'] for r in rows if r[2][2.0]['away'] is not None]))} | "
              f"{sum(r[3][0] for r in rows)}/{sum(r[3][1] for r in rows)} |")


HIT_WINDOW_DEC, MOVE_M = 10, 0.25        # 10 decisions = 0.97 s; |dx| over that window above 0.25 m: moving


def boxhits(dirs, sets=('heldout', 'shared')):
    """Box collisions (normal condition) of eval runs made with --vis-diag: which box (env record box_index), where
    (cross-aisle or gap), whether that box was visible in the observations of the last 1 s (10 decisions) before the
    collision, and the drone's motion over that second: advancing (x gained > 0.25 m), backing off (x lost > 0.25 m)
    or waiting (otherwise)."""
    import torch
    from collections import Counter
    tot = Counter()
    print('| eval | set | seed | box | place at collision | t s | box visible in the last 1 s (decisions of 10) | '
          'visible earlier in the episode | motion in the last 1 s (dx m) | speed at hit m/s |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for d in dirs:
        dd = RUNS / d
        tr = torch.load(dd / 'trajectories.pt', weights_only=False)['traj']
        vis = torch.load(dd / 'visibility.pt', weights_only=False)['visible']
        for r in json.loads((dd / 'episodes.json').read_text()):
            if r['cond'] != 'normal' or r['set'] not in sets or r['outcome'] != 'box':
                continue
            e, b = r['env'], r['box_index']
            T = int((tr[:, e, 6] > 0).sum())
            lo = max(T - HIT_WINDOW_DEC, 0)
            seen_last = int(vis[lo:T, e, b].sum())
            seen_before = bool(vis[:lo, e, b].any())
            x = tr[:T, e, 0]
            x0 = float(x[lo - 1]) if lo > 0 else r['start'][0]
            dx = float(x[-1]) - x0
            motion = 'advancing' if dx > MOVE_M else 'backing off' if dx < -MOVE_M else 'waiting'
            sp = float(((tr[T - 1, e, :2] - tr[T - 2, e, :2]).norm()) / (6 / 62)) if T > 1 else 0.0
            fx, fy = r['final'][0], r['final'][1]
            place = where(fx, fy)
            print(f"| {d} | {r['set']} | {r['seed']} | {b} | {place} | {r['time_s']:.1f} | {seen_last}/{min(T, HIT_WINDOW_DEC)} | "
                  f"{'yes' if seen_before else 'no'} | {motion} ({dx:+.2f}) | {sp:.2f} |")
            tot['n'] += 1
            tot[f'box {b}'] += 1
            tot['in cross-aisle' if place.startswith('in cross') else 'outside cross-aisles'] += 1
            tot[f'place {place.split(" m ")[-1] if " m " in place else place}'] += 1
            tot['visible in last 1 s' if seen_last else 'NOT visible in last 1 s'] += 1
            tot[f'motion {motion}'] += 1
    print('\ntotals:', dict(sorted(tot.items())))


def logstd(runs):
    """Action standard deviation (exp of the clamped logstd, per action dimension) of the checkpoints saved every
    100 iterations, and the mean over dimensions from the logged entropy (log.jsonl ent, every iteration)."""
    import math
    import torch
    for name in runs:
        run = inner(name)
        cks = sorted(run.glob('policy_it*.pt'), key=lambda q: int(q.stem[len('policy_it'):]))
        rows = []
        for q in cks + [run / 'policy.pt']:
            st = torch.load(q, map_location='cpu', weights_only=False)['state']
            ls = st['logstd'].clamp(-3.0, 0.0)
            it = int(q.stem[len('policy_it'):]) if q.stem != 'policy' else None
            rows.append((it, ls.exp().tolist()))
        log = [json.loads(line) for line in open(run / 'log.jsonl')]
        n = len(rows[0][1])
        print(f'\n{name}: action std per dimension (vx, vy, vz, yaw rate) at iterations')
        print('| it | ' + ' | '.join(f'std a{i}' for i in range(n)) + ' | geometric mean std (from the logged entropy) |')
        print('|---|' + '---|' * (n + 1))
        for it, sd in rows:
            k = (it - 1) if it is not None else len(log) - 1
            ent = log[k]['ent']
            mean_ls = (ent - n * 0.5 * math.log(2 * math.pi * math.e)) / n
            print(f"| {it if it is not None else len(log)} | " + ' | '.join(f'{v:.3f}' for v in sd) +
                  f' | {math.exp(mean_ls):.3f} |')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['bench', 'curve', 'report', 'training', 'traj', 'ceiling', 'altcmp', 'altall', 'stress',
                                     'slit', 'oobcurve', 'evaltable', 'boxhits', 'logstd'])
    p.add_argument('names', nargs='+')
    p.add_argument('--every', type=int, default=10)
    a = p.parse_args()
    if a.what == 'bench':
        bench(a.names)
    elif a.what == 'report':
        report(a.names)
    elif a.what == 'training':
        training(a.names)
    elif a.what == 'traj':
        traj(a.names)
    elif a.what == 'ceiling':
        for n in a.names:
            ceiling(n)
    elif a.what == 'altcmp':
        altcmp(*a.names)
    elif a.what == 'altall':
        altall(names=None if a.names == ['all'] else a.names)
    elif a.what == 'stress':
        stress(a.names)
    elif a.what == 'slit':
        slit(a.names)
    elif a.what == 'oobcurve':
        oobcurve(a.names)
    elif a.what == 'evaltable':
        evaltable(a.names)
    elif a.what == 'boxhits':
        boxhits(a.names)
    elif a.what == 'logstd':
        logstd(a.names)
    else:
        for name in a.names:
            curve(name, a.every)
