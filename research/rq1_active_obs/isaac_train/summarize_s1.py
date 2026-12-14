"""Tables from isaac_train/runs/: throughput benchmarks and training curves.

  ~/miniforge3/bin/python summarize_s1.py bench bench_n128 bench_n256 bench_n512
  ~/miniforge3/bin/python summarize_s1.py curve RUN [--every 10]      (RUN = runs/<name>/<cond>_s<seed>)
  ~/miniforge3/bin/python summarize_s1.py report NAME [NAME ...]      (NAME = s1_{yaw|fix}_{h}[_variant]_s<seed>; or 'all')
  ~/miniforge3/bin/python summarize_s1.py training NAME [NAME ...]    (start-x distribution, timeout rate over training)
  ~/miniforge3/bin/python summarize_s1.py traj NAME [NAME ...]        (junctions: wait in front, or time the crossing)
"""
import argparse
import csv
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / 'runs'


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


def learned_iteration(env_log, window=10, level=0.5):
    """First iteration whose trailing `window`-iteration (episode-weighted) training success is >= level."""
    rows = [json.loads(line) for line in open(env_log)]
    for i in range(len(rows)):
        win = [r for r in rows[max(0, i - window + 1):i + 1] if r['succ'] is not None]
        n = sum(r['episodes'] for r in win)
        if i >= window - 1 and n and sum(r['succ'] * r['episodes'] for r in win) / n >= level:
            return rows[i]['it']
    return None


def run_report(name):
    """One row per run: shared runner (12 seeds), held-out 200 (normal + no_look), height, heading, junctions."""
    ev = json.loads((RUNS / f'{name}_eval' / 'summary.json').read_text())
    early = json.loads((RUNS / name / 'rq1_train.json').read_text()).get('early_stop')
    sh = json.loads((RUNS / f'{name}_shared' / 'summary.json').read_text())
    sh_eps = json.loads((RUNS / f'{name}_shared' / 'episodes.json').read_text())
    run = RUNS / name / name
    li = learned_iteration(run / 'env_log.jsonl')
    env = [json.loads(line) for line in open(run / 'env_log.jsonl')]
    tail = [r for r in env[-50:] if r['succ'] is not None]
    tail_succ = sum(r['succ'] * r['episodes'] for r in tail) / max(sum(r['episodes'] for r in tail), 1)
    kinds = [e.get('out_of_bounds_kind') for e in sh_eps if e['out_of_bounds']]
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
        junction_toward_box=j['frac_looks_toward_box_side'], shelves=ev['shelves'])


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
        run = RUNS / name / name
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
          'arrival s | mid z | mid above / below band (%) | mean abs yaw (rad) | junction look >20° / toward box (%) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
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
              f"{f(r['mean_abs_yaw'])} | {pc(r['junction_look20'])} / {pc(r['junction_toward_box'])} |")
    over = [(r['name'], r['shelves']['decisions_with_xy_over_a_shelf'], r['shelves']['max_z_any']) for r in rows]
    if rows:
        s = rows[0]['shelves']
        print(f"\nshelf top {s['shelf_top_m']:.2f} m, flight ceiling {s['flight_ceiling_m']} m; decisions with xy over a "
              f"shelf (held-out + shared, normal + no_look): {sum(o[1] for o in over)}; max z over all runs "
              f"{max(o[2] for o in over):.3f} m")
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['bench', 'curve', 'report', 'training', 'traj'])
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
    else:
        for name in a.names:
            curve(name, a.every)
