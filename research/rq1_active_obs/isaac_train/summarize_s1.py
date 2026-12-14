"""Tables from isaac_train/runs/: throughput benchmarks and training curves.

  ~/miniforge3/bin/python summarize_s1.py bench bench_n128 bench_n256 bench_n512
  ~/miniforge3/bin/python summarize_s1.py curve RUN [--every 10]      (RUN = runs/<name>/<cond>_s<seed>)
  ~/miniforge3/bin/python summarize_s1.py report NAME [NAME ...]      (NAME = s1_{yaw|fix}_{h}_s<seed>; or 'all')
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
    j = h['junction']
    return dict(
        name=name, iters=len(env), learned_it=li, hovering=li is None, train_succ_last50=tail_succ,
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
        print(f"| {r['name']} | {'hovering' if r['hovering'] else r['learned_it']} | {pc(r['train_succ_last50'])} | "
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
    p.add_argument('what', choices=['bench', 'curve', 'report'])
    p.add_argument('names', nargs='+')
    p.add_argument('--every', type=int, default=10)
    a = p.parse_args()
    if a.what == 'bench':
        bench(a.names)
    elif a.what == 'report':
        report(a.names)
    else:
        for name in a.names:
            curve(name, a.every)
