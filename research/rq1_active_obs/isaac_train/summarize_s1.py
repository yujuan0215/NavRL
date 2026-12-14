"""Tables from isaac_train/runs/: throughput benchmarks and training curves.

  ~/miniforge3/bin/python summarize_s1.py bench bench_n128 bench_n256 bench_n512
  ~/miniforge3/bin/python summarize_s1.py curve RUN [--every 10]      (RUN = runs/<name>/<cond>_s<seed>)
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


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['bench', 'curve'])
    p.add_argument('names', nargs='+')
    p.add_argument('--every', type=int, default=10)
    a = p.parse_args()
    if a.what == 'bench':
        bench(a.names)
    else:
        for name in a.names:
            curve(name, a.every)
