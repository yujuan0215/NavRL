"""RQ1: merge the evaluation summaries of runs_lock/ (git-ignored) into small files for git (results/*.json), so the
numbers in RESULTS.md can be checked without the server. No policy.pt, no trajectories.
  ~/miniforge3/bin/python collect_results.py            # writes results/7.21.json ... 7.24.json (7.24: what exists so far)
Per evaluation: summary.json as written, plus from episodes.json (per seed set / condition): outcome counts, index of
the box hit, end positions of timeouts and the outcome of every seed. Per training: settings, times, final std and
50-iteration means of the training success."""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs_lock'
P1, P2, P4 = 's1_pyawg4_h044_rstp_lock_s', 's1_pyawg4_h044_rstp_lock_mix_s0', 's1_pyawg4_h044_rstp_lock_sym_jitter_s0'
BASE, BOB = ('_canon_eval', '_mirror_eval', '_shared'), ('_canon_bob_eval', '_mirror_bob_eval')
MIDY = tuple(f'_midy_{k}_eval' for k in ('m0.3', 'm0.2', 'm0.1', 'p0.0', 'p0.2', 'p0.3'))
GROUPS = {
    '7.21': dict(train=[P1 + '0', P2], evals=[r + s for r in (P1 + '0', P2) for s in BASE]),
    '7.22': dict(train=[P1 + '1', P1 + '2'], evals=[r + s for r in (P1 + '1', P1 + '2') for s in BASE], extra=['diag722_analysis.json']),
    '7.23': dict(train=[P4], evals=[P4 + s for s in BASE + BOB + MIDY] + [P1 + '0' + s for s in BOB + MIDY] + [P2 + s for s in BOB]
                 + ['chk723c_p1_canon'], extra=[P4 + '_judge.json']),
}
L4 = 's1_pyawg4_h044_rstp_lock2400_sym_jitter_s'
_ev = BASE + BOB + MIDY
GROUPS['7.24'] = dict(train=[L4 + s for s in '012'], extra=['judge_724_seed0.json', 'judge_724_final.json'], partial=True,
                      evals=[L4 + s + x for s in '012' for x in _ev + tuple(f'_it{k}_{l}_eval' for k in (1600, 2000) for l in ('canon', 'mirror'))]
                      + [r + s + '_final' + x for r in (L4, P1) for s in '012' for x in _ev if x != '_shared'])
load = lambda p: json.loads(p.read_text())


def rounded(x):
    if isinstance(x, float):
        return float(f'{x:.6g}')
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return [rounded(v) for v in x] if isinstance(x, list) else x


def evaluation(d):
    out = dict(summary=load(d / 'summary.json'))
    meta = next(load(d / f) for f in ('rq1_eval.json', 'rq1_shared_eval.json') if (d / f).exists())
    out['meta'] = {k: meta.get(k) for k in ('checkpoint', 'checkpoint_sha256', 'research_commit', 'shared_commit', 'layout', 'mid_y', 'bob_flip', 'rq1_policy')}
    if (d / 'lock_summary.json').exists():
        out['lock_summary'] = load(d / 'lock_summary.json')
        out['episodes'] = [{k: e.get(k) for k in ('seed', 'mission_success', 'static_obstacle_collision', 'scripted_dynamic_obstacle_collision',
                            'out_of_bounds', 'timeout', 'altitude_violation', 'contact_suspect', 'tumble', 'final_position')}
                           for e in load(d / 'episodes.json')]
        return out
    groups = {}
    for e in load(d / 'episodes.json'):
        groups.setdefault(f"{e['set']}/{e['cond']}", []).append(e)
    code = dict(success='S', shelf='F', box='B', oob='O', timeout='T')
    out['episodes'] = {k: dict(outcomes=dict(Counter(e['outcome'] for e in E)),
                               box_index={str(i): n for i, n in sorted(Counter(e['box_index'] for e in E if e['box_index'] is not None).items())},
                               timeout_final_xy=[e['final'][:2] for e in E if e['outcome'] == 'timeout'], first_seed=E[0]['seed'],
                               outcome_per_seed=''.join(code[e['outcome']] for e in E),
                               mid_pass_per_seed=''.join({'left': 'L', 'right': 'R', None: '-'}[e['mid_pass']] for e in E) if 'mid_pass' in E[0] else None)
                       for k, E in groups.items()}
    for k, E in groups.items():
        if 'hit' in E[0]:           # --hit-diag evaluations (7.24): hits on the cross-aisle boxes
            keys = ('kind', 'face', 'visible_s', 'first_seen_s', 'drone_speed', 'box_speed', 'speed_0p5s', 'drone_pos', 'box_pos')
            out['episodes'][k]['hits_cross_boxes'] = [dict(seed=e['seed'], box=e['box_index'], **{q: e['hit'][q] for q in keys})
                                                      for e in E if e['hit'] and e['box_index'] in (0, 1)]
            out['episodes'][k]['shelf_final_xy'] = [e['final'][:2] for e in E if e['outcome'] == 'shelf']
            out['episodes'][k]['middle_box_final_xy'] = [e['final'][:2] for e in E if e['outcome'] == 'box' and e['box_index'] == 2]
    return out


def training(d):
    m = load(d / 'rq1_train.json')
    L = [json.loads(x) for x in open(next(d.glob('*/env_log.jsonl')))]
    keys = [k for k in L[-1] if k.startswith('succ')]
    mean = lambda k, a: (lambda v: sum(v) / len(v) if v else None)([r[k] for r in L[a:a + 50] if r.get(k) is not None])
    return dict({k: m.get(k) for k in ('research_commit', 'research_dirty', 'shared_commit', 'cond', 'seed', 'ppo', 'train_wall_s', 'early_stop',
                                       'final_std', 'final_logstd')}, iterations=len(L),
                success_mean_per_50_iterations={k: [mean(k, a) for a in range(0, len(L), 50)] for k in keys})


def main():
    (HERE / 'results').mkdir(exist_ok=True)
    for name, g in GROUPS.items():
        if g.get('partial'):
            done = {'train': 'rq1_train.json', 'evals': 'summary.json'}
            g = {**{k: [n for n in g[k] if (RUNS / n / f).exists()] for k, f in done.items()}, 'extra': [n for n in g['extra'] if (RUNS / n).exists()]}
            if not g['evals']:
                continue
        out = dict(section=name, note='outcome_per_seed: S success, F shelf, B box, O out of bounds, T timeout (raw, seed order); '
                   'mid_pass: side of the middle box when first passed, L = +y, R = -y, - = not passed',
                   training={n: training(RUNS / n) for n in g['train']}, evaluations={n: evaluation(RUNS / n) for n in g['evals']},
                   extra={n: load(RUNS / n) for n in g.get('extra', [])})
        p = HERE / 'results' / f'{name}.json'
        p.write_text(json.dumps(rounded(out), separators=(',', ':')).replace('},"', '},\n"') + '\n')
        print(p.name, len(out['evaluations']), 'evaluations', p.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
