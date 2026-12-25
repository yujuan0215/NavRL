"""RQ1 7.24.5 tables (P4L seed 0) from the committed results/7.24.json and 7.23.json (P4 for comparison); no server files
needed.   python3 stats_724.py"""
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent / 'results'
E = {**json.loads((HERE / '7.23.json').read_text())['evaluations'], **json.loads((HERE / '7.24.json').read_text())['evaluations']}
P4L, P4 = 's1_pyawg4_h044_rstp_lock2400_sym_jitter_s0', 's1_pyawg4_h044_rstp_lock_sym_jitter_s0'
MIDY = {-.3: 'midy_m0.3', -.2: 'midy_m0.2', -.1: 'midy_m0.1', 0.: 'midy_p0.0', .1: 'canon', .2: 'midy_p0.2', .3: 'midy_p0.3'}
NAMES = ['canon', 'mirror', 'canon_bob', 'mirror_bob'] + [v for y, v in MIDY.items() if v != 'canon'] + ['it1600_canon', 'it1600_mirror', 'it2000_canon', 'it2000_mirror']


def row(model, name):
    ev = E[f'{model}_{name}_eval']
    return ev['summary']['heldout/normal'], ev['episodes']['heldout/normal']


if __name__ == '__main__':
    for label, model in (('P4L', P4L), ('P4', P4)):
        print(f'\n{label} | official/raw | shelf/box/oob/timeout | arrival | contact/tumble | alt viol | L/R/none | success after passing | boxes 0,1 / 2 / 3,4 | no_look')
        tot = dict(passes=0, narrow=0, good=0, cross=0, mid=0, side=0, shelf=0, episodes=0)
        for n in NAMES:
            if f'{model}_{n}_eval' not in E:
                continue
            s, e = row(model, n)
            o, m, b = e['outcome_per_seed'], e['mid_pass_per_seed'], e['box_index']
            L, R = m.count('L'), m.count('R')
            good = sum(a == 'S' and c != '-' for a, c in zip(o, m))
            cross, mid, side = (sum(b.get(i, 0) for i in k) for k in ('01', '2', '34'))
            nl = E[f'{model}_{n}_eval']['summary'].get('heldout/no_look')
            print(f"{n} | {100*s['success_official']:.1f}/{100*s['success_raw']:.1f} | " + '/'.join(f"{100*s[k]:.1f}" for k in ('shelf', 'box', 'oob', 'timeout'))
                  + f" | {s['arrival_s']:.1f} | {100*s['official_contact_suspect_frac']:.1f}/{100*s['official_tumble_frac']:.1f} | {s['altitude_violations']} | {L}/{R}/{m.count('-')}"
                  f" | {good}/{L+R} | {cross}/{mid}/{side}" + (f" | {100*nl['success_official']:.1f}" if nl else ''))
            y = next((k for k, v in MIDY.items() if v == n), 0)
            if y:
                for k, v in dict(passes=L+R, narrow=L if y > 0 else R, good=good, cross=cross, mid=mid, side=side, shelf=o.count('F'), episodes=len(o)).items():
                    tot[k] += v
        print('total y != 0:', tot)
    # paired by seed: is a difference on mirror larger than chance?
    from math import comb
    def paired(a, b):
        A, B = (row(*x)[1]['outcome_per_seed'] for x in (a, b))
        p, q = sum(x == 'S' != y for x, y in zip(A, B)), sum(y == 'S' != x for x, y in zip(A, B))
        n = p + q
        return p, q, min(1., 2 * sum(comb(n, i) for i in range(min(p, q) + 1)) / 2 ** n) if n else 1.
    print('\npaired seeds: only first succeeds / only second succeeds / two-sided sign test p')
    for a, b in (((P4L, 'mirror'), (P4L, 'it1600_mirror')), ((P4L, 'mirror'), (P4L, 'it2000_mirror')), ((P4L, 'canon'), (P4L, 'it1600_canon')),
                 ((P4L, 'mirror'), (P4, 'mirror')), ((P4L, 'canon'), (P4, 'canon')), ((P4L, 'canon'), (P4L, 'midy_m0.1'))):
        print('  ', a[0][24:32], a[1], 'vs', b[0][24:32], b[1], '%d / %d / %.3g' % paired(a, b))

    MAIN = ['canon', 'mirror', 'canon_bob', 'mirror_bob'] + [v for v in MIDY.values() if v != 'canon']
    MIDYS = [v for y, v in MIDY.items() if y]
    print('\nP4L boxes 0, 1 per junction | hits/episodes | visible s before impact: median, 0, < 0.5, >= 1 | drone m/s, 0.5 s mean m/s, box m/s (medians) | stopped/swept/drove into side')
    for label, names in [(n, [n]) for n in MAIN] + [('y != 0 pooled', MIDYS), ('all 10 evaluations', MAIN)]:
        for box, x in ((0, -2), (1, 2)):
            H = [h for n in names for h in row(P4L, n)[1]['hits_cross_boxes'] if h['box'] == box]
            v = [h['visible_s'] for h in H]
            med = lambda k: f'{median(h[k] for h in H):.2f}' if H else '-'
            print(f"{label} | x={x:+d} | {len(H)}/{200*len(names)} | {med('visible_s')}, {sum(a == 0 for a in v)}, {sum(a < .5 for a in v)}, {sum(a >= 1 for a in v)}"
                  f" | {med('drone_speed')}, {med('speed_0p5s')}, {med('box_speed')} | " + '/'.join(str(sum(h['kind'] == k for h in H)) for k in ('stopped', 'swept', 'drove_into_side')))
    print('\nP4L shelf hits: total | next to the middle shelf on the -y side (|x| < 1.5, y < 0) | same on the +y side')
    for n in MAIN + ['it1600_canon', 'it1600_mirror', 'it2000_canon', 'it2000_mirror']:
        F = row(P4L, n)[1]['shelf_final_xy']
        print(f'   {n} | {len(F)} | {sum(abs(x) < 1.5 and y < 0 for x, y in F)} | {sum(abs(x) < 1.5 and y > 0 for x, y in F)}')
