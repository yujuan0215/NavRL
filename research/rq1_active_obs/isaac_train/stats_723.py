"""RQ1 7.23.5 statistics (sides, success after passing the middle box, boxes hit) from the committed results/7.23.json;
no server files needed.   python3 stats_723.py"""
import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parent / 'results/7.23.json').read_text())['evaluations']
P4, P1 = 's1_pyawg4_h044_rstp_lock_sym_jitter_s0', 's1_pyawg4_h044_rstp_lock_s0'
ROWS = {'P4': [(-.3, P4 + '_midy_m0.3_eval'), (-.2, P4 + '_midy_m0.2_eval'), (-.1, P4 + '_midy_m0.1_eval'), (0., P4 + '_midy_p0.0_eval'),
               (.1, P4 + '_canon_eval'), (.2, P4 + '_midy_p0.2_eval'), (.3, P4 + '_midy_p0.3_eval')],
        'P1': [(-.3, P1 + '_midy_m0.3_eval'), (-.2, P1 + '_midy_m0.2_eval'), (-.1, P1 + '_midy_m0.1_eval'), (0., P1 + '_midy_p0.0_eval'),
               (.1, 'chk723c_p1_canon'), (.2, P1 + '_midy_p0.2_eval'), (.3, P1 + '_midy_p0.3_eval')]}
for model, rows in ROWS.items():
    tot = dict(passes=0, wrong_side=0, success_after_pass=0, cross_boxes=0, middle_box=0, episodes=0)
    print(model, '| y | left | right | not passed | success after passing | hits: box 0, 1 | box 2 | box 3, 4 |')
    for y, d in rows:
        e = R[d]['episodes']['heldout/normal']
        o, m, b = e['outcome_per_seed'], e['mid_pass_per_seed'], e['box_index']
        left, right = m.count('L'), m.count('R')
        good = sum(a == 'S' and c != '-' for a, c in zip(o, m))
        cross, mid, side = (sum(b.get(i, 0) for i in k) for k in (('0', '1'), ('2',), ('3', '4')))
        n = left + right
        print(f'   | {y:+.1f} | {left} | {right} | {m.count("-")} | {good}/{n}' + (f' = {100 * good / n:.1f}%' if n else '') + f' | {cross} | {mid} | {side} |')
        if y:                                   # wider side: right (-y) for y > 0, left (+y) for y < 0
            for k, v in dict(passes=n, wrong_side=left if y > 0 else right, success_after_pass=good, cross_boxes=cross, middle_box=mid,
                             episodes=len(o)).items():
                tot[k] += v
    print('   total over y != 0:', tot, f"success after passing {100 * tot['success_after_pass'] / max(tot['passes'], 1):.1f}%")
print('boxes 0, 1 hit at y = +0.1, +0.2, +0.3:', {k: sum(R[d]['episodes']['heldout/normal']['box_index'].get(i, 0) for y, d in r if y > 0 for i in '01')
                                                  for k, r in ROWS.items()})
