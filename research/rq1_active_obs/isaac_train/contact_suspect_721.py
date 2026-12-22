"""RQ1 7.21: suspected but unscored contact in existing evaluations (host, reads episodes.json only; no score changes).

Successful held-out episodes whose minimum drone-centre distance to an unpadded shelf / box surface is < 0.27 m
(Hummingbird horizontal collider radius; scoring pads by 0.20 m). SUSPECTED contact only: 0.27 m holds in the
horizontal plane, so depending on direction and height the airframe need not have touched.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = 0.27
rows = []
for tag, pattern in (('7.17 h240 (filter)', 'runs_best/s1_yaw_h240_rstp_safe_s{}_eval'),
                     ('7.18.4 h240', 'runs_best/s1_yaw_h240_rstp_nofilter_s{}_eval'),
                     ('7.18.4 h240 + filter', 'runs_best/s1_yaw_h240_rstp_nofilter_s{}_fs_eval'),
                     ('7.19.1 h044', 'runs_final/s1_yaw_h044_rstp_s{}_eval'),
                     ('7.19.1 h044 + filter', 'runs_final/s1_yaw_h044_rstp_s{}_fs_eval'),
                     ('7.21 sec.4 h240 canon', 'runs_lock/c7184_h240_s{}_canon_eval'),
                     ('7.21 sec.4 h240 mirror', 'runs_lock/c7184_h240_s{}_mirror_eval')):
    for s in range(3):
        eps = [e for e in json.loads((HERE / pattern.format(s) / 'episodes.json').read_text())
               if e['set'] == 'heldout' and e['cond'] == 'normal']
        ok = [e for e in eps if e['outcome'] == 'success']
        st, dy = [e['min_static_m'] < R for e in ok], [e['min_dynamic_m'] < R for e in ok]
        rows.append(dict(model=tag, seed=s, n=len(eps), success=len(ok), static=sum(st), dynamic=sum(dy),
                         either=sum(a or b for a, b in zip(st, dy))))
for r in rows:
    p = lambda k: f"{r[k]} ({100 * r[k] / r['success']:.1f}%)"
    print(f"| {r['model']} | {r['seed']} | {r['success']}/{r['n']} | {p('static')} | {p('dynamic')} | {p('either')} |")
