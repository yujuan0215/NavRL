"""RQ1 7.23 pass rule of P4 (pre-registered, RESULTS.md 7.23.4). Host: judge_723.py RUNS_DIR NAME -> exit 0 pass, 3 fail."""
import json
import sys
from pathlib import Path

MID = ('m0.3', 'm0.2', 'm0.1', 'p0.0', 'p0.2', 'p0.3')          # +0.1 = canon


def main(root, name):
    off = lambda d: json.loads((Path(root) / d / 'summary.json').read_text())['heldout/normal']['success_official']
    r = {k: off(f'{name}_{k}_eval') for k in ('canon', 'mirror', 'canon_bob', 'mirror_bob')}
    mid = {k: off(f'{name}_midy_{k}_eval') for k in MID}
    mid['p0.1'] = r['canon']
    eps = 1e-9
    checks = {'canon >= 85%': r['canon'] >= .85 - eps, 'mirror >= 85%': r['mirror'] >= .85 - eps,
              **{f'y {k} >= 80%': v >= .80 - eps for k, v in sorted(mid.items()) if k != 'p0.0'},
              'bob_flip canon <= 10 points': abs(r['canon'] - r['canon_bob']) <= .10 + eps,
              'bob_flip mirror <= 10 points': abs(r['mirror'] - r['mirror_bob']) <= .10 + eps}
    out = dict(name=name, official=r, mid_y=mid, y0_reported_only=mid['p0.0'], checks=checks, passed=all(checks.values()))
    (Path(root) / f'{name}_judge.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0 if out['passed'] else 3


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
