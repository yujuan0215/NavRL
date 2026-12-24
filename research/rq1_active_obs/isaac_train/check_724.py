"""RQ1 7.24: did the lock2400 PPO settings take effect? Host: check_724.py RUN_DIR -> exit 0 only if every item holds.
Checks the entropy function, rq1_train.json (gamma, ent_start / ent_stop / ent_end, logstd_project) and every line of
env_log.jsonl (gamma, entropy coefficient of that iteration, std present, logstd inside the projection range)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_ppo  # noqa: E402


def read(name):
    rows = [x.split('#')[0].split(':') for x in (HERE / f'config/rq1_ppo/{name}.yaml').read_text().splitlines()]
    d = {r[0].strip(): r[1].strip() for r in rows if len(r) == 2 and r[0].strip()}
    return SimpleNamespace(**{k: v if k == 'name' else float(v) for k, v in d.items()})


def main(run):
    new, near = read('lock2400'), lambda a, b: abs(a - b) < 1e-9
    ent = {i: s1_ppo.ent_at(i, new) for i in (0, 1199, 1800, 2399)}
    m = json.loads((run / 'rq1_train.json').read_text())
    p = m['ppo']
    L = [json.loads(x) for x in open(next(run.glob('*/env_log.jsonl')))]
    ok = {
        'lock.yaml values unchanged': vars(read('lock')) == dict(name='lock', gamma=.997, ent_start=800, ent_stop=1600, ent_end=.001,
                                                                 logstd_min=-3, logstd_max=-.5),
        'ent_at(0) = ent_at(1199) = 0.01': near(ent[0], .01) and near(ent[1199], .01),
        'ent_at(1800) ~ 0.0055': abs(ent[1800] - .0055) < 1e-5, 'ent_at(2399) = 0.001': near(ent[2399], .001),
        'json schedule lock2400, gamma 0.997': p['schedule'] == 'lock2400' and p['gamma'] == .997,
        'json ent_start / ent_stop / ent_end': (p.get('ent_start'), p.get('ent_stop'), p.get('ent_end')) == (1200, 2400, .001),
        'json logstd_project [-3, -0.5]': p.get('logstd_project') == [-3.0, -.5],
        'log gamma 0.997 every iteration': all(r.get('gamma') == .997 for r in L),
        'log ent_coef as ent_at(it) every iteration': all(near(r.get('ent_coef', 0), s1_ppo.ent_at(r['it'], new)) for r in L),
        'log std (3 values) every iteration': all(len(r.get('std') or []) == 3 for r in L),
        'log logstd within [-3, -0.5]': all(-3 - 1e-6 <= v <= -.5 + 1e-6 for r in L for v in r['logstd']),
    }
    print(json.dumps(dict(run=run.name, iterations=len(L), ent_at=ent, checks=ok), indent=1))
    return all(ok.values())


if __name__ == '__main__':
    sys.exit(0 if main(Path(sys.argv[1])) else 1)
