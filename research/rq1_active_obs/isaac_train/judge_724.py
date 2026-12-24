"""RQ1 7.24 pre-registered rules (RESULTS.md 7.24.2 / 7.24.3), hit table and status file. Host only.
  judge_724.py seed0 RUNS      seed-0 gate on held-out 200          exit 0 go on with seeds 1, 2 | 3 stop | other: error
  judge_724.py final RUNS      three-seed verdict on the final set  exit 0 pass | 3 not passed | other: error
  judge_724.py hits RUNS DIR.. hits on boxes 0 / 1 by junction
  judge_724.py status RUNS STATE   rewrites RUNS/STATUS_724.md from what is on disk"""
import json
import os
import sys
import time
from pathlib import Path

P4L, P1 = 's1_pyawg4_h044_rstp_lock2400_sym_jitter_s', 's1_pyawg4_h044_rstp_lock_s'
MIDY = {'-0.3': 'midy_m0.3', '-0.2': 'midy_m0.2', '-0.1': 'midy_m0.1', '0.0': 'midy_p0.0', '+0.1': 'canon', '+0.2': 'midy_p0.2', '+0.3': 'midy_p0.3'}
BOB = {'canon_bob': 'canon_bob', 'mirror_bob': 'mirror_bob'}
EPS = 1e-9
load = lambda p: json.loads(Path(p).read_text())


def official(root, d, key):
    return load(Path(root) / d / 'summary.json')[key]['success_official']


def seed0(root):
    n = P4L + '0'
    r = {k: official(root, f'{n}_{k}_eval', 'heldout/normal') for k in ('canon', 'mirror')}
    wide = total = 0
    side = {}
    for y, name in MIDY.items():
        E = [e for e in load(Path(root) / f'{n}_{name}_eval' / 'episodes.json') if e['set'] == 'heldout' and e['cond'] == 'normal']
        assert len(E) == 200
        l, q = (sum(e['mid_pass'] == s for e in E) for s in ('left', 'right'))
        side[y] = dict(left=l, right=q, not_passed=200 - l - q)
        if float(y):
            wide += q if float(y) > 0 else l
            total += l + q
    mean = (r['canon'] + r['mirror']) / 2
    checks = {'a. mean of canon and mirror >= 85%': mean >= .85 - EPS, 'b. wider side >= 95% of passes (y != 0)': total > 0 and wide / total >= .95 - EPS}
    return dict(rule='seed 0, held-out 200', official=r, mean=mean, wider_side=dict(n=wide, of=total, frac=wide / max(total, 1)), sides=side,
                checks=checks, passed=all(checks.values()))


def final(root):
    out = dict(rule='three seeds, final set 30000-30399', per_seed={}, mean={})
    for model, pre, names in (('P4L', P4L, {**MIDY, 'mirror': 'mirror', **BOB}), ('P1', P1, {**MIDY, 'mirror': 'mirror'})):
        per = {k: [official(root, f'{pre}{s}_final_{d}_eval', 'final/normal') for s in range(3)] for k, d in names.items()}
        per['canon'] = per['+0.1']
        out['per_seed'][model], out['mean'][model] = per, {k: sum(v) / 3 for k, v in per.items()}
    m = out['mean']['P4L']
    checks = {f'a. {k} >= 85%': m[k] >= .85 - EPS for k in ('canon', 'mirror')}
    checks.update({f'b. y {y} >= 80%': m[y] >= .80 - EPS for y in MIDY if float(y)})
    checks.update({f'c. bob_flip {k} <= 10 points': abs(m[k] - m[k + '_bob']) <= .10 + EPS for k in ('canon', 'mirror')})
    out.update(checks=checks, passed=all(checks.values()), y0_reported_only=m['0.0'])
    return out


def hits(root, dirs):
    """Hits on the cross-aisle boxes: box 0 = junction x ~ -2, box 1 = junction x ~ +2."""
    med = lambda v: sorted(v)[len(v) // 2] if v else None
    out = {}
    for d in dirs:
        E = [e for e in load(Path(root) / d / 'episodes.json') if e['cond'] == 'normal' and e['set'] in ('heldout', 'final')]
        out[d] = {}
        for b, x in ((0, 'x=-2'), (1, 'x=+2')):
            H = [e['hit'] for e in E if e.get('hit') and e['box_index'] == b]
            seen = [h['visible_s'] for h in H]
            out[d][x] = dict(hits=len(H), episodes=len(E), kind={k: sum(h['kind'] == k for h in H) for k in ('stopped', 'swept', 'drove_into_side')},
                             visible_s=dict(median=med(seen), zero=sum(v == 0 for v in seen), lt_0p5=sum(v < .5 for v in seen), lt_1p0=sum(v < 1. for v in seen)),
                             drone_speed_median=med([h['drone_speed'] for h in H]), drone_speed_0p5s_median=med([h['speed_0p5s'] for h in H]),
                             box_speed_median=med([h['box_speed'] for h in H]),
                             each=[dict(seed=e['seed'], kind=e['hit']['kind'], **{k: round(e['hit'][k], 2) for k in ('visible_s', 'drone_speed', 'box_speed', 'speed_0p5s')})
                                   for e in E if e.get('hit') and e['box_index'] == b])
    return out


def status(root, state):
    root = Path(root)
    alive = state != 'dead'
    sf = root / '.state_724'
    if alive and state != '-':
        sf.write_text(state)
    now = sf.read_text() if sf.exists() else '?'
    lines = ['# RQ1 7.24 狀態', '', f"更新時間：{time.strftime('%Y-%m-%d %H:%M:%S')}", '',
             f'目前步驟：{now}', '', f"佇列：{'執行中' if alive else '**已不在執行**（若目前步驟不是「完成」或「停止」，就是中途中斷；重跑 run_724.sh 會接續）'}", '', '## 訓練', '']
    for s in range(3):
        for f in sorted(root.glob(f'{P4L}{s}/*/env_log.jsonl')):
            L = [json.loads(x) for x in open(f)]
            if L:
                w, k = L[-50:], [r['succ'] for r in L[-50:] if r['succ'] is not None]
                rate = (w[-1]['wall'] - w[0]['wall']) / max(len(w) - 1, 1)
                lines.append(f"- 種子 {s}：{len(L)} / 2400 次迭代，最近 50 次訓練成功率 {100 * sum(k) / max(len(k), 1):.1f}%，每次 {rate:.1f} 秒，"
                             f"剩約 {(2400 - len(L)) * rate / 3600:.1f} 小時，紀錄時間 {time.strftime('%m-%d %H:%M', time.localtime(f.stat().st_mtime))}")
    lines += ['', '## 評估（正式成功率）', '', '| 評估 | 成功率 | 回合數 |', '|---|---|---|']
    ds = [d for p in (P4L, P1) for d in root.glob(f'{p}[012]_*') if d.is_dir() and (p == P4L or '_final_' in d.name)]
    for d in sorted(ds, key=lambda d: d.stat().st_mtime):
        try:
            if (d / 'lock_summary.json').exists():
                v = load(d / 'lock_summary.json')
                lines.append(f"| {d.name} | {100 * v['success_official']:.1f}% | {v['n']} |")
            elif (d / 'summary.json').exists() and not d.name.endswith('_shared'):
                S = load(d / 'summary.json')
                for k in ('heldout/normal', 'heldout/no_look', 'final/normal'):
                    if k in S:
                        lines.append(f"| {d.name} {k} | {100 * S[k]['success_official']:.1f}% | {S[k]['n']} |")
        except (OSError, ValueError, KeyError) as e:
            lines.append(f'| {d.name} | 讀取失敗 {e!r} | |')
    for f in ('judge_724_seed0.json', 'judge_724_final.json'):
        if (root / f).exists():
            j = load(root / f)
            lines += ['', f"## 判定：{j['rule']} → {'通過' if j['passed'] else '沒通過'}", ''] + [f"- {'過' if v else '**沒過**'}：{k}" for k, v in j['checks'].items()]
    log = root / 'run_724.out'
    lines += ['', '## 佇列紀錄（最後 30 行）', '', '```'] + (log.read_text().splitlines()[-30:] if log.exists() else []) + ['```', '']
    tmp = root / f'.status_724.{os.getpid()}'
    tmp.write_text('\n'.join(lines))
    tmp.replace(root / 'STATUS_724.md')


if __name__ == '__main__':
    mode, root = sys.argv[1:3]
    if mode == 'status':
        status(root, sys.argv[3])
    elif mode == 'hits':
        print(json.dumps(hits(root, sys.argv[3:]), indent=1))
    else:
        res = dict(seed0=seed0, final=final)[mode](root)
        (Path(root) / f'judge_724_{mode}.json').write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        sys.exit(0 if res['passed'] else 3)
