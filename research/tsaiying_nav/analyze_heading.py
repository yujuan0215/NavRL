"""Heading analysis of HEAD_LOG files (run_rq1_multi_docker.sh, HEAD_LOG=1): python3 analyze_heading.py DIR [DIR ...]
Each DIR holds head.jsonl and run/episodes.json. FOV = +-80 deg, range 4 m (benchmark/config/sensor/reference.yaml)."""
import json
import math
import statistics as st
import sys
from pathlib import Path

FOV = 80.0
wrap = lambda a: (a + 180) % 360 - 180
deg = lambda y, x: math.degrees(math.atan2(y, x))
for d in map(Path, sys.argv[1:]):
    eps = json.loads((d / 'run/episodes.json').read_text())
    eps = eps if isinstance(eps, list) else eps['episodes']
    runs, last = [], 1e9
    for line in (d / 'head.jsonl').open():
        r = json.loads(line)
        if r['t'] <= last:
            runs.append([])
        runs[-1].append(r); last = r['t']
    assert len(runs) == len(eps), (d, len(runs), len(eps))
    ang, move, yaws, rate, hits = [], [0] * 4, [], [], []
    for e, run in zip(eps, runs):
        for r in run:
            for i, v in enumerate(r['vel']):
                yaw = math.degrees(r['yaw'][i]); yaws.append(abs(yaw)); rate.append(abs(r['w'][i]))
                if math.hypot(*v[:2]) > 0.2:
                    m = deg(v[1], v[0]); ang.append(abs(wrap(m - yaw))); move[int(((m + 45) % 360) // 90)] += 1
        if e['scripted_dynamic_obstacle_collision']:
            def nearest(r):
                k = min(range(len(r['box'])), key=lambda j: math.dist(r['box'][j], r['pos'][0]))
                p, b = r['pos'][0], r['box'][k]
                rel = (b[0] - p[0], b[1] - p[1])
                seen = any(abs(s[0] - rel[0]) < .1 and abs(s[1] - rel[1]) < .1 for s in r['seen'][0])
                return k, rel, seen
            r = run[-1]; k, rel, seen = nearest(r); n = 0
            for q in reversed(run):
                p, b = q['pos'][0], q['box'][k]; w = (b[0] - p[0], b[1] - p[1])
                if any(abs(s[0] - w[0]) < .1 and abs(s[1] - w[1]) < .1 for s in q['seen'][0]) != seen:
                    break
                n += 1
            v = r['vel'][0]; yaw = math.degrees(r['yaw'][0])
            hits.append(dict(seed=e['seed'], box=k, at=[round(x, 1) for x in r['pos'][0][:2]], yaw=round(yaw),
                             box_bearing=round(wrap(deg(rel[1], rel[0]) - yaw)), seen=seen, for_s=round(n * 6 / 62, 1),
                             speed=round(math.hypot(*v[:2]), 2), box_speed=round(math.hypot(*r['bvel'][k][:2]), 2)))
    q = sorted(ang); n = len(q)
    ok = sum(e['mission_success'] for e in eps); c = len(hits); to = sum(e['timeout'] for e in eps)
    print(f"== {d.name}: ok {ok}/{len(eps)} cube {c} timeout {to} shelf {sum(e['static_obstacle_collision'] for e in eps)} "
          f"uav {sum(e['uav_to_uav_collision'] for e in eps)} oob {sum(e['out_of_bounds'] for e in eps)}")
    print(f"   angle(vel,heading) median {st.median(q):.0f} p90 {q[int(.9 * n)]:.0f} | <=30deg {sum(a <= 30 for a in q) / n:.0%} "
          f"| >{FOV:.0f}deg (moving out of view) {sum(a > FOV for a in q) / n:.0%} | move +x/+y/-x/-y "
          + '/'.join(f'{m / sum(move):.0%}' for m in move)
          + f" | |yaw| median {st.median(yaws):.0f} max {max(yaws):.0f} | |yaw cmd| mean {st.mean(rate):.2f} rad/s")
    for h in hits:
        print('  ', h)
