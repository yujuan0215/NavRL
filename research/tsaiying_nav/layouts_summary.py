"""Table of one `run_layouts.sh eval` directory: success and failure counts per scene, from the shared runner's episodes.json."""
import json
import sys
from pathlib import Path

KEYS = (('shelf', 'static_obstacle_collision'), ('cube', 'scripted_dynamic_obstacle_collision'), ('UAV', 'uav_to_uav_collision'),
        ('bounds', 'out_of_bounds'), ('timeout', 'timeout'))
rows = {}
for f in sorted(Path(sys.argv[1]).glob('*/run/episodes.json')):
    ep = json.loads(f.read_text())
    rows[f.parts[-3]] = dict(n=len(ep), success=sum(bool(e['mission_success']) for e in ep), **{k: sum(bool(e[v]) for e in ep) for k, v in KEYS})
print('| scene | success | ' + ' | '.join(k for k, _ in KEYS) + ' |\n|---|---|' + '---|' * len(KEYS))
for name, r in rows.items():
    print(f"| {name} | {r['success']}/{r['n']} | " + ' | '.join(str(r[k]) for k, _ in KEYS) + ' |')
held = [r for n, r in rows.items() if n in ('s1_h0', 's1_h1', 's1_h2', 's1_h3')]
if held:
    print(f"\nunseen warehouses together: {sum(r['success'] for r in held)}/{sum(r['n'] for r in held)}")
(Path(sys.argv[1]) / 'summary.json').write_text(json.dumps(rows, indent=1))
