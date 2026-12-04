"""Choose a qualitative replay with informative events; keep every case in evaluation."""
import csv
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
with (folder/'episodes.csv').open() as file:
    rows = list(csv.DictReader(file))
paired = {(r['condition'],r['case']):r for r in rows}


def rank(row):
    case = row['case']
    trace = json.loads((folder/f'opaque_{case}.json').read_text())['trace']
    before = [s for s in trace if s['pos'][0] < -2.0]
    viewpoint = any(s['visible'][0] and s['viewpoint'][0] for s in before)
    turned = any(s['visible'][0] and s['yaw_reveal'][0] for s in before)
    changed = any(row['success'] != paired[condition,case]['success']
                  for condition in ('no_side','fixed_yaw'))
    return (int(row['success']), viewpoint, turned, changed, bool(row['first_brake_s']),
            bool(row.get('first_crossing_visible_s')), -int(case))


print(max((r for r in rows if r['condition']=='opaque'), key=rank)['case'])
