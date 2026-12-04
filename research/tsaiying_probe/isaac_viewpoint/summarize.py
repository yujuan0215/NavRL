"""Validate the paired cases and report task outcomes and visibility timing."""
import csv
import json
from pathlib import Path
import statistics
import sys

folder = Path(sys.argv[1])
with (folder/'episodes.csv').open() as file:
    rows = list(csv.DictReader(file))
groups = {key: {} for key in ('opaque', 'no_side', 'fixed_yaw')}
for row in rows:
    assert sum(int(row[key]) for key in ('success','collision','timeout')) == 1, row
    group = groups[row['condition']]
    assert row['case'] not in group, row
    group[row['case']] = row
cases = groups['opaque'].keys()
assert cases and all(group.keys() == cases for group in groups.values())
report = {}
for condition, group in groups.items():
    result = {key:sum(int(row[key]) for row in group.values())
              for key in ('success','collision','timeout')}
    for key in ('first_visible_s','first_crossing_visible_s','first_brake_s'):
        times = [float(row[key]) for row in group.values() if row.get(key)]
        result[key] = dict(count=len(times), mean=statistics.mean(times) if times else None)
    result['cases'] = len(cases)
    result['changed_outcome_cases'] = [case for case in cases
        if group[case]['success'] != groups['opaque'][case]['success']]
    for flag in ('viewpoint','yaw_reveal'):
        result[flag+'_cases'] = []
        for case in cases:
            trace = json.loads((folder/f'{condition}_{case}.json').read_text())['trace']
            for sample in trace:
                if any(seen and needed for seen, needed in zip(sample['visible'], sample[flag])):
                    result[flag+'_cases'].append(dict(case=case,t=sample['t'],pos=sample['pos']))
                    break
    report[condition] = result
(folder/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
