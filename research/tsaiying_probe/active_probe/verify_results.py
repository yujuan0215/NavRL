"""Check complete experiment coverage, paired scenarios and finite checkpoints."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import torch

root=Path(__file__).resolve().parent
results=root/'results'
rows=list(csv.DictReader((results/'eval/episodes.csv').open()))
counts=Counter((r['controller'],r['sensing']) for r in rows)
assert len(counts)==42 and set(counts.values())=={128},counts
assert len(rows)==5376
for r in rows:
    assert sum(float(r[k]) for k in ['success','collision','timeout'])==1,r
reference=None
for path in sorted((results/'eval').glob('*_traces.json')):
    tr=json.loads(path.read_text())
    assert len(tr)==128
    initial=[(t['pos'][0],t['obstacle'][0]) for t in tr]
    if reference is None:reference=initial
    assert initial==reference,('Unpaired scenarios',path)
    assert all(t.get('outcome') in ['success','collision','timeout'] for t in tr)
checkpoints=[]
for path in sorted(results.glob('*_s[012]/policy.pt')):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    assert ck['steps']==1048576
    assert all(torch.isfinite(v).all() for v in ck['model'].values())
    checkpoints.append(dict(path=str(path.relative_to(root)),steps=ck['steps'],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
assert len(checkpoints)==9
report=dict(passed=True,episode_count=len(rows),controller_condition_groups=len(counts),
    episodes_per_group=128,training_transitions=9*1048576,
    paired_initial_scenarios=True,finite_checkpoints=checkpoints,
    torch_version=torch.__version__)
(results/'verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='finite_checkpoints'},indent=2))
