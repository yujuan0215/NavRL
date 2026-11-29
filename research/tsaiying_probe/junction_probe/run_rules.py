import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from env import DEFAULT_LAYOUT
from rules import evaluate_rules


def main():
    out=Path('results');out.mkdir(exist_ok=True)
    rows=evaluate_rules(DEFAULT_LAYOUT,256,20000,'cpu')
    stress=evaluate_rules(DEFAULT_LAYOUT,256,20000,'cpu',jitter_span=1.5)
    with (out/'rules_eval.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'rules_stress_eval.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=stress[0]);w.writeheader();w.writerows(stress)
    groups=defaultdict(list)
    for r in rows:groups[r['rule']].append(r)
    summary={k:dict(success=sum(x['success'] for x in v)/len(v),collision=sum(x['collision'] for x in v)/len(v),
                    timeout=sum(x['timeout'] for x in v)/len(v),mean_duration_s=sum(x['duration_s'] for x in v)/len(v))
             for k,v in groups.items()}
    summary['source_layout_sha256']=hashlib.sha256(Path(DEFAULT_LAYOUT).read_bytes()).hexdigest()
    summary['stress_timing']={k:dict(success=sum(x['success'] for x in stress if x['rule']==k)/256,
                                      collision=sum(x['collision'] for x in stress if x['rule']==k)/256)
                              for k in groups}
    (out/'rules_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
