import csv
import hashlib
import json
from pathlib import Path
from env import DEFAULT_LAYOUT
from rules import evaluate


def main():
    out=Path('results');out.mkdir(exist_ok=True)
    summary={}
    for split in ('test','timing_holdout','geometry_holdout'):
        summary[split]={}
        for kind in ('forward','scan','sham','conditional_scan','conditional_sham','slow','blind_wait'):
            rows=evaluate(kind,1024,20000,split)
            with (out/f'rule_{split}_{kind}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            high=[r for r in rows if r['prior']>.5]
            low=[r for r in rows if r['prior']<.5]
            summary[split][kind]=dict(success=sum(r['success'] for r in rows)/len(rows),
                collision=sum(r['collision'] for r in rows)/len(rows),
                duration_s=sum(r['duration_s'] for r in rows)/len(rows),
                high_success=sum(r['success'] for r in high)/len(high),
                low_success=sum(r['success'] for r in low)/len(low),
                high_yaw=sum(r['mean_pre_yaw_abs'] for r in high)/len(high),
                low_yaw=sum(r['mean_pre_yaw_abs'] for r in low)/len(low))
    summary['layout_sha256']=hashlib.sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()
    (out/'rules_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
