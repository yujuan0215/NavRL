"""Stress test the 2D rule screen with measured Hummingbird parameters.

This remains a kinematic proxy, not an Isaac Sim physics evaluation.
"""
import csv
import json
from pathlib import Path
from rules import evaluate


def main():
    out=Path('results/calibrated_proxy');out.mkdir(parents=True,exist_ok=True)
    summary={}
    for split in ('test','timing_holdout','geometry_holdout'):
        summary[split]={}
        for kind in ('forward','scan','sham','conditional_scan','conditional_sham','blind_wait'):
            rows=evaluate(kind,1024,20000,split,calibration_path='calibration.json')
            with (out/f'{split}_{kind}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            summary[split][kind]=dict(success=sum(r['success'] for r in rows)/len(rows),
                                       collision=sum(r['collision'] for r in rows)/len(rows),
                                       duration_s=sum(r['duration_s'] for r in rows)/len(rows))
            print(split,kind,summary[split][kind],flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':main()
