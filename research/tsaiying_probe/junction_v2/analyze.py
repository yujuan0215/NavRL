"""Validate paired scenarios and summarize v2 rules and learned controllers."""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path
import numpy as np
from geometry import DEFAULT_LAYOUT

ROOT=Path('results')
SPLITS=('test','timing_holdout','geometry_holdout')
RULES=('forward','scan','sham','conditional_scan','conditional_sham','slow','blind_wait')
SENSING=('opaque','transparent','panoramic','no_early','no_side','fixed_yaw',
         'timing_holdout','geometry_holdout')
METHODS=('ppo','grpo','gr2po')


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def initial_key(r):
    return tuple(round(float(r[k]),5) for k in ('prior','direction','present','speed','cross_time','gap_shift','lane_shift','initial_obstacle_y'))


def summarize(rows):
    n=len(rows)
    first=[float(r['first_visible_s']) for r in rows if r['first_visible_s']]
    brake=[float(r['brake_distance_m']) for r in rows if r.get('brake_distance_m')]
    yaw=[float(r['mean_pre_yaw_abs']) for r in rows]
    scan=[int(r['scan_steps'])>0 for r in rows] if rows[0].get('scan_steps') is not None else None
    return dict(n=n,success=sum(int(r['success']) for r in rows)/n,
                collision=sum(int(r['collision']) for r in rows)/n,
                timeout=sum(int(r['timeout']) for r in rows)/n,
                duration_s=st.mean(float(r['duration_s']) for r in rows),
                yaw_deg=st.mean(yaw)*180/math.pi,
                scan_episode_rate=st.mean(scan) if scan is not None else None,
                first_visible_s=st.mean(first) if first else None,
                brake_distance_m=st.mean(brake) if brake else None)


def main():
    root=ROOT
    layout_hash=hashlib.sha256(DEFAULT_LAYOUT.read_bytes()).hexdigest()
    rule_summary=json.loads((root/'rules_summary.json').read_text())
    assert rule_summary['layout_sha256']==layout_hash
    rules={}
    for split in SPLITS:
        rules[split]={}
        for name in RULES:
            rr=read(root/f'rule_{split}_{name}.csv')
            assert len(rr)==1024 and [int(r['episode']) for r in rr]==list(range(1024))
            rules[split][name]=rr
        base=rules[split]['forward']
        for i in range(1024):
            assert all(initial_key(rules[split][name][i])==initial_key(base[i]) for name in RULES)
    learning={}
    for method in METHODS:
        learning[method]={}
        for seed in (0,1,2):
            p=root/f'{method}_s{seed}'/'eval.csv'
            rr=read(p)
            assert len(rr)==8*1024,(p,len(rr))
            learning[method][seed]={}
            for sense in SENSING:
                sub=sorted((r for r in rr if r['sensing']==sense),key=lambda x:int(x['episode']))
                assert len(sub)==1024 and [int(r['episode']) for r in sub]==list(range(1024))
                split=sense if sense in SPLITS else 'test'
                assert all(initial_key(sub[i])==initial_key(rules[split]['forward'][i]) for i in range(1024))
                learning[method][seed][sense]=sub
    report=dict(layout_sha256=layout_hash,rules={},learned={},paired={})
    for split in SPLITS:
        report['rules'][split]={name:summarize(rules[split][name]) for name in RULES}
        report['paired'][split]={}
        for comp in ('forward','sham','conditional_sham','blind_wait'):
            scan=rules[split]['conditional_scan']
            other=rules[split][comp]
            diff=np.array([int(a['success'])-int(b['success']) for a,b in zip(scan,other)])
            rng=np.random.default_rng(987)
            sample=diff[rng.integers(0,len(diff),(4000,len(diff)))].mean(-1)
            report['paired'][split]['conditional_scan_minus_'+comp]=dict(
                difference=float(diff.mean()),better=int((diff>0).sum()),worse=int((diff<0).sum()),
                bootstrap_95pct=[float(x) for x in np.quantile(sample,[.025,.975])])
    for method in METHODS:
        report['learned'][method]={}
        for sense in SENSING:
            vals=[summarize(learning[method][seed][sense]) for seed in (0,1,2)]
            report['learned'][method][sense]=dict(
                success_mean=st.mean(v['success'] for v in vals),
                success_sd=st.stdev(v['success'] for v in vals),
                duration_mean=st.mean(v['duration_s'] for v in vals),
                yaw_deg_mean=st.mean(v['yaw_deg'] for v in vals),
                seeds=vals)
        report['learned'][method]['opaque_by_risk']={}
        for risk,cond in [('high',lambda r:float(r['prior'])>.5),('low',lambda r:float(r['prior'])<.5)]:
            vals=[summarize([r for r in learning[method][seed]['opaque'] if cond(r)]) for seed in (0,1,2)]
            report['learned'][method]['opaque_by_risk'][risk]=dict(
                success_mean=st.mean(v['success'] for v in vals),
                yaw_deg_mean=st.mean(v['yaw_deg'] for v in vals),
                scan_episode_rate_mean=st.mean(v['scan_episode_rate'] for v in vals),
                seeds=vals)
        report['learned'][method]['opaque_by_context']={}
        contexts={
            'high_present_north':lambda r:float(r['prior'])>.5 and int(r['present']) and float(r['direction'])>0,
            'high_present_south':lambda r:float(r['prior'])>.5 and int(r['present']) and float(r['direction'])<0,
            'high_empty':lambda r:float(r['prior'])>.5 and not int(r['present']),
            'low_present':lambda r:float(r['prior'])<.5 and int(r['present']),
            'low_empty':lambda r:float(r['prior'])<.5 and not int(r['present']),
        }
        for name,cond in contexts.items():
            vals=[summarize([r for r in learning[method][seed]['opaque'] if cond(r)]) for seed in (0,1,2)]
            report['learned'][method]['opaque_by_context'][name]=dict(
                n=vals[0]['n'],success_mean=st.mean(v['success'] for v in vals),
                yaw_deg_mean=st.mean(v['yaw_deg'] for v in vals),
                scan_episode_rate_mean=st.mean(v['scan_episode_rate'] for v in vals),
                first_visible_s_mean=st.mean(v['first_visible_s'] for v in vals if v['first_visible_s'] is not None)
                  if any(v['first_visible_s'] is not None for v in vals) else None,
                brake_distance_m_mean=st.mean(v['brake_distance_m'] for v in vals if v['brake_distance_m'] is not None)
                  if any(v['brake_distance_m'] is not None for v in vals) else None)
    (root/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    for split in SPLITS:
        print('RULE',split,{name:round(report['rules'][split][name]['success'],3) for name in RULES})
        print('PAIRED',split,report['paired'][split]['conditional_scan_minus_conditional_sham'])
    for method in METHODS:
        print('LEARNED',method,{s:round(report['learned'][method][s]['success_mean'],3) for s in SENSING},
              'risk yaw', {k:round(v['yaw_deg_mean'],1) for k,v in report['learned'][method]['opaque_by_risk'].items()})


if __name__=='__main__':main()
