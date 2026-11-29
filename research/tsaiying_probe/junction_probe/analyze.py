"""Aggregate fixed 256-episode paired evaluations; no training-curve substitution."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    root=Path('results')
    rule=rows(root/'rules_eval.csv')
    assert len(rule)==5*256
    out={'rules':{},'learned':{},'paired_rule_differences':{}}
    for name in ('forward','scan','sham','slow','blind_wait'):
        rr=[r for r in rule if r['rule']==name]
        assert len(rr)==256 and len({int(r['episode']) for r in rr})==256
        out['rules'][name]=dict(success_rate=statistics.mean(int(r['success']) for r in rr),
                                collision_rate=statistics.mean(int(r['collision']) for r in rr),
                                mean_duration_s=statistics.mean(float(r['duration_s']) for r in rr))
    byname={name:{int(r['episode']):r for r in rule if r['rule']==name} for name in out['rules']}
    for i in range(256):
        y=float(byname['forward'][i]['initial_obstacle_y'])
        assert all(abs(float(byname[name][i]['initial_obstacle_y'])-y)<1e-6 for name in byname)
    for comp in ('forward','sham','slow','blind_wait'):
        diff=[int(byname['scan'][i]['success'])-int(byname[comp][i]['success']) for i in range(256)]
        out['paired_rule_differences'][f'scan_minus_{comp}']=dict(mean=sum(diff)/256,better=sum(x>0 for x in diff),worse=sum(x<0 for x in diff))
    for method in ('ppo','grpo','gr2po'):
        paths=sorted(root.glob(f'{method}_s*/eval.csv'))
        out['learned'][method]={}
        for p in paths:
            rr=rows(p)
            assert len(rr)==6*256,(p,len(rr))
            seed=int(p.parent.name.split('_s')[-1])
            out['learned'][method][seed]={}
            for sensing in ('opaque','transparent','no_early','no_side','fixed_yaw','stress_timing'):
                sub=[r for r in rr if r['sensing']==sensing]
                assert len(sub)==256
                if sensing!='stress_timing':
                    for r in sub:
                        assert abs(float(r['initial_obstacle_y'])-float(byname['forward'][int(r['episode'])]['initial_obstacle_y']))<1e-6
                out['learned'][method][seed][sensing]=dict(
                    success_rate=statistics.mean(int(r['success']) for r in sub),
                    collision_rate=statistics.mean(int(r['collision']) for r in sub),
                    timeout_rate=statistics.mean(int(r['timeout']) for r in sub),
                    mean_duration_s=statistics.mean(float(r['duration_s']) for r in sub),
                    mean_pre_yaw_abs_deg=statistics.mean(float(r['mean_pre_yaw_abs']) for r in sub)*180/3.141592653589793)
    (root/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
    for method,seeds in out['learned'].items():
        print(method,'seeds',len(seeds))
        for sense in ('opaque','transparent','no_early','no_side','fixed_yaw','stress_timing'):
            vals=[v[sense]['success_rate'] for v in seeds.values()]
            yaws=[v[sense]['mean_pre_yaw_abs_deg'] for v in seeds.values()]
            print(' ',sense,'success',round(statistics.mean(vals),3),'±',round(statistics.stdev(vals),3) if len(vals)>1 else None,
                  'pre_yaw_deg',round(statistics.mean(yaws),1))


if __name__=='__main__':main()
