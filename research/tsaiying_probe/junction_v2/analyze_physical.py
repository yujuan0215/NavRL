"""Validate matched Isaac Sim pilot and summarize information timing."""
import csv
import json
import statistics as st
from pathlib import Path


def main():
    out=Path('physical_results')
    rows=list(csv.DictReader((out/'episodes.csv').open()))
    kinds=('forward','scan','sham','conditional_scan','learned_gate','blind_wait')
    assert len(rows)==12*len(kinds)
    groups={k:sorted((r for r in rows if r['kind']==k),key=lambda r:int(r['episode'])) for k in kinds}
    spec=('prior','direction','present','speed','cross_time')
    for k in kinds:
        assert len(groups[k])==12
        for i,(a,b) in enumerate(zip(groups['forward'],groups[k])):
            assert int(a['episode'])==i==int(b['episode'])
            assert all(a[x]==b[x] for x in spec),(k,i)
            assert sum(int(b[x]) for x in ('success','collision','timeout'))==1
    assert all(a['success']==b['success'] and a['collision']==b['collision']
               for a,b in zip(groups['conditional_scan'],groups['learned_gate']))
    summary={}
    for k in kinds:
        sub=groups[k]
        visible=[float(r['first_visible_s']) for r in sub if r['first_visible_s']!='']
        brake=[float(r['first_brake_s']) for r in sub if r['first_brake_s']!='']
        summary[k]=dict(n=len(sub),success=sum(int(r['success']) for r in sub),
                        collision=sum(int(r['collision']) for r in sub),
                        mean_episode_duration_s=st.mean(float(r['duration_s']) for r in sub),
                        mean_success_duration_s=st.mean(float(r['duration_s']) for r in sub if int(r['success'])),
                        first_visible_s=st.mean(visible) if visible else None,
                        first_brake_s=st.mean(brake) if brake else None,
                        detected_episodes=len(visible),braked_episodes=len(brake))
    (out/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
