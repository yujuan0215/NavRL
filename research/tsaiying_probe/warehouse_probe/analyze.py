"""Summarize true physics episodes and animate the recorded trajectories."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle
from matplotlib.animation import FuncAnimation,FFMpegWriter
from layout import SHELVES,START,GOAL

NAMES=['direct','reactive_dwa','slow_dwa','peek_dwa','ppo_pretrained','ppo_finetuned']
LABELS=['Direct','Reactive DWA','Slow DWA','Fixed peek + DWA','NavRL pretrained PPO','NavRL finetuned PPO']


def main(root):
    root=Path(root);folder=root/'eval_opaque';out=root/'figures';out.mkdir(exist_ok=True)
    rows=list(csv.DictReader((folder/'episodes.csv').open()))
    summary=[]
    counts={}
    references={}
    for name,label in zip(NAMES,LABELS):
        rs=[r for r in rows if r['controller']==name]
        assert len(rs)==12,(name,len(rs))
        assert {int(r['scenario_seed']) for r in rs}==set(range(10000,10012))
        for r in rs:
            assert sum(int(r[k]) for k in ['success','collision','timeout'])==1
            tr=json.loads((folder/f"{name}_{int(r['episode']):03d}.json").read_text())
            initial=np.array(tr['position'][0]+sum(tr['obstacles'][0],[]))
            key=int(r['scenario_seed'])
            if key not in references:references[key]=initial
            assert np.allclose(initial,references[key],atol=2e-4),(name,key)
        success=[r for r in rs if int(r['success'])]
        row=dict(controller=name,label=label,episodes=len(rs),
            successes=len(success),success_rate=len(success)/len(rs),
            collisions=sum(int(r['collision']) for r in rs),
            timeouts=sum(int(r['timeout']) for r in rs),
            shelf_collisions=sum(int(r['shelf_collision']) for r in rs),
            moving_collisions=sum(int(r['moving_collision']) for r in rs),
            boundary_failures=sum(int(r['boundary_failure']) for r in rs),
            mean_success_time_s=np.mean([float(r['duration_s']) for r in success]) if success else '',
            mean_success_path_m=np.mean([float(r['path_length']) for r in success]) if success else '',
            mean_reveals=np.mean([float(r['reveals']) for r in rs]))
        summary.append(row);counts[name]=len(rs)
    with (root/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    (root/'verification.json').write_text(json.dumps(dict(passed=True,paired_scenarios=True,
        counts=counts,episodes=len(rows),backend='Isaac Sim / NavRL Hummingbird / Lee velocity controller',
        note='One layout, twelve random motion scenarios, one finetuning seed; pilot comparison.'),indent=2))
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    x=np.arange(len(NAMES))
    axes[0].bar(x,[r['success_rate']*100 for r in summary],color=['#aaa','#5385a8','#77aaa8','#bc9d55','#ad8db9','#526ea6'])
    for i,r in enumerate(summary):axes[0].text(i,r['success_rate']*100+2,f"{r['successes']}/12",ha='center')
    axes[0].set(ylim=(0,110),ylabel='Success (%)',title='Identical twelve motion scenarios')
    success=np.array([r['successes'] for r in summary]);collision=np.array([r['collisions'] for r in summary]);timeout=np.array([r['timeouts'] for r in summary])
    axes[1].bar(x,success,color='#4c9b79',label='Success')
    axes[1].bar(x,collision,bottom=success,color='#c66661',label='Collision / boundary')
    axes[1].bar(x,timeout,bottom=success+collision,color='#d2b477',label='Timeout')
    axes[1].set(ylim=(0,13),ylabel='Episodes',title='All outcomes (not just successful runs)');axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x,LABELS,rotation=35,ha='right');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Actual NavRL quadrotor physics: 12 shelves, 5 moving obstacles\nPilot comparison; PPO finetuned for 65,536 transitions, one seed')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    from matplotlib.colors import ListedColormap
    matrix=np.zeros((len(NAMES),12))
    for j,name in enumerate(NAMES):
        for r in rows:
            if r['controller']==name:
                matrix[j,int(r['episode'])]=2 if int(r['success']) else (1 if int(r['timeout']) else 0)
    fig,ax=plt.subplots(figsize=(11,4))
    ax.imshow(matrix,cmap=ListedColormap(['#c66661','#d2b477','#4c9b79']),vmin=0,vmax=2,aspect='auto')
    ax.set(xticks=range(12),xticklabels=range(10000,10012),yticks=range(6),yticklabels=LABELS,
           xlabel='Paired scenario seed',title='Per-scenario outcomes: green success, red collision/boundary, yellow timeout')
    fig.tight_layout();fig.savefig(out/'paired_outcomes.png',dpi=180);plt.close(fig)
    make_video(folder,out)
    print(json.dumps(summary,indent=2),flush=True)


def make_video(folder,out):
    traces=[json.loads((folder/f'{name}_000.json').read_text()) for name in NAMES]
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    def draw(frame):
        t=frame*.1
        for ax,label,tr in zip(axes.flat,LABELS,traces):
            ax.clear();sample_dt=tr['dt']*4
            i=min(round(t/sample_dt),len(tr['position'])-1)
            pos=np.array(tr['position']);ob=np.array(tr['obstacles'])
            visible=tr['visible'][i]
            for name,x,y,sx,sy,h in SHELVES:
                ax.add_patch(Rectangle((x-sx/2,y-sy/2),sx,sy,color='#75828c',alpha=.8))
            ax.plot(pos[:i+1,0],pos[:i+1,1],color='#2877ac',lw=1.6)
            ax.add_patch(Circle(pos[i,:2],.2,color='#2877ac',zorder=5))
            for j in range(5):
                ax.add_patch(Rectangle((ob[i,j,0]-.22,ob[i,j,1]-.22),.44,.44,
                    edgecolor='#d04c3e',facecolor='#d04c3e' if visible[j] else 'none',
                    linestyle='-' if visible[j] else '--',lw=1.5,zorder=4))
                if visible[j]:ax.plot([pos[i,0],ob[i,j,0]],[pos[i,1],ob[i,j,1]],':',color='#46946c',alpha=.65)
            ax.plot(GOAL[0],GOAL[1],'*',color='#2d9d6f',markersize=11)
            result=tr['result'];finished=t>=result['duration_s']
            status=('SUCCESS' if result['success'] else 'COLLISION' if result['collision'] else 'TIMEOUT') if finished else 'running'
            ax.set(title=f'{label}\n{min(t,result["duration_s"]):.1f}s | z={pos[i,2]:.2f}m | {status}',
                xlim=(-7.3,7.3),ylim=(-5.2,5.2),aspect='equal',xlabel='x (m)',ylabel='y (m)')
            ax.grid(alpha=.15)
        fig.suptitle('Recorded Isaac Sim / NavRL physics, paired scenario seed 10000\nBlue: UAV | Gray: shelves | Solid red: visible | Dashed red: hidden ground truth | Green star: goal')
        fig.tight_layout(rect=(0,0,1,.92))
    draw(0);fig.savefig(out/'layout.png',dpi=160)
    duration=max(tr['result']['duration_s'] for tr in traces)
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
    animation=FuncAnimation(fig,draw,frames=int(np.ceil(duration*10))+1,interval=100)
    animation.save(out/'six_controllers_episode0.mp4',writer=FFMpegWriter(fps=10,bitrate=2200))
    draw(round(min(6.,duration)*10));fig.savefig(out/'trajectories.png',dpi=160);plt.close(fig)
    (out/'selection.json').write_text(json.dumps(dict(episode=0,scenario_seed=10000,
        selection='Fixed episode 0, never selected by outcomes.',controllers=NAMES),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='results');a=p.parse_args();main(a.results)
