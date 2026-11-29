"""Standalone scientific plots and reproducible episode-0 comparison video."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.animation import FuncAnimation, FFMpegWriter


def main(args):
    root=Path(args.results);ev=root/'eval';out=root/'figures';out.mkdir(exist_ok=True)
    rows=list(csv.DictReader((ev/'summary.csv').open()))
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    variants=['reactive','gru','gru_info']
    labels=['PPO','PPO + GRU','PPO + GRU + bonus']
    aggregate=[]
    for ax,sensing in zip(axes,['opaque','transparent','unhelpful']):
        for j,(variant,label) in enumerate(zip(variants,labels)):
            rs=[r for r in rows if r['controller'].startswith(variant+'_s') and r['sensing']==sensing]
            vals=np.array([float(r['success']) for r in rs])*100
            ax.bar(j,vals.mean(),color=['#3478ac','#e69535','#399477'][j],alpha=.8)
            ax.errorbar(j,vals.mean(),yerr=vals.std(ddof=1),fmt='none',color='black',capsize=5)
            ax.scatter(np.full(len(vals),j),vals,color='black',s=12,zorder=3)
            record=dict(variant=variant,sensing=sensing,training_seeds=len(vals),
                        success_mean=float(vals.mean()/100),success_sd=float(vals.std(ddof=1)/100))
            for key in ['collision','timeout','path_length','lateral_travel','peek_steps','reacquisitions']:
                record[key+'_mean']=float(np.mean([float(r[key]) for r in rs]))
            aggregate.append(record)
        direct=next(float(r['success'])*100 for r in rows if r['controller']=='direct' and r['sensing']==sensing)
        peek=next(float(r['success'])*100 for r in rows if r['controller']=='fixed_peek' and r['sensing']==sensing)
        detour=next(float(r['success'])*100 for r in rows if r['controller']=='blind_detour' and r['sensing']==sensing)
        ax.axhline(direct,color='gray',linestyle='--',label='Direct')
        ax.axhline(peek,color='#8858a6',linestyle=':',label='Fixed peek + sensing')
        ax.axhline(detour,color='#9d3e37',linestyle='-.',label='Blind detour')
        ax.set(title=sensing,ylim=(0,105),xticks=range(3),xticklabels=labels)
        ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Success (%)');axes[-1].legend(fontsize=8,loc='upper right')
    fig.suptitle('Kinematic benchmark: 3 training seeds, 128 paired test episodes per condition\nDots: individual seeds; error bars: sample SD across seeds')
    fig.tight_layout();fig.savefig(out/'success_comparison.png',dpi=180);plt.close(fig)
    with (ev/'aggregate.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=aggregate[0]);w.writeheader();w.writerows(aggregate)
    fig,ax=plt.subplots(figsize=(8,4))
    for v,label,color in zip(variants,labels,['#3478ac','#e69535','#399477']):
        for seed in range(3):
            trace=list(csv.DictReader((root/f'{v}_s{seed}'/'train.csv').open()))
            ax.plot([int(r['steps']) for r in trace],[float(r['success']) for r in trace],
                    color=color,alpha=.6,label=label if seed==0 else None)
    ax.set(xlabel='Environment transitions',ylabel='Recent stochastic training success',ylim=(0,1),
           title='Training diagnostics (not held-out evaluation)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=180);plt.close(fig)
    make_video(ev,out)


def make_video(ev,out):
    names=['direct','reactive_s0','gru_s0','gru_info_s0']
    episode=0
    traces=[json.loads((ev/f'{n}_opaque_traces.json').read_text())[episode] for n in names]
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    def draw(frame):
        for ax,name,tr in zip(axes.flat,names,traces):
            ax.clear();idx=min(frame,len(tr['pos'])-1)
            p=np.asarray(tr['pos']);ob=np.asarray(tr['obstacle'])
            sensed=tr['visible'][min(idx,len(tr['visible'])-1)]
            ax.add_patch(Rectangle((-.35,.4),.7,2.2,color='#697987',alpha=.8))
            ax.plot(p[:idx+1,0],p[:idx+1,1],color='#2872a2')
            ax.add_patch(Circle(p[idx],.18,color='#2872a2'))
            ax.add_patch(Circle(ob[idx],.22,
                         facecolor='#d94c41' if sensed else 'none',edgecolor='#d94c41',
                         linestyle='-' if sensed else '--',linewidth=2))
            if sensed:ax.plot([p[idx,0],ob[idx,0]],[p[idx,1],ob[idx,1]],'g:',alpha=.7)
            ax.plot(2.6,0,'*',color='#36a076',markersize=14)
            suffix=tr['outcome'] if frame>=len(tr['action']) else 'running'
            ax.set(xlim=(-3,3.4),ylim=(-2.9,2.9),aspect='equal',
                   title=f'{name} | t={idx*.1:.1f}s | {suffix}',xlabel='x (m)',ylabel='y (m)')
            ax.grid(alpha=.15)
        fig.suptitle('Fixed-altitude kinematic evaluation: paired episode 0, training seed 0\nDashed red obstacle = evaluator ground truth, hidden from policy')
        fig.tight_layout(rect=(0,0,1,.94))
    draw(0);fig.savefig(out/'scene_start.png',dpi=150)
    frames=max(len(tr['pos']) for tr in traces)
    anim=FuncAnimation(fig,draw,frames=frames,interval=100)
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
    anim.save(out/'comparison_episode0.mp4',writer=FFMpegWriter(fps=10,bitrate=1600))
    draw(min(30,frames-1));fig.savefig(out/'scene_comparison.png',dpi=160)
    plt.close(fig)
    (out/'video_selection.json').write_text(json.dumps(dict(episode=episode,training_seed=0,
        selection='Fixed in advance: episode 0. No outcome-based selection.',controllers=names),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results',default='results');main(p.parse_args())
