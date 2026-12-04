"""Render a top-down annotated replay from paired Isaac Sim flight traces."""
import argparse
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Rectangle, Wedge

p = argparse.ArgumentParser()
p.add_argument('evaluation', type=Path)
p.add_argument('case', type=int)
p.add_argument('layout', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--intersection', action='store_true')
args = p.parse_args()
import runpy
shelves = runpy.run_path(str(args.layout))['SHELVES']
names = ('opaque', 'no_side', 'fixed_yaw')
clips = [json.loads((args.evaluation/f'{name}_{args.case}.json').read_text()) for name in names]
fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout='constrained')
fig.suptitle(f'Isaac Sim PPO paired replay | scenario {args.case}')
writer = FFMpegWriter(fps=15.5, codec='libx264', extra_args=['-pix_fmt','yuv420p'])
with writer.saving(fig, args.output, dpi=100):
    for i in range(max(len(clip['trace']) for clip in clips)):
        for ax, name, clip in zip(axes, names, clips):
            ax.clear()
            path = clip['trace'][:i+1]
            row = path[-1]
            x, y, _ = row['pos']
            yaw = math.degrees(row['yaw'])
            for _, sx, sy, width, height, _ in shelves:
                ax.add_patch(Rectangle((sx-width/2, sy-height/2), width,height, color='#4b5563'))
            ax.add_patch(Wedge((x,y), 4.0,yaw-45,yaw+45, color='#22d3ee', alpha=.25))
            ax.plot([r['pos'][0] for r in path], [r['pos'][1] for r in path], color='#0284c7')
            ax.scatter(x,y,c='#0284c7', s=45)
            ax.scatter(-.5 if args.intersection else 6.5,0,c='#15803d',marker='*',s=65)
            for j, (tx,ty,_) in enumerate(row['targets']):
                if row['visible'][j]:
                    ax.plot([x,tx],[y,ty], color='#dc2626', linewidth=.8, alpha=.55)
                ax.scatter(tx,ty, c='#dc2626' if row['visible'][j] else '#9ca3af', s=24)
            result = clip['result']
            label = 'visible' if any(row['visible']) else 'hidden'
            if any(row['viewpoint']): label += ' | ray blocked from centerline'
            if any(row['yaw_reveal']): label += ' | outside forward FOV'
            brake = result['first_brake_s']
            if brake is not None and row['t'] >= brake:
                label += f' | brake at {brake:.2f}s'
            if i >= len(clip['trace'])-1:
                outcome = next(key for key in ('success','collision','timeout') if result[key])
                label += f' | {outcome.upper()}'
            ax.set(title=f"{name} | t={row['t']:.2f}s | yaw={yaw:+.0f}° | vx={row['vx']:+.2f}m/s | {label}",
                   xlim=(-5.7,.6) if args.intersection else (-8,8),
                   ylim=(-4,4) if args.intersection else (-5,5),aspect='equal')
            ax.axhline(0,color='#94a3b8',linewidth=.5)
        writer.grab_frame()
