"""Render the shared preset layouts from the resolved benchmark configuration."""

import argparse
from pathlib import Path

from hydra import compose, initialize_config_dir
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from placements import ARRIVAL_RADIUS_M
from planner import CLEARANCE_M
from scenario import resolve


def draw(ax, scenario):
    bx, by, _, _ = scenario.nominal_map.bounds
    ax.add_patch(Rectangle((-bx, -by), 2 * bx, 2 * by, fill=False, edgecolor='#20313e', lw=1.2))
    for _, x, y, sx, sy, _ in scenario.nominal_map.shelves:
        for margin, color, alpha in ((CLEARANCE_M, '#e2b56a', .46), (.20, '#cc8743', .7), (0., '#455c6c', 1.)):
            ax.add_patch(Rectangle((x-sx/2-margin, y-sy/2-margin), sx+2*margin, sy+2*margin,
                                   color=color, alpha=alpha, ec='none'))
    for positions, color, marker, prefix in (
        (scenario.stations, '#12766e', 'o', 'S'), (scenario.bases, '#802c68', 's', 'B'),
    ):
        for i, (x, y, _) in enumerate(positions, 1):
            ax.add_patch(Circle((x, y), ARRIVAL_RADIUS_M, fc=color, ec='none', alpha=.17))
            ax.plot(x, y, marker, color=color, ms=3.5)
            ax.text(x + .15, y + .49, f'{prefix}{i:02d}', color=color, fontsize=8, weight='bold')
    ax.set(xlim=(-8.15, 8.15), ylim=(-5.85, 5.85), aspect='equal', xlabel='World X (m)',
           title=scenario.layout.capitalize())
    ax.set_xticks(range(-6, 7, 2))
    ax.set_yticks(range(-4, 5, 2))
    ax.grid(color='#d6dde1', linewidth=.5, alpha=.5)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    fig.subplots_adjust(left=.065, right=.985, bottom=.20, top=.86, wspace=.10)
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent / 'config'), version_base=None):
        for ax, preset in zip(axes, ('open_multi', 'warehouse_multi')):
            draw(ax, resolve(compose(config_name='benchmark', overrides=[f'scenario={preset}'])))
    axes[0].set_ylabel('World Y (m)')
    handles = [
        Patch(facecolor='#455c6c', label='Shelf'),
        Patch(facecolor='#cc8743', alpha=.7, label='Collision padding · 0.20 m'),
        Patch(facecolor='#e2b56a', alpha=.46, label='Planner clearance · 0.37 m'),
        Patch(facecolor='white', edgecolor='#20313e', label='Flight bounds'),
        Line2D([], [], color='#12766e', marker='o', linestyle='None', label='Station · 0.4 m radius'),
        Line2D([], [], color='#802c68', marker='s', linestyle='None', label='Base · 0.4 m radius'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .045), ncols=3, frameon=False)
    fig.suptitle('Shared NavRL layouts at 1.2 m reference altitude', weight='bold')
    fig.savefig(args.output, dpi=180, facecolor='white')


if __name__ == '__main__':
    main()
