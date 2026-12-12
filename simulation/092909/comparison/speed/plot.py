"""Regenerate the six route and virtual marker panels from archived logs."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/'scripts'))
from score_exposure import layers, load_run, score, side_sites


def main():
    plt.rcParams.update({'axes.unicode_minus': False, 'font.family': 'sans-serif', 'font.sans-serif': [
        'AppleGothic', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans']})
    ink, lap, box, seen, gap, extra = '#172d45', '#205bcb', '#7942ae', '#00816a', '#df7740', '#cb143c'
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 12))
    fig.subplots_adjust(left=.04, right=.96, bottom=.04, top=.845, wspace=.08, hspace=.24)
    fig.text(.05, .958, '092909   /   ROS 2 Jazzy', color=lap, size=12)
    fig.text(.05, .924, '배속에 따른 주행 동선과 양쪽 벽의 마커 노출 기회', color=ink, size=21)
    keys = [(lap, '', '우수법'), (box, '', '상자 조사'), (seen, 's', '3회 이상'),
            (gap, 's', '3회 미만'), (extra, 'X', '상자 오검출')]
    fig.legend(handles=[Line2D([], [], color=c, marker=m, lw=0 if m else 2, label=l)
                        for c, m, l in keys], ncol=5, loc='upper left',
               bbox_to_anchor=(.037, .915), frameon=False, fontsize=11)
    sites = list(side_sites(layers()[2]))
    with (HERE/'comparison.csv').open() as f:
        runs = list(csv.DictReader(f))
    for ax, row in zip(axes.flat, runs):
        name = row['run']
        folder = HERE.parent/'exposure'/name if name.startswith('sweep') else HERE/name
        grid, path, tags = load_run(folder, True)
        result = score(grid, path, tags, sites, native=True)
        evaluation = json.loads((folder/'sim-evaluation.json').read_text())
        x, y, r = grid.origin_x, grid.origin_y, grid.resolution
        cells = grid.data.reshape(grid.height, grid.width)
        ax.imshow(np.where(cells < 0, 0, np.where(cells >= 65, 2, 1)), origin='lower',
                  extent=(x, x+r*grid.width, y, y+r*grid.height), interpolation='nearest',
                  cmap=ListedColormap(['#f2f5f8', 'white', '#697c8f']))
        for side in ('west', 'east'):
            points = result[side]['sites']
            assert result[side]['at_3'] == int(row[side])
            ax.scatter([i/4 for i, _, _ in points], [j/4 for _, j, _ in points], s=9,
                       marker='s', lw=.2, edgecolors='white', c=[seen if n >= 3 else gap for _, _, n in points])
        cut = int(np.searchsorted(path[:, 0], float(row['lap_sec'])))
        for part, color in ((path[:cut+1], lap), (path[cut:], box)):
            ax.plot(part[:, 1], part[:, 2], color=color, lw=1.3)
            _, xx, yy, angles = part[::50].T
            ax.quiver(xx, yy, np.cos(angles), np.sin(angles), angles='xy', scale_units='xy',
                      scale=1.55, width=.006, color=color, zorder=4)
        for xx, yy in evaluation['unmatched_estimates_world_xy']:
            ax.scatter(xx, yy, marker='X', s=90, c=extra, edgecolors='white', zorder=5)
        label = '기본' if name.endswith('default') else '변경'
        mode = '1x' if name.startswith('sweep') else ('fast' if 'fast' in name else '5x')
        ax.set_title(f"{label}  /  {mode}    실제 {float(row['service_sec']):.1f}초", color=ink, fontsize=13, pad=8)
        ax.text(.5, -.045, f"서쪽 {row['west']}/79     동쪽 {row['east']}/82", transform=ax.transAxes,
                ha='center', color=ink, fontsize=11)
        ax.set(xlim=(-10, 3.1), ylim=(-5.9, 15))
        ax.set_axis_off()
    fig.savefig(HERE/'routes.png', dpi=165)


if __name__ == '__main__':
    main()
