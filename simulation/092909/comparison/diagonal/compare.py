"""Compare recorded missions, using truth only for offline metrics."""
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
from score_exposure import BUNDLED, Exposure, camera_calibration, layers, load_run, score, side_sites


def compare(directory, sites, ax, title, color):
    grid, trace, tags = load_run(directory, native=True)
    result = json.loads((directory/'sim-evaluation.json').read_text())
    summary = json.loads((directory/'summary.json').read_text())
    lap = result['wall_lap_sec']
    after = trace[trace[:, 0] >= lap]
    distance = np.linalg.norm(np.diff(after[:, 1:3], axis=0), axis=1).sum()
    elapsed = result['mission_sec']-lap
    metrics = score(grid, trace, tags, sites, native=True)
    west, east = (metrics[s]['at_3'] for s in ('west', 'east'))
    boxes = list(result['boxes'].values())
    sides = [b['viewed_faces'] if b else 0 for b in boxes]
    errors = [b['center_error_m'] if b else None for b in boxes]
    extras = result['unmatched_estimates_world_xy']
    row = dict(run=directory.name, lap_sec=lap, inspect_sec=round(elapsed, 1), inspect_m=round(distance, 3),
               mission_sec=result['mission_sec'], lap_iou=round(result['lap-map']['occupied_iou'], 4),
               return_m=result['lap_return_distance_m'], west=west, east=east,
               coverage_pct=round(100*(west+east)/161, 1), missed=boxes.count(None), extra=len(extras),
               faces1=sides[0], faces2=sides[1], error1_m=errors[0], error2_m=errors[1],
               recoveries=summary['sensor_recovery_count'], blocked=result['blocked_simulation_steps'],
               reason=result['reason'])
    x, y, r = grid.origin_x, grid.origin_y, grid.resolution
    cells = grid.data.reshape(grid.height, grid.width)
    ax.imshow(np.where(cells < 0, 0, np.where(cells >= 65, 2, 1)), origin='lower',
              extent=(x, x+r*grid.width, y, y+r*grid.height), interpolation='nearest',
              cmap=ListedColormap(['#e9edf3', '#f6f8fb', '#55657c']))
    ax.plot(after[:, 1], after[:, 2], lw=1.8, color=color)
    _, xx, yy, heading = after[::35].T
    ax.quiver(xx, yy, np.cos(heading), np.sin(heading), angles='xy', scale_units='xy',
              scale=2.3, width=.0065, color='#303b51', zorder=4)
    ax.scatter(*after[0, 1:3], marker='o', s=35, color=color, edgecolors='white', zorder=5)
    for point in extras:
        ax.scatter(*point, marker='X', s=100, c='#c12940', edgecolors='white', zorder=5)
    camera = Exposure(grid, trace[trace[:, 0] <= 600], camera_calibration(BUNDLED, 640))
    for tag in tags:
        key = str(tag['id'])
        marker = metrics['markers'][key]
        row[key+'_samples'] = marker['samples']
        row[key+'_third_sec'] = marker['third_sec']
        if key == '817':
            continue
        counts = {}
        samples = camera.times(tag['x'], tag['y'], tag['normal_rad'], tag['size'], tag['height'], counts=counts)
        assert len(samples) == marker['samples']
        row.update({key+'_'+stage: n for stage, n in counts.items()})
        shade = '#007654' if marker['samples'] >= 3 else '#b43536'
        ax.scatter(tag['x'], tag['y'], marker='s', s=28, color=shade, edgecolors='white', zorder=5)
        ax.annotate(f"ID {key}   {marker['samples']}회", xy=(tag['x'], tag['y']), xytext=(-12, 26),
                    textcoords='offset points', ha='center', fontsize=10, color=shade,
                    bbox=dict(boxstyle='round,pad=.25', fc='white', ec=shade, lw=.7),
                    arrowprops=dict(arrowstyle='-', color=shade), zorder=6)
    ax.set(xlim=(-7.5, 2.35), ylim=(-1.2, 9.3))
    ax.set_title(title, fontsize=14, color=color, pad=8)
    ax.text(.5, -.055, f'조사 {elapsed:.1f}초    ·    {distance:.2f} m', ha='center',
            transform=ax.transAxes, fontsize=12, color='#263650')
    ax.axis('off')
    return row


def render(destination, modes, layouts, run_directory):
    plt.rcParams.update({'axes.unicode_minus':False, 'font.sans-serif':[
        'AppleGothic', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans']})
    height = 2+4*len(modes)
    fig, axes = plt.subplots(len(modes), len(layouts), figsize=(4*len(layouts), height))
    fig.subplots_adjust(left=.03, right=.97, bottom=.5/height, top=1-1.83/height, wspace=.08, hspace=.24)
    fig.text(.04, 1-.5/height, '092909   |   우수법 이후 상자 조사 경로', fontsize=20, color='#172d45')
    fig.text(.04, 1-.9/height, '화살표는 3.5초 간격의 카메라 방향   ·   노출 횟수는 임무 시작 후 600초까지 집계', fontsize=12, color='#405674')
    keys = [('s', '#007654', '예상 노출 3회 이상'), ('s', '#b43536', '3회 미만'),
            ('X', '#c12940', '상자 오검출'), ('o', '#303b51', '조사 시작')]
    fig.legend(handles=[Line2D([], [], marker=m, color=c, lw=0, label=l) for m,c,l in keys],
               ncol=4, loc='upper left', bbox_to_anchor=(.025, 1-.93/height), frameon=False, fontsize=11)
    rows = []
    sites = list(side_sites(layers()[2]))
    for i, (mode, name, color) in enumerate(modes):
        for j, (layout, label) in enumerate(layouts):
            rows.append(compare(run_directory(mode, layout), sites, axes[i,j], name+'   /   '+label, color))
    with (destination/'comparison.csv').open('w') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    fig.savefig(destination/'routes.png', dpi=165)


if __name__ == '__main__':
    render(HERE, [('greedy','기존','#225bc2'), ('diagonal','대각선','#7945ad')],
           [('default','기본'), ('moved','변경'), ('legs','책상 다리')],
           lambda mode, layout: HERE/f'{mode}-{layout}')
