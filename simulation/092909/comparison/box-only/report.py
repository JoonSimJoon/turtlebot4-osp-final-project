"""Audit saved 092909 missions and render their measured paths and marker exposure."""
import argparse
import base64
import csv
import gzip
import json
import math
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/'scripts'))
from box_only import BASE, BOXES, cases, check, scene_layout
from score_exposure import BUNDLED, Exposure, camera_calibration, layers, load_run, score, side_sites
from sim_scene import compose_layout

DEFAULT = HERE.parent/'marker-cost/marker-default'
LABELS = {'default': '기본', 'shift': '두 상자 이동', 'close': '가까이', 'far': '위아래 분리', 'posts': '다리 사이'}
COLORS = ('#195dcc', '#d9600c')
plt.rcParams.update({'font.sans-serif': ['AppleGothic', 'Noto Sans CJK KR', 'NanumGothic', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'text.color': '#172e48'})


def archive(source, target):
    """Retain the inputs needed by load_run plus a short diagnostic log."""
    (target/'world').mkdir(parents=True, exist_ok=True)
    for f in ('world/layout.yaml', 'world/map.yaml', 'world/map.pgm', 'world/markers.json',
              'simulation.json', 'sim-evaluation.json', 'timing.json', 'lap-map.pgm', 'lap-map.yaml'):
        if (source/f).exists():
            shutil.copyfile(source/f, target/f)
    for f in ('clock.csv', 'sim_view_samples.csv'):
        if f == 'clock.csv' and json.loads((source/'simulation.json').read_text())['clock'] == 'wall':
            (target/'clock.csv.gz').unlink(missing_ok=True)
            continue
        (target/(f+'.gz')).write_bytes(gzip.compress((source/f).read_bytes(), mtime=0))
    summary = json.loads((source/'summary.json').read_text())
    data = {k: summary[k] for k in ('elapsed_sec', 'reason', 'stop_confirmed', 'sensor_recovery_count')}
    data['right_wall'] = {k: summary['right_wall'].get(k, []) for k in
                          ('box_inspections', 'queued_boxes', 'deferred_boxes', 'detected_corners')}
    (target/'summary.json').write_text(json.dumps(data, indent=2)+'\n')
    lines = (source/'console.log').read_text(errors='replace').splitlines()
    events = ('Mission started', 'Mission finished', 'Wall revisit:', 'Right-wall lap reference:', 'Right-wall survey axis:', 'Right-wall handoff:', 'Right-wall lap complete', 'Right-wall camera survey:',
              'After lap: box', '"event": "route_look"', '"event": "diagonal_tour"', '"event": "selected_view"',
              '"event": "retry_before_dispatch"', 'No odom translation')
    keep = [i for i, line in enumerate(lines) if '[explorer]:' in line and any(e in line for e in events)]
    failures = [i for i, line in enumerate(lines) if '"event": "no_view_plan"' in line]
    (target/'console.log').write_text(''.join(lines[i]+'\n' for i in sorted(set(keep+failures[:1]+failures[-1:]))))


def analyse(directory, name, coords, sites, *, route_look=False, box_evidence=False, wall_fallback=False,
            slam_tour=False, realtime=False, start=None, expected_duration=680):
    anchors = check(coords, directory, start=start)
    e = json.loads((directory/'sim-evaluation.json').read_text())
    grid, trace, tags = load_run(directory, native=True)
    meta = json.loads((directory/'simulation.json').read_text())
    p = meta['parameters']
    if (p.get('slam_tour', 'false') == 'true') != slam_tour:
        raise ValueError(f'{name}: wrong SLAM tour mode')
    if (p.get('route_look', 'false') == 'true') != route_look:
        raise ValueError(f'{name}: wrong route look mode')
    if ((p.get('box_evidence', 'false') == 'true') != box_evidence or
            (p.get('box_wall_fallback', 'false') == 'true') != wall_fallback):
        raise ValueError(f'{name}: wrong box evidence mode')
    pace = meta['clock'] == 'wall' if realtime else meta.get('speed') == 'fast'
    if not (pace and meta['duration'] == expected_duration and p['marker_cost'] == 'true'
            and p.get('marker_keep_near', 'false') == 'false' and p['diagonal_tour'] == 'true'):
        raise ValueError(f'{name}: mismatched planner')
    result = score(grid, trace, tags, sites, native=True)
    lap = e.get('wall_lap_sec')
    after = trace[trace[:, 0] >= lap] if lap is not None else trace[:0]
    distance = np.linalg.norm(np.diff(after[:, 1:3], axis=0), axis=1).sum()
    boxes = [e['boxes'][b] for b in BOXES]
    extra = e['unmatched_estimates_world_xy']
    west, east = (result[k]['at_3'] for k in ('west', 'east'))
    finished = e['reason'] == 'right_wall_loop_complete'
    row = dict(name=name, lap=e['wall_lap_complete'], lap_sec=lap, end_sec=e['mission_sec'],
               completed=finished, on_time=finished and e['mission_sec'] <= 600,
               post_lap_sec=round(e['mission_sec']-lap, 1) if lap is not None else None,
               post_lap_m=round(distance, 2) if lap is not None else None,
               iou=round(e['lap-map']['occupied_iou'], 5) if 'lap-map' in e else None, return_m=e.get('lap_return_distance_m'),
               west=west, east=east, walls_pct=round(100*(west+east)/sum(result[k]['total'] for k in ('west','east')), 1),
               west_gap_m=result['west']['longest_gap_m'], east_gap_m=result['east']['longest_gap_m'],
               missed=boxes.count(None), extra=len(extra), blocked=e['blocked_simulation_steps'],
               reason=e['reason'], stopped=e['stop_confirmed'], decoded=len(e['marker_confirmed_sec']))
    for i, (box, (x, y)) in enumerate(zip(boxes, anchors), 1):
        row[f'x{i}'], row[f'y{i}'] = round(x, 5), round(y, 5)
        row[f'faces{i}'] = box['viewed_faces'] if box else 0
        row[f'error{i}_m'] = box['center_error_m'] if box else None
    camera = Exposure(grid, trace[trace[:, 0] <= 600], camera_calibration(BUNDLED, 640))
    exposures = {}
    for tag in tags:
        key = str(tag['id'])
        counts = {}
        times = camera.times(tag['x'], tag['y'], tag['normal_rad'], tag['size'], tag['height'], counts=counts)
        assert len(times) == result['markers'][key]['samples']
        row.update({key+'_'+level: count for level, count in counts.items()})
        row[key+'_samples'] = len(times)
        row[key+'_third_sec'] = result['markers'][key]['third_sec']
        row[key+'_within_2m_sec'] = result['markers'][key]['within_2m_sec']
        exposures[key] = np.searchsorted(trace[:, 0], times).tolist()
    return row, trace, after, extra, exposures


def draw(ax, trial, background, reference):
    row, trace, after, extra, _ = trial
    name = row['name']
    cells = background.data.reshape(background.height, background.width)
    x, y, r = background.origin_x, background.origin_y, background.resolution
    ax.imshow(np.where(cells < 0, 0, np.where(cells > 0, 1, 2)), origin='lower',
              extent=(x, x+r*background.width, y, y+r*background.height),
              cmap=ListedColormap(['#e6ebf2', '#536277', '#f8fafc']), interpolation='nearest')
    ax.plot(trace[:, 1], trace[:, 2], color='#94a3b7', lw=1.15)
    if len(after):
        ax.plot(after[:, 1], after[:, 2], color='#008679', lw=1.7)
        _, xx, yy, yaw = after[::45].T
        ax.quiver(xx, yy, np.cos(yaw), np.sin(yaw), angles='xy', scale_units='xy',
                  scale=1.85, color='#13445a', width=.008)
    if name != 'default':
        for point in reference:
            ax.add_patch(plt.Circle(point, .49, fill=False, ls='--', color='#66748b', lw=1))
    for i, color in enumerate(COLORS, 1):
        a, b = row[f'x{i}'], row[f'y{i}']
        ax.scatter(a, b, s=145, c=color, edgecolors='white', lw=.8, zorder=6)
        ax.text(a, b, str(i), ha='center', va='center', color='white', fontsize=9,
                weight='bold', fontfamily='DejaVu Sans', zorder=7)
    for pt in extra:
        ax.scatter(*pt, marker='X', color='#bd2a4d', s=70, edgecolors='white', lw=.6, zorder=5)
    ax.scatter(0, 0, marker='*', color='#223655', s=80, edgecolors='white', lw=.45, zorder=4)
    if not row['completed']:
        ax.scatter(*trace[-1, 1:3], marker='s', color='#ac1c48', s=38, edgecolors='white', zorder=5)
    ax.axis('off')
    ax.set(xlim=(-9.6, 3.05), ylim=(-5.9, 14.15))
    title = LABELS.get(name, '무작위 '+name[-2:])
    ax.set_title(title, fontsize=13, color='#1f364e', pad=8)
    status = '주행 완료' if row['completed'] else '중단'
    ax.text(.5, -.055, f"{status}  {row['end_sec']:.1f}초", ha='center', transform=ax.transAxes, fontsize=11,
            color='#12614c' if row['on_time'] else '#a52b46')
    for i, color in enumerate(COLORS, 1):
        faces = '누락' if row[f'error{i}_m'] is None else f"{row[f'faces{i}']}/4면"
        ax.text(.5, -.063-i*.062, f"상자 {i}    {faces}    ·    {row[f'{41+i}_samples']}회",
                transform=ax.transAxes, ha='center', fontsize=10, color=color)


def plot(trials, filename):
    cols = min(5, len(trials))
    n = math.ceil(len(trials)/cols)
    height = 1.45+5.22*n
    fig, axes = plt.subplots(n, cols, squeeze=False, figsize=(14.8, height))
    fig.subplots_adjust(left=.018, right=.982, top=1-1.52/height, bottom=.89/height, wspace=.05, hspace=.40)
    fig.text(.03, 1-.39/height, '092909   |   고정 벽과 다리 92묶음을 유지한 상자 이동 실험',
             fontsize=18)
    fig.text(.03, 1-.71/height, '파란색 1은 ID 42, 주황색 2는 ID 43에 해당합니다. 횟수는 첫 600초 동안 가림까지 통과한 예상 노출입니다.',
             fontsize=11, color='#495f78')
    legend = [Line2D([], [], color='#94a3b7', label='우수법'), Line2D([], [], color='#008679', label='상자 조사'),
              Line2D([], [], marker='>', color='#13445a', lw=0, label='카메라 방향'),
              Line2D([], [], marker='*', color='#223655', lw=0, label='출발'),
              Line2D([], [], marker='o', mfc='white', color='#66748b', lw=0, label='원래 상자 자리'),
              Line2D([], [], marker='X', color='#bd2a4d', lw=0, label='오검출'),
              Line2D([], [], marker='s', color='#ac1c48', lw=0, label='중단 위치')]
    fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.022, 1-.77/height), ncol=7,
               frameon=False, fontsize=10)
    base = scene_layout(BASE)
    background, _, _, _ = compose_layout(dict(base, objects=[o for o in base['objects'] if o['name'] not in BOXES],
                                               markers=[]))
    reference = [(o['x'], o['y']) for o in base['objects'] if o['name'] in BOXES]
    for ax, trial in zip(axes.flat, trials):
        draw(ax, trial, background, reference)
    for ax in list(axes.flat)[len(trials):]:
        ax.axis('off')
    fig.savefig(filename, dpi=165)
    plt.close(fig)


def write_viewer(trials, path, *, root=HERE, title='관측 비용 v1', prior=None,
                 prior_root=HERE, version='추가 관측'):
    """Embed only recorded poses, offline scores and occupied cells in the viewport."""
    payload = []
    records = [(trial, root, '') for trial in trials]
    if prior is not None:
        records = [item for old, new in zip(prior, trials, strict=True)
                   for item in ((old, prior_root, '기존'), (new, root, version))]
    for (row, trace, _, extra, exposures), folder, version in records:
        directory = DEFAULT if row['name'] == 'default' else folder/row['name']
        grid, _, tags = load_run(directory, native=True)
        cells = grid.data.reshape(grid.height, grid.width)
        # One bit per occupied cell and four signed 16-bit values per 10 Hz sample.
        packed = np.packbits(cells > 0, bitorder='little')
        # A nonzero spawn heading is added to wrapped odometry in world poses.
        # Wrap only the display copy to keep 0.1 mrad headings inside int16.
        display = trace.copy()
        display[:,3] = np.arctan2(np.sin(trace[:,3]), np.cos(trace[:,3]))
        pose = np.rint(display*[10, 1000, 1000, 10000])
        if np.max(np.abs(pose)) > 32767:
            raise ValueError('Pose outside viewer range')
        name = row.get('start_label') or LABELS.get(row['name'], '무작위 '+row['name'][-2:])
        payload.append(dict(row=row, tags=tags, extra=extra, seen=exposures,
                            label=f'{name}　·　{version}' if version else name,
                            grid=[grid.width, grid.height, grid.resolution, grid.origin_x, grid.origin_y],
                            cells=base64.b64encode(packed).decode(),
                            trace=base64.b64encode(pose.astype('<i2')).decode()))
    w, _, k, _, _ = camera_calibration(BUNDLED, 640)
    angles = [math.atan((k[2] - (w-1)*edge)/k[0]) for edge in (.08, .92)]
    template = (HERE/'viewer.template.html').read_text().replace('/*ANGLES*/', json.dumps(angles))
    objects = {obj['name']: obj for obj in scene_layout(BASE)['objects']}
    reference = {f'{k}{i}': objects[box][k] for i, box in enumerate(BOXES, 1) for k in ('x', 'y')}
    template = template.replace('/*REFERENCE*/', json.dumps(reference))
    template = template.replace('관측 비용 v1', title)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace('/*TRIALS*/', json.dumps(payload, separators=(',', ':'), allow_nan=False)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--viewer', type=Path, help='Write interactive, offline trajectory viewer')
    parser.add_argument('--import-runs', type=Path, help='Folder containing name/timestamp/ for each trial')
    args = parser.parse_args()
    base = scene_layout(BASE)
    original = {o['name']: o for o in base['objects']}
    coords = tuple(original[b][k] for b in BOXES for k in ('x', 'y'))
    sites = list(side_sites(layers()[2]))
    trials = [analyse(DEFAULT, 'default', coords, sites)]
    for name, coords in cases().items():
        if args.import_runs:
            source, = (args.import_runs/name).glob('20*')
            check(coords, source)
            archive(source, HERE/name)
        trials.append(analyse(HERE/name, name, coords, sites))
    with (HERE/'comparison.csv').open('w') as out:
        writer = csv.DictWriter(out, fieldnames=trials[0][0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(trial[0] for trial in trials)
    plot(trials[:5], HERE/'routes.png')
    plot(trials[5:], HERE/'random.png')
    if args.viewer:
        write_viewer(trials, args.viewer)


if __name__ == '__main__':
    main()
