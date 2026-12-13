"""Re-score paired 092909 runs with fixed layouts and a 600 second exposure window."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BEFORE = HERE.parent/'box-only'
sys.path.insert(0, str(BEFORE))
from report import LABELS, analyse, archive, cases, check, layers, plot, plt, side_sites, write_viewer
from sim_clock import event_clock


def dispatched_looks(directory):
    """Limit attribution to the interval before the next view is dispatched."""
    convert = event_clock(directory)
    goals = []
    active = None
    for line in (directory/'console.log').read_text().splitlines():
        stamp = re.search(r'\[([\d.]+)\] \[explorer\]', line)
        if not stamp:
            continue
        now = convert(stamp[1])
        if 'Mission started' in line:
            start = now
        if 'Box route: ' not in line:
            continue
        event = json.loads(line.split('Box route: ', 1)[1])
        if event['event'] not in ('route_look', 'selected_view'):
            continue
        if active and active['action_token'] != event['action_token']:
            active['end'] = now-start
            active = None
        if event['event'] == 'route_look':
            active = dict(event, begin=now-start, end=math.inf)
            goals.append(active)
    return goals


def optional_looks(directory, trial):
    """Check if the logged extra goals were reached facing the planned direction."""
    _, trace, after, _, seen = trial
    goals = dispatched_looks(directory)
    hits = np.zeros(len(after), dtype=bool)
    stops = []
    for goal in goals:
        delta = after[:, 3]-goal['yaw']
        aligned = ((after[:, 0] >= goal['begin']) & (after[:, 0] < goal['end'])
                   & (np.linalg.norm(after[:, 1:3]-goal['xy'], axis=1) <= .22)
                   & (np.cos(delta) >= math.cos(math.radians(10))))
        starts = np.flatnonzero(aligned[:-2] & aligned[1:-1] & aligned[2:])
        if len(starts):
            stops.append(str(len(trace)-len(after)+starts[0]+1))
            for offset in range(3):
                hits[starts+offset] = True
    indices = np.flatnonzero(hits)+len(trace)-len(after)
    return dict(planned=len(goals), reached=len(stops), look_indices=' '.join(stops),
                look42=len(np.intersect1d(indices, seen['42'])), look43=len(np.intersect1d(indices, seen['43'])))


def measure(name, coords, sites, source=None):
    directory = HERE/name
    if source:
        run, = (source/name).glob('20*')
        check(coords, run)
        archive(run, directory)
    baseline = analyse(BEFORE/name, name, coords, sites)
    trial = analyse(directory, name, coords, sites, route_look=True)
    b = trial[0]
    b.update(optional_looks(directory, trial))
    b['blocked_dispatches'] = (directory/'console.log').read_text().count('"event": "retry_before_dispatch"')
    if source:
        saved, = json.loads((source/name/'native.json').read_text()).values()
        assert all(b[key+'_samples'] == m['samples'] for key, m in saved['markers'].items())
    return baseline, trial


def save_table(rows, filename):
    with (HERE/filename).open('w') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def name_ko(name):
    return LABELS.get(name, '무작위 '+name[-2:])


def delta(old, new):
    a, b = old[0], new[0]
    row = {'name': a['name'], 'before_reason': a['reason'], 'after_reason': b['reason']}
    for key in ('lap_sec', 'end_sec', 'post_lap_sec', 'post_lap_m', 'walls_pct',
                'missed', 'extra', 'faces1', 'faces2', '42_samples', '43_samples'):
        row['before_'+key], row['after_'+key] = a[key], b[key]
        if key in ('end_sec', 'post_lap_sec', 'post_lap_m') and not (a['completed'] and b['completed']):
            row['delta_'+key] = None
        elif None not in (a[key], b[key]):
            row['delta_'+key] = round(b[key]-a[key], 2)
        else:
            row['delta_'+key] = None
    return row


def overview(pairs):
    fig, ax = plt.subplots(figsize=(13.4, 9.2))
    ax.axis('off')
    ax.set(xlim=(0, 13.4), ylim=(-.65, len(pairs)+2.6))
    fig.subplots_adjust(left=.02, right=.99, bottom=.02, top=.99)
    ax.text(.12, len(pairs)+1.79, '092909   |   기존 대각선 경로와 이동 중 추가 관측 비교', fontsize=19)
    ax.text(.12, len(pairs)+1.10, '기존 → 추가 관측   ·   노출은 첫 600초의 기하 추정   ·   회색은 유지, 초록은 기준 통과, 빨강은 기준 미달로 변경', fontsize=11)
    cols = [.12, 2.4, 4.15, 5.8, 7.45, 9.6, 11.55]
    for x, label in zip(cols, ('배치','42번 노출','43번 노출','확인 면 / 8','우수법 이후 (초)','임무 종료 (초)','추가 정차 도달')):
        ax.text(x, len(pairs)+.26, label, fontsize=11, color='#164f73')
    for i, (old, new) in enumerate(pairs):
        a, b = old[0], new[0]
        y = len(pairs)-i-.65
        if i % 2 == 0:
            ax.axhspan(y-.34, y+.55, color='#f1f5f9', zorder=-1)
        if i == 4:
            ax.axhline(y+.6, color='#b8c9d9', lw=1)
        ax.text(cols[0], y, name_ko(a['name']), fontsize=11)
        for x, key in zip(cols[1:3], ('42_samples','43_samples')):
            change = int(b[key]>=3)-int(a[key]>=3)
            ax.text(x,y,f'{a[key]} → {b[key]}',color={0:'#506579', 1:'#007e52', -1:'#bf2342'}[change],fontsize=11)
        ax.text(cols[3], y, f"{a['faces1']+a['faces2']} → {b['faces1']+b['faces2']}", fontsize=11)
        for x,key in zip(cols[4:6], ('post_lap_sec', 'end_sec')):
            def stamp(r):
                value = r[key]
                return '—' if value is None else f'{value:.1f}'+('' if r['completed'] else '*')
            ax.text(x,y,stamp(a)+' → '+stamp(b),fontsize=11)
        ax.text(cols[6],y,f"{b['reached']} / {b['planned']}",fontsize=11)
    ax.text(.12,-.48, '* 시간 제한으로 중단     ·     도달은 추가 관측 위치와 방향에 맞는 연속 3개 이상 표본이 있는 경우입니다.', fontsize=10)
    fig.savefig(HERE/'overview.png',dpi=160)
    plt.close(fig)


def focus(pairs):
    """Compare the same physical area at a new pause and the nearest old path sample."""
    from matplotlib.patches import Wedge
    from report import BUNDLED, camera_calibration, load_run

    width, _, k, _, _ = camera_calibration(BUNDLED, 640)
    left, right = [math.atan((k[2]-(width-1)*edge)/k[0]) for edge in (.08, .92)]
    trials = {old[0]['name']: (old, new) for old, new in pairs}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    fig.subplots_adjust(top=.84, bottom=.09, left=.035, right=.965, wspace=.07, hspace=.33)
    fig.text(.045, .942, '추가 관측이 도움이 된 곳과 막힌 곳', fontsize=18)
    fig.text(.045, .895, '회색은 점유 영역, 청록색은 상자 조사 동선, 노란색은 카메라 화각, 빨간 선은 평가용 마커 위치입니다.', fontsize=11)
    for axes_row, (name, tag_id) in zip(axes, [('posts', '43'), ('random01', '42')]):
        old, new = trials[name]
        grid, _, tags = load_run(HERE/name, native=True)
        tag = next(t for t in tags if str(t['id']) == tag_id)
        centre = np.array([tag['x'], tag['y']])
        tangent = np.array([-math.sin(tag['normal_rad']), math.cos(tag['normal_rad'])])
        paper = np.array([centre + sign*tangent*tag['size']*9/14 for sign in (-1, 1)])
        sx, sy = grid.origin_x, grid.origin_y
        cells = grid.data.reshape(grid.height, grid.width)
        points = [new[1][int(i)] for i in new[0]['look_indices'].split()]
        ref = min(points, key=lambda p: math.dist(centre, p[1:3])) if points else None
        for ax, (row, _, after, _, seen), label in zip(axes_row, (old, new), ('기존', '추가 관측')):
            ax.imshow(cells != 0, origin='lower', vmin=0, vmax=1.6, cmap='Greys', interpolation='nearest',
                      extent=(sx, sx+grid.width*grid.resolution, sy, sy+grid.height*grid.resolution))
            ax.plot(after[:, 1], after[:, 2], color='#14887e', lw=2)
            if ref is not None and len(after):
                pose = ref if label == '추가 관측' else after[np.argmin(np.linalg.norm(after[:, 1:3]-ref[1:3], axis=1))]
                t, x, y, yaw = pose
                axis = np.array([math.cos(yaw), math.sin(yaw)])
                camera = np.array([x, y])+.08*axis
                ax.add_patch(Wedge(camera, 1.8, math.degrees(yaw+right), math.degrees(yaw+left),
                                   facecolor='#ffce3b', alpha=.42, edgecolor='#c28703', lw=1.4))
                ax.scatter(x, y, s=75, color='#153f65', zorder=5)
                ax.arrow(x, y, *(.48*axis), color='#153f65', width=.02, head_width=.11, zorder=4)
                ax.text(.04, .06, f'{t:.1f}초', transform=ax.transAxes, fontsize=10,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
            ax.plot(*paper.T, color='#e4244e', lw=5, solid_capstyle='butt', zorder=4)
            ax.set(xlim=(centre[0]-2.2, centre[0]+1.7), ylim=(centre[1]-1.5, centre[1]+1.05))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color('#c9d6e2')
            ax.set_title(f"{name_ko(name)}  ·  {label}  |  {tag_id}번 {len(seen[tag_id])}회  ·  "
                         + (f"{row['end_sec']:.1f}초" if row['completed'] else '중단'), fontsize=12)
    fig.text(.045, .035, '같은 구역에서 추가 관측 자세와 그 지점에 가장 가까웠던 이전 자세를 비교했습니다. 노출 횟수는 첫 600초 누계입니다.', fontsize=10)
    fig.savefig(HERE/'focus.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--import-runs', type=Path)
    parser.add_argument('--viewer', type=Path)
    args = parser.parse_args()
    sites = list(side_sites(layers()[2]))
    pairs = [measure(n, c, sites, args.import_runs) for n,c in cases().items()]
    trials = [b for a,b in pairs]
    save_table([t[0] for t in trials], 'comparison.csv')
    save_table([delta(a, b) for a, b in pairs], 'delta.csv')
    overview(pairs)
    focus(pairs)
    plot(trials[:4], HERE/'routes.png')
    plot(trials[4:], HERE/'random.png')
    if args.viewer:
        write_viewer(trials, args.viewer, root=HERE, title='기존 대각선 경로와 추가 관측 비교',
                     prior=[a for a, _ in pairs])


if __name__ == '__main__':
    main()
