"""Compare new and archived marker-look missions on identical box-only worlds."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
BEFORE = HERE.parent/'marker-look'
sys.path.insert(0, str(BEFORE))
from compare import delta, name_ko, optional_looks
from report import analyse, archive, cases, check, layers, plot, plt, side_sites, write_viewer
from tb4_mission.map_io import load_map_yaml


def trial(root, name, coords, sites, *, source=None, fallback=False):
    folder = root/name
    if source:
        run, = (source/name).glob('20*')
        check(coords, run)
        archive(run, folder)
    result = analyse(folder, name, coords, sites, route_look=True,
                     box_evidence=root != BEFORE, wall_fallback=fallback)
    row = result[0]
    row.update(optional_looks(folder, result))
    row['blocked_dispatches'] = (folder/'console.log').read_text().count('"event": "retry_before_dispatch"')
    if source:
        saved, = json.loads((source/name/'native.json').read_text()).values()
        assert all(row[tag+'_samples'] == item['samples'] for tag, item in saved['markers'].items())
        assert all(row[k] == saved[k]['at_3'] for k in ('west', 'east'))
    return result


def save(rows, name):
    with (HERE/name).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(pairs):
    both = [(a, b) for a, b in pairs if a[0]['completed'] and b[0]['completed']]
    for i, version in enumerate(('marker-look', 'box-evidence')):
        rows = [pair[i][0] for pair in pairs]
        paired = [pair[i][0] for pair in both]
        def tags(row):
            return all(row[t+'_samples'] >= 3 for t in ('42', '43'))

        def faces(row):
            return row['faces1'] == row['faces2'] == 4

        def average(key):
            return round(mean(r[key] for r in paired), 3) if paired else None

        yield dict(version=version, runs=len(rows), lap=sum(r['lap'] for r in rows),
                   normal_end=sum(r['completed'] for r in rows), on_time=sum(r['on_time'] for r in rows),
                   missed=sum(r['missed'] for r in rows), extra=sum(r['extra'] for r in rows),
                   west=sum(r['west'] for r in rows), east=sum(r['east'] for r in rows),
                   walls_pct=round(100*mean(r['west']+r['east'] for r in rows)/161, 3),
                   both_boxes_4=sum(faces(r) for r in rows), both_tags=sum(tags(r) for r in rows),
                   full_success=sum(r['on_time'] and not r['extra'] and faces(r) and tags(r)
                                    and r['817_samples'] >= 3 for r in rows),
                   paired_finishes=len(paired), paired_mean_end_sec=average('end_sec'),
                   paired_mean_lap_sec=average('lap_sec'), paired_mean_post_lap_sec=average('post_lap_sec'))


def fallback_plot(trials):
    from report import BASE, BOXES, compose_layout, draw, scene_layout
    base = scene_layout(BASE)
    fixed = [o for o in base['objects'] if o['name'] not in BOXES]
    background, *_ = compose_layout(dict(base, objects=fixed, markers=[]))
    ref = [(o['x'], o['y']) for o in base['objects'] if o['name'] in BOXES]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 7.3))
    fig.subplots_adjust(top=.79, bottom=.16, left=.03, right=.97, wspace=.06)
    fig.text(.045, .928, '무작위 08   |   조사 목록에서 빠진 상자 재검증', fontsize=17)
    fig.text(.045, .87, '회색은 우수법, 청록색은 상자 조사, 화살표는 카메라 방향입니다. 오른쪽은 별도 주행입니다.', fontsize=10)
    for ax, result, title in zip(axes, trials, ['기존', '두 변 검증', '두 변 검증 + SLAM 벽 거리']):
        draw(ax, result, background, ref)
        ax.set_title(title, fontsize=12)
    fig.text(.045, .025, '횟수는 첫 600초 동안 예상한 마커 노출입니다. 빨간 X는 오검출 위치입니다.', fontsize=10)
    fig.savefig(HERE/'fallback.png', dpi=155)
    plt.close(fig)


def overview(pairs):
    fig, ax = plt.subplots(figsize=(13.6, 8.5))
    ax.axis('off')
    n = len(pairs)
    ax.set(xlim=(0, 13.6), ylim=(-.75, n+2.5))
    fig.subplots_adjust(left=.02, right=.99, bottom=.02, top=.99)
    ax.text(.14, n+1.78, '092909   |   상자 후보 검증 전후 비교', fontsize=19)
    ax.text(.14, n+1.05, '기존 → 두 변 검증   ·   정차 방식은 동일   ·   마커는 첫 600초 안에 3회 이상 노출된 상자 수   ·   초록은 개선, 빨강은 악화', fontsize=11)
    cols = [.14, 2., 3.35, 4.78, 6.24, 7.68, 9.07, 11.35]
    for x, label in zip(cols, ('배치', '누락', '오검출', '상자 1 면', '상자 2 면', '마커 / 2', '조사 시간 (초)', '임무 종료 (초)')):
        ax.text(x, n+.28, label, fontsize=11, color='#164f73')
    for i, (old, new) in enumerate(pairs):
        a, b = old[0], new[0]
        y = n-i-.65
        if i % 2 == 0:
            ax.axhspan(y-.34, y+.55, color='#f1f5f9', zorder=-1)
        if i == 4:
            ax.axhline(y+.6, color='#b8c9d9', lw=1)
        ax.text(cols[0], y, name_ko(a['name']), fontsize=11)
        for x, key in zip(cols[1:], ('missed','extra','faces1','faces2','tags','post_lap_sec','end_sec')):
            def value(r):
                if key == 'tags':
                    return sum(r[t+'_samples'] >= 3 for t in ('42','43'))
                return r[key]
            def show(r):
                v = value(r)
                if key.endswith('_sec'):
                    return '—' if v is None else f'{v:.1f}' + ('' if r['completed'] else '*')
                return str(v)
            diff = 0 if key.endswith('_sec') else (value(b)-value(a)) * (-1 if key in ('missed','extra') else 1)
            color = '#007954' if diff > 0 else '#c32848' if diff < 0 else '#455b71'
            ax.text(x, y, show(a)+' → '+show(b), fontsize=11, color=color)
    ax.text(.14, -.53, '* 시간 제한 중단   ·   면 수는 종료 시점의 결과   ·   조사 시간은 우수법 완료 후 경과 시간   ·   영상 판독은 껐습니다.', fontsize=10)
    fig.savefig(HERE/'overview.png', dpi=155)
    plt.close(fig)


def diagnostics():
    examples = [('random02', '짧은 두 변으로 제외', lambda c: c.get('inspection_filter') == 'short_adjacent_edges'),
                ('far', '다리 근처에서 조사 대상으로 복구', lambda c: 'leg_wall_overlap' in c),
                ('random08', '두 변을 검증했지만 조사 목록에서 누락', lambda c: c.get('queued_after_lap') is False)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    fig.subplots_adjust(left=.03, right=.97, wspace=.11, top=.72, bottom=.17)
    fig.text(.04, .90, '우수법 종료 시점의 SLAM 지도와 라이다 모서리', fontsize=17)
    fig.text(.04, .815, '각 그림은 같은 크기의 1.6 m × 1.6 m 구역입니다. 진회색은 점유 셀, 주황색은 모서리와 관측 횟수입니다.', fontsize=11)
    for ax, (name, title, match) in zip(axes, examples):
        folder = HERE/name
        grid = load_map_yaml(folder/'lap-map.yaml')
        records = json.loads((folder/'summary.json').read_text())['right_wall']['detected_corners']
        selected = [c for c in records if match(c)]
        if not selected:
            ax.axis('off')
            ax.set_title(name_ko(name)+'  ·  해당 사례 없음', fontsize=12)
            continue
        record = selected[0]
        selected = [c for c in selected if c['edge_spans_m'] == record['edge_spans_m']]
        x, y = np.mean([(c['x'], c['y']) for c in selected], axis=0)
        l, b, r = grid.origin_x, grid.origin_y, grid.resolution
        cells = grid.data.reshape(grid.height, grid.width)
        ax.imshow(np.where(cells < 0, 0, np.where(cells >= 65, 2, 1)), vmin=0, vmax=2,
                  cmap=ListedColormap(['#e4ebf1', '#fbfdff', '#445d75']), interpolation='nearest', origin='lower',
                  extent=(l, l+grid.width*r, b, b+grid.height*r))
        ax.set(xlim=(x-.8, x+.8), ylim=(y-.8, y+.8), xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color('#bdd1e4')
        for c in selected:
            pos = c['x'], c['y']
            ax.scatter(*pos, s=72, facecolors='#ed6a12', edgecolors='white')
            ax.annotate(str(c['lidar_observations'])+'회', pos, xytext=(-8 if pos[0]<x else 8, 6),
                        textcoords='offset points', ha='right' if pos[0]<x else 'left', color='#a94100',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.92, pad=1))
        spans = record['edge_spans_m']
        best = max((min(s, spans[i-1]), max(s, spans[i-1])) for i, s in enumerate(spans))
        ax.set_title(name_ko(name)+f'   |   {best[0]*100:.0f} · {best[1]*100:.0f} cm', fontsize=12)
        ax.text(.5, -.14, title, ha='center', transform=ax.transAxes, fontsize=11)
    fig.savefig(HERE/'evidence.png', dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--import-runs', type=Path)
    p.add_argument('--import-fallback', type=Path)
    p.add_argument('--viewer', type=Path)
    args = p.parse_args()
    sites = list(side_sites(layers()[2]))
    pairs = [(trial(BEFORE, n, c, sites), trial(HERE, n, c, sites, source=args.import_runs)) for n, c in cases().items()]
    old, new = zip(*pairs)
    save([t[0] for t in new], 'comparison.csv')
    save(list(summarize(pairs)), 'summary.csv')
    save([delta(a, b) for a, b in pairs], 'delta.csv')
    overview(pairs)
    diagnostics()
    plot(new[:4], HERE/'routes.png')
    plot(new[4:], HERE/'random.png')
    if args.viewer:
        write_viewer(new, args.viewer, root=HERE, prior=old, prior_root=BEFORE, version='두 변 검증',
                     title='상자 후보 검증 전후 비교')
    if args.import_fallback or (HERE/'fallback/random08').exists():
        extra = trial(HERE/'fallback', 'random08', cases()['random08'], sites, source=args.import_fallback, fallback=True)
        save([extra[0]], 'fallback.csv')
        fallback_plot([*next(pair for pair in pairs if pair[0][0]['name'] == 'random08'), extra])


if __name__ == '__main__':
    main()
