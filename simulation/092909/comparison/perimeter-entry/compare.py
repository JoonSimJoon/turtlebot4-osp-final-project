"""Plot the four previously unsuccessful departures before and after wall acquisition."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'start-obstacles'))
import evaluate
from charts import base, load_geometry, plt, Polygon, BOX, WALL, SPAWN, ENTRY, INK, MUTED, RED
from trials import positions, LAYOUT


def draw(ax, trial, grid, boxes):
    row, trace, after, *_ = trial
    base(ax, grid)
    for i, b in enumerate(boxes, 1):
        ax.add_patch(Polygon(b.vertices, fc='#ffcc70', ec='#aa6815', lw=1, zorder=5))
        ax.text(*b.vertices.mean(0), str(i), ha='center', va='center', fontsize=9, zorder=6)
    ax.plot(*trace[:len(trace)-len(after)+1, 1:3].T, color=WALL, lw=1.6)
    if len(after):
        ax.plot(*after[:, 1:3].T, color=BOX, lw=2.1)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(trace[:, 1:3], axis=0), axis=1))]
    _, x, y, a = trace[np.searchsorted(arc, np.arange(1.5, arc[-1], 4.))].T
    ax.quiver(x, y, np.cos(a), np.sin(a), color=INK, angles='xy', scale_units='xy', scale=1.7,
              width=.007, headwidth=4, headlength=5, zorder=4)
    if row['entry_x'] is not None:
        ax.scatter(row['entry_x'], row['entry_y'], s=160, fc='none', ec=ENTRY, lw=2, zorder=8)
    ax.scatter(*trace[0, 1:3], marker='*', s=125, fc=SPAWN, ec='white', lw=.6, zorder=9)
    ax.scatter(*trace[-1, 1:3], marker='o' if row['completed'] else 'X',
               s=48 if row['completed'] else 85, fc=INK if row['completed'] else RED, ec='white', lw=.6, zorder=9)
    if not row['completed']:
        status = '중단'
    elif not row['eight_faces']:
        status = '면 누락'
    elif not row['on_time']:
        status = '600초 초과'
    else:
        status = '완료'
    ax.text(.5, -.056, f"{status}  {row['end_sec']:.1f}초", transform=ax.transAxes, ha='center',
            color=BOX if row['success'] else RED, fontsize=13, weight='bold')
    ax.text(.5, -.115, f"벽 {row['walls_pct']:.1f}%   ·   {row['faces1']} + {row['faces2']}면   ·   마커 {row['tags']}/3",
            transform=ax.transAxes, ha='center', color=MUTED, fontsize=10.5)


def comparison(before, after, *, compact=False):
    keys = ('wall','aisle','corner') if compact else ('box','post','aisle','corner')
    grid, boxes = load_geometry(HERE.parent/'slam-tour'/LAYOUT)
    fig = plt.figure(figsize=(10.5 if compact else 13, 14))
    fig.text(.045,.963, '092909    /    ROS 2 JAZZY     ·     D', weight='bold', color=MUTED, fontsize=11)
    fig.text(.045,.921, '벽 관측 회전 시간 단축 실험' if compact else '출발 장애물과 외벽 복귀 기준점', weight='bold', fontsize=23)
    fig.text(.955,.926, '동일한 배치와 출발 자세', ha='right', color=MUTED, fontsize=11)
    for i,(data,bottom) in enumerate([(before,.537),(after,.119)]):
        labels = ('기본','단축') if compact else ('수정 전','수정 후')
        fig.text(.027,bottom+.166,labels[i], ha='left', va='center',
                 weight='bold', fontsize=14, color=MUTED if i==0 else BOX)
        for j,k in enumerate(keys):
            x = .10+(j+.5)*.88/len(keys)
            trial = data[k]
            if not i:
                fig.text(x,.877,trial[0]['start_label'],ha='center',fontsize=15,weight='bold')
            width = .84/len(keys)
            draw(fig.add_axes([x-width/2,bottom,width,.321]),trial,grid,boxes)
    for x,text,color in [(.04,'★ 출발',SPAWN),(.14,'○ 복귀 기준점',ENTRY),(.29,'━ 우수법',WALL),
                         (.41,'━ 상자 조사',BOX),(.55,'× 중단',RED),(.65,'● 종료    화살표는 카메라 방향',INK)]:
        fig.text(x,.045,text,color=color,weight='bold',fontsize=11)
    fig.text(.04,.02,'첫 600초 동안 서쪽·동쪽 벽의 161개 지점과 마커 세 개의 예상 노출을 각각 3회 기준으로 집계했습니다. 영상 판독은 하지 않았습니다.',color=MUTED,fontsize=10.5)
    fig.savefig(HERE/('compact.png' if compact else 'before-after.png'), dpi=140)
    plt.close(fig)


def supplement(name, cases, source, standard):
    directory = HERE/name
    runs = {}
    for key in cases:
        pose,label = positions()[key]
        trial,_ = evaluate.measure(key, pose, label, source/name if source else None, output=directory)
        meta = json.loads((directory/key/LAYOUT/'simulation.json').read_text())
        compact = meta['parameters'].get('compact_survey','false') == 'true'
        if compact != (name == 'compact'):
            raise ValueError(f'{key}: unexpected camera mode')
        runs[key] = trial
    with (directory/'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(runs.values()))[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(t[0] for t in runs.values())
    if name == 'handoff':
        grid, boxes = load_geometry(HERE.parent/'slam-tour'/LAYOUT)
        fig = plt.figure(figsize=(10, 10))
        fig.text(.06,.948, '092909    /    ROS 2 JAZZY     ·     정면 책상 다리', color=MUTED, fontsize=11, weight='bold')
        fig.text(.06,.89, '우수법에서 상자 조사로 넘어가는 지점', fontsize=21, weight='bold')
        for x,title,trial in [(.26,'기존 전환',standard['post']),(.74,'출발 여유 확인 후 전환',runs['post'])]:
            fig.text(x,.835,title,ha='center',fontsize=15,weight='bold')
            draw(fig.add_axes([x-.20,.18,.40,.63]),trial,grid,boxes)
        fig.text(.5,.051,'★ 출발    ○ 복귀 기준점    파란색은 우수법, 초록색은 상자 조사    ·    마커 수는 600초 내 예상 노출 기준',
                 ha='center',fontsize=11,color=MUTED)
        fig.savefig(HERE/'handoff.png',dpi=145)
        plt.close(fig)
        evaluate.write_viewer([runs['post']], directory/'viewer.html', root=directory,
                              prior=[standard['post']], prior_root=HERE, version='전환 보완')
    if name == 'compact':
        comparison(standard, runs, compact=True)
        evaluate.write_viewer(list(runs.values()), directory/'viewer.html', root=directory,
                              prior=[standard[k] for k in runs], prior_root=HERE, version='회전 단축')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    parser.add_argument('--supplement', action='store_true')
    args = parser.parse_args()
    after = evaluate.main(args.source, HERE)
    before = [evaluate.measure(n, p, label)[0] for n,(p,label) in positions().items()]
    evaluate.write_viewer(after, HERE/'viewer.html', root=HERE, prior=before, prior_root=evaluate.HERE,
                          title='외벽 복귀 기준점', version='수정 후')
    standard = {trial[0]['case']: trial for trial in after}
    comparison({trial[0]['case']: trial for trial in before}, standard)
    if args.supplement:
        supplement('pilot', ('box', 'post'), args.source, standard)
        supplement('compact', ('wall', 'aisle', 'corner'), args.source, standard)
        supplement('handoff', ('post',), args.source, standard)
