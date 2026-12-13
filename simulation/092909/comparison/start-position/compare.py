"""Match D runs to the frozen maps, then score actual sensor-time world poses."""
import argparse
import csv
import json
import re
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent/'slam-tour'
sys.path[:0] = [str(HERE.parent/'box-only'), str(HERE.parent/'oracle')]
from report import analyse, archive, cases, check, load_run, score, write_viewer
from box_only import run
from sim_clock import event_clock
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D

from render import base, plt, load_geometry, INK, MUTED, RED
from measure import SITES, measures

MAPS = {'shift':'두 상자 이동', 'random03':'무작위 03'}
LABEL = {'origin':'기존', 'south':'남쪽', 'north':'북쪽', 'west':'서쪽'}


def starts():
    with (HERE/'starts.csv').open() as file:
        return {r['name']:tuple(float(r[k]) for k in ('x','y','yaw')) for r in csv.DictReader(file)}


def entry_time(path):
    clock = event_clock(path)
    mission = None
    for line in (path/'console.log').read_text().splitlines():
        if 'Mission started' in line or ('Right-wall scan control:' in line and ' -> following.' in line):
            stamp = clock(re.search(r'\[([0-9.]+)\] \[explorer\]',line)[1])
            if 'Mission started' in line:
                mission = stamp
            elif mission is not None:
                return round(stamp-mission,1)
    return None


def measure(layout, position, start, source=None, *, repeat=False):
    group = 'after' if repeat else ''
    path = REFERENCE/layout if position == 'origin' else HERE/group/position/layout
    coords = cases()[layout]
    if position != 'origin' and source:
        raw = source/group/position/layout
        folder, = raw.glob('20*')
        check(coords, folder, start=start)
        archive(folder, path)
        # Preserve the first follow transition to audit premature completion.
        lines = (folder/'console.log').read_text(errors='replace').splitlines()
        first = next((line for line in lines if 'Right-wall scan control:' in line
                      and ' -> following.' in line), None)
        if first:
            with (path/'console.log').open('a') as f:
                f.write(first+'\n')
    data = analyse(path, layout, coords, SITES, box_evidence=True, wall_fallback=True,
                   slam_tour=True, start=start)
    row, trace, after, extra, exposures = data
    entry = entry_time(path)
    row['first_follow_sec'] = entry
    row['entry_x'] = row['entry_y'] = row['nearest_after_150_m'] = None
    if entry is not None:
        ref = trace[np.argmin(abs(trace[:,0]-entry)),1:3]
        row['entry_x'], row['entry_y'] = map(float,ref.round(3))
        later = trace[trace[:,0] >= entry+150.,1:3]
        if len(later):
            row['nearest_after_150_m'] = round(float(np.linalg.norm(later-ref,axis=1).min()),3)
    row['reported_lap'] = row['lap']
    row['reported_lap_sec'] = row['lap_sec']
    row['repeat'] = repeat
    # A lap cannot finish on entry. One second is well below the time to
    # traverse the 3 m minimum even at the maximum base speed of 0.23 m/s.
    row['false_lap'] = bool(row['lap'] and entry is not None and row['lap_sec']-entry < 1.)
    if row['false_lap']:
        row.update(completed=False, lap=False, on_time=False, post_lap_sec=None,
                   post_lap_m=None, lap_sec=None, return_m=None)
        data = (row, trace, trace[:0], extra, exposures)
    # A changed argument alone does not prove the robot moved to the new spawn.
    if not np.allclose(trace[0,1:4], start, atol=.001, rtol=0.):
        raise ValueError(f'{path}: first world pose {trace[0,1:4]} differs from {start}')
    grid, _, tags = load_run(path, native=True)
    scores = score(grid, trace, tags, SITES, native=True)
    if position != 'origin' and source:
        saved, = json.loads((raw/'native.json').read_text()).values()
        for side in ('west', 'east'):
            assert saved[side]['at_3'] == row[side]
        for key, marker in saved['markers'].items():
            assert marker['samples'] == row[key+'_samples']
    counts = {(side,i,j):hits for side in ('west','east') for i,j,hits in scores[side]['sites']}
    row.update(position=position, start_x=start[0], start_y=start[1], yaw=start[2])
    row['metres'], row['turn_deg'] = measures(trace)
    row['eight_faces'] = row['faces1']==row['faces2']==4
    row['tags'] = sum(row[t+'_samples']>=3 for t in ('817','42','43'))
    row['success'] = row['on_time'] and row['eight_faces'] and not row['extra'] and row['tags']==3
    row['mission_wall_sec'] = json.loads((path/'timing.json').read_text())['mission_wall_sec']
    row['recoveries'] = json.loads((path/'summary.json').read_text())['sensor_recovery_count']
    return data, np.array([counts[s[:3]] for s in SITES]), path


def evaluate(source):
    rows, viewer, results = [], [], {}
    for layout, name in MAPS.items():
        trials = []
        for pos, start in {'origin':(0.,0.,0.), **starts()}.items():
            data, counts, path = measure(layout, pos, start, source)
            row = data[0]
            rows.append(row)
            trials.append((data,counts))
            item = dict(row, name=str(path.relative_to(HERE.parent)),
                        start_label=f'{name}  ·  {LABEL[pos]} ({start[0]:g}, {start[1]:g})')
            viewer.append((item, *data[1:]))
            print(layout, pos, 'false_lap' if row['false_lap'] else row['reason'], row['end_sec'], row['walls_pct'],
                  row['faces1'], row['faces2'], row['tags'], flush=True)
        results[layout] = trials
    repeats = {}
    for name in MAPS:
        if (source or HERE).joinpath('after','west',name).exists():
            data, counts, path = measure(name, 'west', starts()['west'], source, repeat=True)
            repeats[name] = (data,counts)
            rows.append(data[0])
            item = dict(data[0], name=str(path.relative_to(HERE.parent)), start_label=f'{MAPS[name]}  ·  서쪽 재시험')
            viewer.append((item, *data[1:]))
    with (HERE/'comparison.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write_viewer(viewer, HERE/'viewer.html', root=HERE.parent, title='출발 위치 실험')
    export(results, repeats)


LAP, BOX, START = '#426eaa', '#00856c', '#ad3070'


def title(fig, small, big, right):
    fig.text(.042,.949,small,fontsize=11,weight='bold',color=MUTED)
    fig.text(.042,.891,big,fontsize=23,weight='bold')
    fig.text(.958,.897,right,fontsize=12,ha='right',color=MUTED)
    fig.add_artist(Line2D([.042,.958],[.866,.866],color='#c9d7e1',lw=.9))


def draw_track(ax, grid, boxes, trial):
    (r, track, after, extra, _), counts = trial
    base(ax,grid)
    lap = track[:len(track)-len(after)+1]
    ax.plot(*lap[:,1:3].T, color=LAP,lw=1.7)
    if len(after):
        ax.plot(*after[:,1:3].T,color=BOX,lw=2.05)
        ax.scatter(*after[0,1:3],fc='white',ec=BOX,s=36,lw=1.6,zorder=6)
    # Locations spaced by travel distance, arrows oriented by camera yaw.
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(track[:,1:3],axis=0),axis=1))]
    ids = np.searchsorted(arc, np.arange(1.25,arc[-1],2.45))
    _,x,y,yaw = track[ids].T
    ax.quiver(x,y,np.cos(yaw),np.sin(yaw),angles='xy',scale_units='xy',scale=1.6,
              width=.006,color=INK,headwidth=4.2,headlength=5,zorder=4)
    pts = np.array([[s[3]-.145*s[5],s[4]] for s in SITES])
    ax.scatter(*pts.T,c=np.where(counts>=3, '#0ba98a','#ed6a74'),marker='s',lw=0,s=9,zorder=3)
    for i,b in enumerate(boxes,1):
        ax.add_patch(Polygon(b.vertices,fc='#ffc363',ec='#ab680d',lw=1,zorder=6))
        ax.text(*b.vertices.mean(0),str(i),ha='center',va='center',fontsize=9,weight='bold',zorder=7)
    for p in extra:
        ax.scatter(*p,marker='x',s=65,color=RED,zorder=8)
    if r['entry_x'] is not None:
        ax.scatter(r['entry_x'],r['entry_y'],marker='o',fc='none',ec='#8a4acc',s=162,
                   lw=1.8,zorder=8)
    ax.scatter(*track[0,1:3],marker='*',color=START,s=235,ec='white',lw=.9,zorder=9)
    ax.scatter(*track[-1,1:3],marker='o' if r['completed'] else 'X',
               color=INK if r['completed'] else RED,s=34 if r['completed'] else 100,ec='white',lw=.75,zorder=8)


def route_page(name, trials):
    fig=plt.figure(figsize=(16,10))
    title(fig,'092909   /   ROS 2 JAZZY     ·     D     /     '+name.upper(),
          MAPS[name]+'   |   출발 위치별 주행 결과' if name in MAPS else '서쪽 출발   |   완주 판정 수정 전후',
          '동쪽을 향해 출발   ·   같은 장애물과 상자 위치   ·   좌표 단위 m' if name in MAPS else '출발 위치 (-6, 2) m    ·    동쪽을 향해 출발')
    for k, trial in enumerate(trials):
        r = trial[0][0]
        grid, boxes = load_geometry(REFERENCE/r['name'])
        cx=.149+.234*k
        def text(y,s,size=11,color=INK,bold=False):
            fig.text(cx,y,s,ha='center',fontsize=size,color=color,weight='bold' if bold else 'normal')
        label = f"{LABEL[r['position']]}    ({r['start_x']:g}, {r['start_y']:g})"
        if name not in MAPS:
            label = MAPS[r['name']]+('  ·  수정 후' if r['repeat'] else '  ·  수정 전')
        text(.819,label,15,START,True)
        ax=fig.add_axes([cx-.108,.248,.216,.55])
        draw_track(ax,grid,boxes,trial)
        state = '종료' if r['completed'] else '완주 오판' if r['false_lap'] else '중단'
        text(.212,f"{state} {r['end_sec']:.1f}초    ·    {r['metres']:.1f} m",14,
             BOX if r['on_time'] and r['eight_faces'] else RED,True)
        text(.177,f"외곽 {r['lap_sec']:.1f}초   ·   조사 {r['post_lap_sec']:.1f}초" if r['lap'] else '우수법 미완료',11,MUTED)
        text(.144,f"양쪽 벽 {r['walls_pct']:.1f}%    ·    확인 면 {r['faces1']} + {r['faces2']}",11)
        text(.11,'    '.join(f"{t}번 {r[t+'_samples']}회" for t in ('817','42','43')),10.5,MUTED)
    fig.add_artist(Line2D([.042,.958],[.084,.084],color='#c9d7e1',lw=.9))
    fig.text(.042,.047,'★  출발',color=START,fontsize=11,weight='bold')
    fig.text(.103,.047,'━  우수법',color=LAP,fontsize=11,weight='bold')
    fig.text(.178,.047,'━  상자 조사',color=BOX,fontsize=11,weight='bold')
    fig.text(.266,.047,'○ 첫 벽 추종',color='#8a4acc',fontsize=10.5,weight='bold')
    fig.text(.356,.047,'● 종료   × 오판·중단   화살표는 카메라 방향',fontsize=10.5)
    fig.text(.958,.047,'벽면 초록은 3회 이상, 분홍은 미달   ·   600초 예상 노출   ·   영상 해독 없음',ha='right',fontsize=10,color=MUTED)
    if name in MAPS:
        fig.text(.042,.016,'기존 주행은 첫 벽 추종 시각이 보관되지 않아 보라색 원을 생략했습니다.',color=MUTED,fontsize=9)
    return fig


def overview(results):
    fig = plt.figure(figsize=(15,8.8))
    title(fig, '092909    /    ROS 2 JAZZY     ·     D     /     2개 배치 × 4개 출발점',
          '출발 위치에 따른 임무 성과', '기존 2회와 새 주행 6회    ·    각 조건 1회')
    def write(x,y,text,color=INK,bold=False,size=12,align='center'):
        fig.text(x,y,text,ha=align,va='center',weight='bold' if bold else 'normal',
                 color=color,fontsize=size)
    for x,h in zip([.104,.305,.479,.56,.642,.729,.811,.897],
                   ['출발 위치','우수법 + 조사 (초)','전체 시간','거리 (m)','양쪽 벽','확인 면','817번','42번 / 43번']):
        write(x,.812,h,MUTED,True,11)
    def sx(secs):
        return .178+secs*.254/700
    for j,(layout, trials) in enumerate(results.items()):
        y0 = .746-j*.322
        write(.045,y0,MAPS[layout]+'    ·    '+layout,INK,True,13,'left')
        for k,(data,_) in enumerate(trials):
            r=data[0]
            y=y0-(k+1)*.062
            write(.045,y,f"{LABEL[r['position']]}  ({r['start_x']:g}, {r['start_y']:g})",INK,True,11,'left')
            lap = r['lap_sec'] if r['lap'] else r['end_sec']
            for lo,hi,c in [(0,lap,LAP),(lap,r['end_sec'],BOX)]:
                fig.add_artist(Line2D([sx(lo),sx(hi)],[y,y],lw=8,color=c,solid_capstyle='butt'))
            suffix = ' 오판' if r['false_lap'] else '' if r['completed'] else ' ×'
            write(.479,y,f"{r['end_sec']:.1f}"+suffix,BOX if r['on_time'] else RED,True)
            write(.56,y,f"{r['metres']:.1f}")
            write(.642,y,f"{r['walls_pct']:.1f}%")
            write(.729,y,f"{r['faces1']} + {r['faces2']}",INK if r['eight_faces'] else RED)
            for tag,x in [('817',.811),('42',.873),('43',.923)]:
                n=r[tag+'_samples']
                write(x,y,str(n),INK if n>=3 else RED,n<3)
            write(.898,y,'/',MUTED)
        fig.add_artist(Line2D([sx(600)]*2,[y0-.272,y0-.035],color=RED,lw=1.2,ls='--'))
        fig.add_artist(Line2D([.042,.958],[y0-.283]*2,color='#dee5ec',lw=.9))
    write(.045,.089,'파란색은 우수법, 초록색은 상자 조사입니다. 세로 점선은 600초이며 ×는 중단입니다.',MUTED,False,11,'left')
    write(.045,.046,'벽면 161곳과 마커는 첫 600초에 예상 노출 3회 이상을 기준으로 집계했습니다. 영상은 판독하지 않았습니다.',MUTED,False,11,'left')
    return fig


def export(results, repeats):
    with PdfPages(HERE/'routes.pdf') as pdf:
        fig = overview(results)
        pdf.savefig(fig)
        fig.savefig(HERE/'overview.png', dpi=130)
        plt.close(fig)
        if repeats.keys() == results.keys():
            results = dict(results, west=[t for n in results for t in (results[n][-1], repeats[n])])
        for layout, trials in results.items():
            fig=route_page(layout,trials)
            pdf.savefig(fig)
            fig.savefig(HERE/f'{layout}.png',dpi=135)
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--source',type=Path,help='Read full logs and update the archive')
    mode.add_argument('--run',type=Path,help='Drive all six new runs in an empty output directory')
    args = parser.parse_args()
    if args.run:
        for pos, start in starts().items():
            for name in MAPS:
                run(args.run/pos/name, cases()[name], 'slam-tour', True, True, start=start)
    evaluate(args.source or args.run)
