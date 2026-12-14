"""Maps of the measured route, with first exposures from its final leg highlighted."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from plots import SITES, base, plt, heading, INK, MUTED, MISS, TOUR, PAPER, START

HERE = Path(__file__).resolve().parent
AGAIN, OLD = '#007a68', '#7897b6'


def panel(ax, result, grid, boxes, *, before=False):
    (row, trace, _, _, _), _, sites = result
    base(ax, grid)
    for i, box in enumerate(boxes, 1):
        ax.add_patch(Polygon(box.vertices, fc=PAPER, ec='#955c16', lw=1., zorder=6))
        ax.text(*box.vertices.mean(axis=0), str(i), ha='center', va='center', weight='bold', fontsize=9, zorder=7)
    t = trace[:, 0]
    lap = np.searchsorted(t, row['lap_sec']) if row['lap'] else len(t)
    split = np.searchsorted(t, row['before_sec'])
    ax.plot(*trace[:lap+1, 1:3].T, color='#8092ad', lw=1.3)
    ax.plot(*trace[lap:split+1, 1:3].T, color=TOUR, lw=1.45)
    if not before and row['attempts']:
        leg = trace[split:]
        ax.plot(*leg[:, 1:3].T, color=AGAIN, lw=1.9)
        dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(leg[:, 1:3], axis=0), axis=1))]
        _, x, y, a = leg[np.searchsorted(dist, np.arange(.7, dist[-1], 2.4))].T
        ax.quiver(x, y, np.cos(a), np.sin(a), angles='xy', scale_units='xy', scale=1.8,
                  color=INK, headwidth=4, headlength=5, width=.006, zorder=5)
        ax.scatter(*leg[0, 1:3], color=START, marker='*', s=138, ec='white', lw=.5, zorder=8)
    end = trace[min(split, len(trace)-1) if before else -1]
    ax.scatter(*end[1:3], color=INK, marker='o', ec='white', s=54, zorder=8)
    xy = np.array([(s[3]-.16*s[5], s[4]) for s in SITES])
    colors = np.array([OLD if s['before_samples']>=3 else
                       AGAIN if not before and s['samples']>=3 else MISS for s in sites])
    ax.scatter(*xy.T, marker='s', c=colors, s=np.where(colors==AGAIN, 20, 10),
               edgecolors='white', lw=.2, zorder=7)


def comparison(group, grid, boxes, paired=False):
    fig = plt.figure(figsize=(16, 10))
    heading(fig, '상자 조사 후 새로 보인 벽' if paired else '출발 조건별 보충 관측 경로',
            '서쪽 79곳  ·  동쪽 82곳    /    10 Hz 자세 기록 기준')
    for j, result in enumerate(group):
        row = result[0][0]
        cx = .155+j*.231
        before = paired and j%2==0
        label = row['start_label']
        if paired:
            label += '  ·  재방문 전' if before else '  ·  재방문 후'
        fig.text(cx,.815,label,ha='center',weight='bold',fontsize=14)
        ax = fig.add_axes([cx-.106,.255,.212,.54])
        panel(ax,result,grid,boxes,before=before)
        suffix = '_before' if before else ''
        west, east = row['west'+suffix], row['east'+suffix]
        pct = (west+east)/len(SITES)
        value = f'{pct:.1%}    ·    {west+east} / {len(SITES)}'
        fig.text(cx,.21,value,ha='center',weight='bold',color=INK if before else AGAIN,fontsize=14)
        fig.text(cx,.17,f'서쪽 {west}/79     동쪽 {east}/82',ha='center',color=MUTED,fontsize=11)
        note = f"상자 {row['faces1']} + {row['faces2']}면" if before else f"추가 {row['added']}곳   ·   {row['added_m']:.1f} m"
        fig.text(cx,.128,note,ha='center',color=INK,fontsize=12,weight='bold')
    fig.add_artist(Line2D([.043,.957],[.103,.103],color='#cfdae4',lw=1))
    for x,text,color in [(.043,'■ 기존 관측',OLD),(.15,'■ 새로 관측',AGAIN),(.261,'■ 미관측',MISS),
                         (.35,'━ 우수법','#8092ad'),(.44,'━ 상자 조사',TOUR),(.55,'★ 재방문 시작',START),(.677,'━ 재방문',AGAIN)]:
        fig.text(x,.058,text,color=color,weight='bold',fontsize=10.5)
    fig.text(.957,.058,'화살표는 카메라 방향   ·   ● 종료',ha='right',color=MUTED,fontsize=10)
    return fig


def summary(results):
    rows = [r[0][0] for r in results]
    fig = plt.figure(figsize=(15, 9))
    heading(fig,'긴 외벽 재방문 효과','같은 주행에서 상자 조사 직후와 종료 시점 비교')
    ax = fig.add_axes([.167,.19,.506,.585])
    ax.set(xlim=(0,105),ylim=(-.5,len(rows)-.5),yticks=range(len(rows)),xticks=range(0,101,20))
    ax.set_yticklabels([r['start_label'] for r in rows],fontsize=12)
    ax.set_xticklabels([f'{x}%' for x in range(0,101,20)],fontsize=10,color=MUTED)
    ax.invert_yaxis()
    ax.xaxis.grid(color='#dfe7ed')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.167,.815,'■ 재방문 전',color=OLD,fontsize=12,weight='bold')
    fig.text(.279,.815,'■ 추가 관측',color=AGAIN,fontsize=12,weight='bold')
    columns = [.723,.819,.915]
    for x,label in zip(columns, ['추가 위치','상자 1 + 2','마커 노출']):
        fig.text(x,.815,label,ha='center',fontsize=11,weight='bold')
    for i,r in enumerate(rows):
        a, b = r['before_pct'], r['walls_pct']
        ax.barh(i,a,.49,color=OLD)
        ax.barh(i,b-a,.49,left=a,color=AGAIN)
        ax.text(a-1.3,i,f'{a:.1f}%',ha='right',va='center',color='white',weight='bold',fontsize=11)
        ax.text(b+1.2,i,f'{b:.1f}%',va='center',color=AGAIN,weight='bold',fontsize=11)
        y = .775-(i+.5)*.585/len(rows)
        for x,txt in zip(columns,[f"+{r['added']}곳",f"{r['faces1']} + {r['faces2']}면",f"{r['tags']}/3"]):
            fig.text(x,y,txt,ha='center',va='center',color=AGAIN if x==columns[0] else INK,
                     weight='bold',fontsize=12)
    n = len(rows)*len(SITES)
    before = sum(r['west_before']+r['east_before'] for r in rows)
    new = sum(r['added'] for r in rows)
    fig.text(.043,.092,f'양쪽 벽 평균     {before/n:.1%}  →  {(before+new)/n:.1%}      ·      미관측 {n-before}건 중 {new}건 추가 관측',weight='bold',fontsize=13)
    fig.text(.043,.046,'각 조건 1회    /    벽과 마커는 거리·화각·입사각·가림을 통과한 표본 3개 이상으로 추정했습니다. 영상 판독은 껐습니다.',fontsize=11,color=MUTED)
    return fig



def blind_spots(results, grid, boxes, diagnostic):
    colors = [AGAIN, '#e3ae44', MISS, '#596378']
    fig = plt.figure(figsize=(15, 9.8))
    heading(fig,'긴 벽의 남은 사각지대',f'출발 조건 {len(results)}개   /   같은 위치에서 관측에 성공한 횟수')
    possible = np.array([v['feasible_centres']>0 for v in diagnostic])
    for k,title in enumerate(['재방문 전','재방문 후']):
        field = 'samples' if k else 'before_samples'
        seen = np.array([[v[field]>=3 for v in r[2]] for r in results]).sum(axis=0)
        groups = np.select([seen==len(results),seen>0,possible],[0,1,2],default=3)
        stats = np.bincount(groups,minlength=4)
        ax = fig.add_axes([.032+.313*k,.146,.298,.63])
        base(ax,grid)
        for b in boxes:
            ax.add_patch(Polygon(b.vertices, fc=PAPER, ec='#955c16',lw=1.0))
        for (_,_,_,x,y,n),color_id in zip(SITES,groups):
            ax.plot([x-.15*n]*2,[y-.111,y+.111],color=colors[color_id],lw=5.2,solid_capstyle='butt')
        ax.set_title(title,fontsize=15,pad=16,weight='bold')
        ax.text(.5,-.06,f'항상 관측  {stats[0]}곳     /     항상 미관측  {stats[2]+stats[3]}곳',
                transform=ax.transAxes,ha='center',fontsize=11.5)
    fig.text(.685,.776,'재방문 후 위치별 결과',fontsize=15,weight='bold')
    for m,(label,num,col) in enumerate(zip(['모두 관측','일부 주행에서 관측','모두 미관측 · 후보 있음','모두 미관측 · 후보 없음'],stats,colors)):
        y = .703-.074*m
        fig.text(.685,y,'■',color=col,fontsize=17)
        fig.text(.71,y,label,fontsize=12)
        fig.text(.95,y,f'{num}곳',ha='right',fontsize=14,weight='bold')
    fig.text(.685,.418,'후보 위치는 어떻게 찾았나',fontsize=13,weight='bold')
    fig.text(.685,.362,'평가용 지도에서 로봇이 갈 수 있는 영역을\n5 cm 간격으로 나누고, 각 지점에서 표지를\n정면으로 보도록 카메라를 돌려 계산했습니다.\n\n후보가 없는 위치도 격자 사이의 다른 자세에서\n보일 가능성은 남아 있습니다.',fontsize=11.5,color=MUTED,linespacing=1.65,va='top')
    fig.text(.043,.04,'벽 161곳을 모두 분모에 포함했습니다. 후보 위치는 주행이 끝난 뒤 분석에만 썼습니다. 실제 마커 ID 판독은 하지 않았습니다.',fontsize=11,color=MUTED)
    return fig


def export(results, grid, boxes, diagnostic):
    key = {r[0][0]['case']: r for r in results}
    paired = [key[k] for k in ('origin', 'aisle') for _ in range(2)]
    pages = [('overview',summary(results)),('routes',comparison(paired,grid,boxes,True)),
             ('walls',blind_spots(results,grid,boxes,diagnostic)),
             ('front',comparison(results[:4],grid,boxes)),('heading',comparison(results[4:],grid,boxes))]
    with PdfPages(HERE/'report.pdf') as pdf:
        for name, fig in pages:
            pdf.savefig(fig)
            fig.savefig(HERE/(name+'.png'),dpi=135)
            plt.close(fig)
