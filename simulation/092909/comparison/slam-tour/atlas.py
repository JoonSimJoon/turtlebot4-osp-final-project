"""Map the A estimate and both ROS runs on each verified scene."""
import csv
import json
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from evaluate import HERE, BEFORE, SITES, cases, load, measures
from report import load_run, score, plt
from render import INK, MUTED, RED, base, landmarks, heading, label

PALETTE = ['#07806c', '#3561af', '#bc5516']
TITLES = ['A    지도 사전 제공 · 추정', 'C    기존 SLAM 주행', 'D    새 SLAM 주행']
FONT = {'font.sans-serif':['Apple SD Gothic Neo','NanumGothic','Noto Sans CJK KR'],
        'axes.unicode_minus':False, 'pdf.fonttype':42}


def read(root):
    with (root/'comparison.csv').open() as f:
        return {r['name']:{k:json.loads(v.lower()) if v.lower() in ('true','false') else
                    float(v) if v.replace('.','',1).lstrip('-').isdigit() else v
                    for k,v in r.items()} for r in csv.DictReader(f)}


def ok(row):
    return row['completed'] and row['faces1']==row['faces2']==4 and not (row['missed'] or row['extra'])


def status(r):
    if not r['completed']:
        return '우수법 중단' if not r['lap'] else '상자 조사 중단'
    if r['missed'] or r['extra']:
        return '누락 또는 오검출'
    return '여덟 면 확인' if ok(r) else '일부 면 미확인'


def page(name, i, c, d):
    g, boxes, (a, _, old) = load(name)
    grid, trace, markers = load_run(HERE/name,native=True)
    assert np.array_equal(grid.data, g.data)
    stats = score(grid,trace,markers,SITES,native=True)
    points = {(s,u,v):n for s in ('west','east') for u,v,n in stats[s]['sites']}
    counts = [points[s[:3]] for s in SITES]
    samples = [a['counts'],old['counts'],counts]
    rows = [a['row'],c,d]
    tracks = [a['poses'],old['poses'],trace]
    fig = plt.figure(figsize=(16,9.6))
    heading(fig,f'092909    /    {i:02d} OF 14     ·     {name.upper()}',label(name)+'   |   우수법 이후 상자 조사 경로')
    fig.text(.96,.934,'외곽 벽 · 다리 · 출발 자세 고정',ha='right',fontsize=11,color=MUTED)
    fig.text(.96,.895,'A는 운동 모델 추정치, C와 D는 ROS 2 주행 기록',ha='right',fontsize=12,weight='bold')
    overlay = fig.add_axes([.742,.232,.222,.565])
    base(overlay, g)
    fig.text(.853,.823,'상자 조사 구간 중첩',fontsize=15,ha='center',weight='bold')
    for k,(r,t,col) in enumerate(zip(rows,tracks,PALETTE)):
        x = .148+.235*k
        def note(y, text, size=11, color=INK, weight='normal'):
            fig.text(x,y,text,fontsize=size,color=color,ha='center',weight=weight)
        note(.823,TITLES[k],15,col,'bold')
        ax = fig.add_axes([x-.111,.232,.222,.565])
        base(ax, g)
        idx = np.searchsorted(t[:,0],r['lap_sec']) if r['lap_sec'] else len(t)
        tail = t[idx:]
        ax.plot(*t[:idx+1,1:3].T,lw=1.35,color='#8896aa')
        ax.plot(*tail[:,1:3].T,lw=1.9,color=col)
        overlay.plot(*tail[:,1:3].T,lw=[2.3,1.9,1.5][k],color=col,ls=['-','--',':'][k])
        for target in (ax,overlay):
            if len(tail):
                target.scatter(*tail[0,1:3],fc='white',ec=col,s=32,lw=1.5,zorder=4)
            if k and not r['completed']:
                target.scatter(*t[-1,1:3],marker='X',color=RED,s=80,ec='white',lw=.7,zorder=8)
        _,xx,yy,yaw = tail[::65].T
        ax.quiver(xx,yy,np.cos(yaw),np.sin(yaw),angles='xy',scale_units='xy',scale=1.65,
                  color=INK,width=.0065,headwidth=4,headlength=4.5,zorder=4)
        pts = np.array([[s[3]-.145*s[5],s[4]] for s in SITES])
        ax.scatter(*pts.T,s=7,marker='s',lw=0,c=np.where(np.array(samples[k])>=3,'#0a9f87','#ee6071'))
        landmarks(ax,boxes)
        metres = measures(tail)[0] if len(tail) else None
        note(.194,f"전체 {r['end_sec']:.1f}초   ·   {measures(t)[0]:.1f} m",14,col,'bold')
        note(.157,f"상자 조사 {r['post_lap_sec']:.1f}초   ·   {metres:.1f} m" if len(tail) else "우수법 중단 · 조사 미진입")
        note(.122,f"양쪽 벽 {r['walls_pct']:.1f}%   ·   확인 면 {int(r['faces1'])} + {int(r['faces2'])}")
        tag = lambda n: int(r['samples_'+n] if k==0 else r[n+'_samples'])
        note(.088,f"42번 {tag('42')}회   ·   43번 {tag('43')}회",11,MUTED)
    landmarks(overlay,boxes)
    x = .853
    note(.194,'A 실선    C 파선    D 점선',13,INK,'bold')
    note(.157,'C  '+status(c),11,PALETTE[1] if ok(c) else RED)
    note(.122,'D  '+status(d),11,PALETTE[2] if ok(d) else RED)
    note(.088,f"조사 시간 변화   {d['post_lap_sec']-c['post_lap_sec']:+.1f}초" if ok(c) and ok(d) else
         '동일 완료 조건의 시간 비교에서 제외',11,MUTED)
    fig.add_artist(Line2D([.04,.96],[.064,.064],transform=fig.transFigure,color='#d1dee9'))
    fig.text(.04,.028,'★ 출발   회색은 우수법   ○ 조사 시작   화살표는 카메라 방향   × 중단',fontsize=10.5,color=MUTED)
    fig.text(.96,.028,'첫 600초 예상 노출 3회 이상은 초록, 미달은 분홍   ·   영상 판독 없음',
             fontsize=10.5,color=MUTED,ha='right')
    return fig


def overview(before, after):
    fig = plt.figure(figsize=(15.8,10))
    heading(fig, '092909    /    14개 배치    ·    우수법과 상자 조사', '상자 조사 시간과 여덟 면 확인 결과')
    fig.text(.96,.903,'A  지도 제공 추정     C  기존 ROS     D  새 ROS',fontsize=13,ha='right',weight='bold')
    valid = [n for n in after if ok(before[n]) and ok(after[n])]
    start = .759
    height = .046
    def write(x,y,s,color=INK,bold=False,size=11,align='center'):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=align,va='center')
    for x,title in zip((.09,.306,.503,.566,.629,.707,.784,.859,.93),
                       ('상자 배치','전체 시간 (초)','A','C','D','조사 Δ초','D 확인 면','D 벽면','D 마커')):
        write(x,.827,title,INK,True,12)
    def pos(t):
        return .163+.28*(t-440)/260
    for t in (450,500,550,600,650,700):
        x=pos(t)
        write(x,.798,str(t),RED if t==600 else MUTED,size=9)
        fig.add_artist(Line2D([x,x],[.13,.78],transform=fig.transFigure,color='#ec9c9c' if t==600 else '#dbe4ed',lw=.8))
    for i,(n,d) in enumerate(after.items()):
        c=before[n]
        a=json.loads((HERE.parent/'oracle'/'traces'/n/'summary.json').read_text())[0]['row']
        y=start-height*i
        write(.043,y,label(n),bold=True,align='left')
        for j,(r,col) in enumerate(zip((a,c,d),PALETTE)):
            t=r['end_sec']
            marker=['o','s','D'][j] if not j or ok(r) else 'X'
            fig.add_artist(Line2D([pos(t)],[y+.009*(1-j)],transform=fig.transFigure,
                                  marker=marker,markersize=8,mec='white',mew=.7,color=col))
            write(.503+j*.063,y,f'{t:.1f}',col,True)
        delta = d['post_lap_sec']-c['post_lap_sec'] if n in valid else 0
        write(.707,y,f'{delta:+.1f}' if n in valid else '—', PALETTE[0] if delta<0 else RED,True)
        write(.784,y,f"{int(d['faces1'])} + {int(d['faces2'])}", INK if ok(d) else RED)
        write(.859,y,f"{d['walls_pct']:.1f}%")
        tags=sum(d[t+'_samples']>=3 for t in ('42','43'))
        write(.93,y,str(tags)+' / 2', PALETTE[0] if tags==2 else RED)
        fig.add_artist(Line2D([.04,.96],[y-.023,y-.023],transform=fig.transFigure,color='#e1e9ef',lw=.65))
    write(.042,.086,f'조사 Δ초는 우수법 이후 D 시간에서 C 시간을 뺀 값입니다. 두 버전 모두 여덟 면을 확인하고 정상 종료한 {len(valid)}개 배치만 비교했습니다.',MUTED,align='left')
    write(.042,.049,'× 는 미완료 또는 상자 누락입니다. 벽면은 서쪽과 동쪽 161곳, 마커는 42번과 43번의 첫 600초 예상 노출 3회 기준입니다. 영상 해독은 껐습니다.',MUTED,align='left')
    return fig


if __name__=='__main__':
    plt.rcParams.update(FONT)
    old, new = read(BEFORE), read(HERE)
    with PdfPages(HERE/'routes.pdf') as pdf:
        for i,n in enumerate(['overview',*cases()]):
            page_fig = overview(old,new) if not i else page(n,i,old[n],new[n])
            pdf.savefig(page_fig)
            page_fig.savefig(HERE/f'{n}.png',dpi=123)
            plt.close(page_fig)
