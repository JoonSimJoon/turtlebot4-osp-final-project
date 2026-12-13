"""Render the synchronized traces on the same 092909 occupancy background."""
import csv
import json
import math
import statistics as st

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Polygon
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from measure import HERE, MODES, PREVIOUS, load_geometry, load_run, cases, SITES

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Apple SD Gothic Neo','NanumGothic','Noto Sans CJK KR'],
                     'axes.unicode_minus':False,'pdf.fonttype':42,'text.color':'#172f48','axes.linewidth':.7})
INK, MUTED, RED = '#132e49','#4d667a','#c33c50'
COLORS = ['#047f63','#8648bb','#1269c8']
TITLES = ['A   정답 지도 · 외곽 한 바퀴', 'B   정답 지도 · 자유 순서', 'C   ROS SLAM 기록', 'A + B + C   동선 중첩']
NAMES = {'shift':'두 상자 이동','close':'두 상자 근접','far':'위아래 분리','posts':'다리 사이'}
BOUNDS = (-9.72,3.22,-5.94,14.84)


def label(name):
    return NAMES.get(name,'무작위 '+name[-2:])


def load(name):
    folder = HERE/'traces'/name
    data = json.loads((folder/'summary.json').read_text())
    grid, boxes = load_geometry(PREVIOUS/name)
    for m,d in zip(MODES,data):
        d['poses'] = (np.loadtxt(folder/f'{m}.csv.gz',delimiter=',',skiprows=1)
                      if m!='C' else load_run(PREVIOUS/name,native=True)[1])
    return grid,boxes,data


def base(ax,g):
    cells = g.data.reshape(g.height,g.width)
    x,y,r = g.origin_x,g.origin_y,g.resolution
    ax.imshow(np.where(cells < 0, 0, np.where(cells>=65,2,1)),origin='lower',interpolation='nearest',
              cmap=ListedColormap(['#eef2f6','#ffffff','#718295']),
              extent=(x,x+r*g.width,y,y+r*g.height))
    ax.set(xlim=BOUNDS[:2], ylim=BOUNDS[2:],xticks=[],yticks=[])
    for spine in ax.spines.values():
        spine.set_color('#d9e2ec')
    ax.plot([-8.5,-6.5],[-5.56]*2,lw=1.6,color=INK)
    ax.text(-6.25,-5.56,'2 m',va='center',fontsize=8,bbox=dict(fc='white',ec='none',pad=.9))
    ax.text(2.5,14.26,'N ↑',ha='center',va='center',fontsize=9,color=INK)


def landmarks(ax,boxes):
    for i,box in enumerate(boxes,1):
        ax.add_patch(Polygon(box.vertices, fc='#f9a636', ec='#b15909',lw=.9,zorder=6))
        x,y = box.vertices.mean(0)
        ax.text(x,y,str(i),fontsize=8.5,fontweight='bold',ha='center',va='center',zorder=7)
    ax.scatter(0,0,marker='*',s=117,color=INK,edgecolors='white',lw=.8,zorder=8)


def path_line(ax,d,j,overlap=False):
    trace = d['poses']
    col = COLORS[j]
    _,x,y,yaw = trace.T
    if overlap:
        ax.plot(x,y,color=col,alpha=.88,lw=[2.,1.7,1.2][j],ls=['-','--',':'][j])
    else:
        ax.plot(x,y,color=col,alpha=.93,lw=1.5)
        s = np.r_[0.,np.cumsum(np.hypot(np.diff(x),np.diff(y)))]
        ids = np.searchsorted(s,np.arange(2.,s[-1],4.1))
        ax.quiver(x[ids],y[ids],np.cos(yaw[ids]),np.sin(yaw[ids]),color=col,angles='xy',
                  scale_units='xy',scale=2.45,width=.009,headwidth=3.8,headlength=4.,zorder=4)
        # Equal time spacing for camera headings on measured and planned paths.
        ids = np.arange(50,len(trace),155)
        ax.quiver(x[ids],y[ids],np.cos(yaw[ids]),np.sin(yaw[ids]),color='#364354',alpha=.78,
                  angles='xy',scale_units='xy',scale=1.62,width=.0048,headwidth=4,zorder=4)
        hits = np.array(d['counts'])>=3
        p = np.array([[s[3]-.145*s[5],s[4]] for s in SITES])
        for good, color in ((True,'#0a9f87'),(False,'#ea6771')):
            ax.scatter(*p[hits==good].T,s=7,marker='s',color=color,lw=0,zorder=3)
        if j<2:
            ids = [e['index'] for e in d['events'] if e['mask']]
            ax.scatter(x[ids],y[ids],s=34,fc='white',ec=col,lw=1.5,zorder=5)
        if j==2 and d['row']['status']=='operator_stop':
            ax.scatter(x[-1],y[-1],s=54,marker='X',fc=RED,ec='white',lw=.75,zorder=9)


def heading(fig,sub,title):
    fig.text(.04,.949,sub,fontsize=11,weight='bold',color='#366983')
    fig.text(.04,.895,title,fontsize=23,weight='bold')
    fig.add_artist(Line2D([.04,.96],[.867,.867],transform=fig.transFigure,color='#d1dee9',lw=1))


def page(name,idx):
    g,boxes,data = load(name)
    fig = plt.figure(figsize=(16,9.6))
    heading(fig,f'092909    /    {idx:02d} OF 14     ·     {name.upper()}',label(name)+'  |  정답 지도 경로와 실제 동선')
    fig.text(.96,.935,'고정 벽과 다리 92묶음 유지   /   두 상자 위치만 변경',ha='right',fontsize=11,color=MUTED)
    fig.text(.96,.896,'A·B는 운동 모델 추정치    ·    C는 ROS 시뮬레이션 기록',ha='right',fontsize=12,weight='bold')
    rows = [d['row'] for d in data]
    for j,title in enumerate(TITLES):
        center = .148+.235*j
        color = (COLORS+[INK])[j]
        fig.text(center,.827,title,fontsize=15,ha='center',weight='bold',color=color)
        ax = fig.add_axes([center-.111,.234,.222,.57])
        base(ax,g)
        for k,d in enumerate(data):
            if j==k or j==3:
                path_line(ax,d,k,j==3)
        landmarks(ax,boxes)
        def info(y,txt,size=11,c=INK,bold=False):
            fig.text(center,y,txt,fontsize=size,color=c,ha='center',weight='bold' if bold else 'normal')
        if j==3:
            a,b,c=rows
            info(.196,f"A보다 B가 {a['end_sec']-b['end_sec']:.1f}초 짧음",14,INK,True)
            info(.158,'A  실선    /    B  파선    /    C  점선',11,MUTED)
            if c['status']=='operator_stop':
                info(.122,'C 시간 제한 중단',12,RED,True)
            elif min(c['faces1'],c['faces2'])<4:
                info(.122,'C 상자 조사 미완료',12,RED,True)
            else:
                info(.122,f"C 대비 A {a['end_sec']-c['end_sec']:+.1f}초  ·  B {b['end_sec']-c['end_sec']:+.1f}초")
            info(.087,'같은 축척  ·  모든 경로의 출발 자세 동일',10,MUTED)
            continue
        r=rows[j]
        info(.196,f"{r['end_sec']:.1f}초    ·    {r['metres']:.1f} m",16,color,True)
        lap = '자유 순서' if j==1 else f"외곽 {r['lap_sec']:.1f}초"
        info(.158,f"{lap}    ·    회전 {r['turn_deg']:,.0f}°",11,MUTED)
        info(.122,f"양쪽 벽 {r['walls_pct']:.1f}%   ·   상자 면 {r['faces1']} + {r['faces2']}",11)
        info(.087,f"42번 {r['samples_42']}회    ·    43번 {r['samples_43']}회",11,MUTED)
    fig.add_artist(Line2D([.04,.96],[.064,.064],transform=fig.transFigure,color='#d1dee9',lw=1))
    fig.text(.043,.028,'★ 출발    ○ 상자 관측 계획점    짙은 화살표는 카메라 방향 표본    |    벽의 초록점은 관측 충족, 분홍점은 미달',fontsize=10.5,color=MUTED)
    fig.text(.96,.028,'첫 600초 · 마커 3회 이상 예상 노출 기준 · 영상 해독 없음',fontsize=10.5,color=MUTED,ha='right')
    return fig


def results():
    return {n:[d['row'] for d in json.loads((HERE/'traces'/n/'summary.json').read_text())] for n in cases()}


def paired(rows):
    return rows[2]['status']!='operator_stop' and all(min(r['faces1'],r['faces2'])==4 for r in rows)


def save_averages(allrows):
    entries = []
    for key, group in [('all',list(allrows.values())),('matched',[r for r in allrows.values() if paired(r)])]:
        for mode, rows in zip(MODES,zip(*group)):
            avg = dict(group=key, mode=mode, layouts=len(rows))
            for k in ('end_sec','metres','turn_deg','lap_sec','post_lap_sec','west','east'):
                avg[k] = round(st.mean(r[k] for r in rows),3) if rows[0][k]!=None else None
            avg['walls_pct'] = round(st.mean((r['west']+r['east'])*100/len(SITES) for r in rows),3)
            avg['both_tags'] = sum(r['box_tags']==2 for r in rows)
            avg['eight_faces'] = sum(min(r['faces1'],r['faces2'])==4 for r in rows)
            avg['within_600'] = sum(r['status']!='operator_stop' and r['end_sec']<=600 for r in rows)
            entries.append(avg)
    with (HERE/'averages.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=entries[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(entries)


def overview(rows):
    fig = plt.figure(figsize=(16,9.6))
    common = [r for r in rows.values() if paired(r)]
    heading(fig,'092909    /    14 LAYOUTS      ·      경로 비교','14개 배치의 정답 지도 경로와 SLAM 주행 시간')
    fig.text(.96,.932,'A·B는 정답 지도를 입력한 오프라인 계산    /    C는 ROS 주행 기록',fontsize=12,ha='right',color=MUTED)
    fig.text(.96,.894,'상자 두 개의 여덟 면을 확인하고 종료한 '+str(len(common))+'개 배치의 평균',fontsize=12,ha='right',weight='bold')
    for j,group in enumerate(zip(*common)):
        x = .046+j*.316
        fig.text(x,.821,TITLES[j],fontsize=14,color=COLORS[j],weight='bold')
        fig.text(x,.77,f"{st.mean(r['end_sec'] for r in group):.1f}초   ·   {st.mean(r['metres'] for r in group):.1f} m",fontsize=22,weight='bold')
    ax=fig.add_axes([.035,.095,.925,.646])
    ax.axis('off')
    ax.set(xlim=(0,100),ylim=(-.45,14.85))
    for x,title in ((.6,'배치'),(14,'시간 비교  (초)'),(51,'A'),(58,'B'),(65,'C'),(72,'C - A'),(79,'C - B'),(88,'C 조사 결과')):
        ax.text(x,14.25,title,color=MUTED,fontsize=11,weight='bold',va='center')
    scale=lambda t:14+(t-430)*.134
    for t in [450,500,550,600,650]:
        ax.text(scale(t),13.78,str(t),ha='center',fontsize=8,color=MUTED)
        ax.plot([scale(t)]*2,[-.38,13.62],color=('#cb7c73' if t==600 else '#d9e1ea'),ls='--',lw=1)
    for i,(name,rr) in enumerate(rows.items()):
        y=13-i
        if i%2==0:
            ax.axhspan(y-.44,y+.44,color='#f2f6f9',zorder=-1)
        ax.text(.6,y,label(name),va='center',fontsize=12,weight='bold')
        times=[v['end_sec'] for v in rr]
        ax.plot([scale(min(times)),scale(max(times))],[y,y],lw=2,color='#adc1cb')
        for j,t in enumerate(times):
            ax.scatter(scale(t),y,s=62,marker=['o','s','D'][j],fc=COLORS[j],edgecolors='white',lw=.75,zorder=4)
            ax.text(51+7*j,y,f'{t:.1f}',fontsize=12,va='center',color=COLORS[j],weight='bold')
        for j,t in enumerate(times[:2]):
            ax.text(72+7*j,y,f'{times[2]-t:.1f}' if paired(rr) else '—',va='center',fontsize=11)
        note='시간 제한 중단' if rr[2]['status']=='operator_stop' else ('상자 2 누락' if rr[2]['missed'] else '8면 확인')
        ax.text(88,y,note,fontsize=11,color=MUTED if paired(rr) else RED,va='center')
    fig.text(.042,.057,'점선 600초는 임무 시간 목표입니다. 중단 또는 누락이 있던 세 배치는 평균과 시간 차이 계산에서 제외했습니다.',fontsize=11,color=INK)
    fig.text(.042,.026,'A는 외곽 순환 후 상자를 조사합니다. B는 벽과 상자를 섞어서 방문합니다. 두 모델 모두 계획 단계에서 마커 위치를 사용하지 않습니다.',fontsize=10.5,color=MUTED)
    return fig


if __name__ == '__main__':
    rows = results()
    save_averages(rows)
    with PdfPages(HERE/'routes.pdf',metadata={'Title':'092909 동선 비교','CreationDate':None}) as pdf:
        for i,n in enumerate(['overview',*rows]):
            fig = page(n,i) if i else overview(rows)
            fig.savefig(HERE/f'{n}.png',dpi=145)
            pdf.savefig(fig,dpi=180)
            plt.close(fig)
