"""Common-scale route, camera and wall observations from recorded world poses."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Wedge

from render import base, plt, INK, MUTED
from measure import SITES
from score_exposure import BUNDLED, camera_calibration

HERE = Path(__file__).resolve().parent
LAP, TOUR, SEEN, MISS, START = '#295da7', '#7d43a4', '#03866f', '#db4659', '#b32d68'
PAPER = '#ffc566'


def heading(fig,title,note):
    fig.text(.043,.951,'092909     /     ROS 2 JAZZY      ·      SLAM TOUR',fontsize=11,color=MUTED,weight='bold')
    fig.text(.043,.895,title,fontsize=23,weight='bold')
    fig.text(.957,.899,note,fontsize=11,ha='right',color=MUTED)
    fig.add_artist(Line2D([.043,.957],[.87,.87],color='#cfdae4',lw=1))


def map_panel(ax, result, grid, boxes):
    (row,trace,after,extra,_),counts,sites = result
    base(ax,grid)
    for i,b in enumerate(boxes,1):
        ax.add_patch(Polygon(b.vertices,fc=PAPER,ec='#955c16',lw=1,zorder=6))
        ax.text(*b.vertices.mean(0),str(i),ha='center',va='center',weight='bold',fontsize=9,zorder=7)
    ax.plot(*trace[:len(trace)-len(after)+1,1:3].T,lw=1.5,color=LAP)
    if len(after):
        ax.plot(*after[:,1:3].T,lw=1.8,color=TOUR)
    dist = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(trace[:,1:3],axis=0),axis=1))]
    _,x,y,a = trace[np.searchsorted(dist,np.arange(1.4,dist[-1],3.4))].T
    ax.quiver(x,y,np.cos(a),np.sin(a),color=INK,scale_units='xy',angles='xy',scale=1.8,
              width=.006,headwidth=4,headlength=5,zorder=4)
    points = np.array([(s[3]-.17*s[5],s[4]) for s in SITES])
    ax.scatter(*points.T,marker='s',s=11,c=np.where(counts>=3,SEEN,MISS),lw=.2,ec='white',zorder=5)
    ax.scatter(*trace[0,1:3],marker='*',color=START,s=145,ec='white',lw=.7,zorder=8)
    ax.scatter(*trace[-1,1:3],marker='o' if row['completed'] else 'X',s=63,
               color=INK if row['completed'] else MISS,ec='white',lw=.6,zorder=9)
    for p in extra:
        ax.scatter(*p,marker='+',color=MISS,s=80,zorder=10)


def maps(items,grid,boxes,comparison=False,*,axis=False):
    fig = plt.figure(figsize=(16,10))
    heading(fig,'긴 벽 방향 재선택' if axis else ('관측 방식에 따른 주행 경로' if comparison else '출발 조건별 벽과 상자 관측'),
            '서쪽 79곳  ·  동쪽 82곳     /     전체 주행 기록 기준')
    for j,result in enumerate(items):
        row = result[0][0]
        cx = .155+j*.231
        def label(y,text,size=11,c=INK,weight='normal'):
            fig.text(cx,y,text,ha='center',fontsize=size,color=c,weight=weight)
        version = ['  ·  이전','  ·  수정 후'][j%2] if comparison else ''
        if axis:
            version = ['  ·  기존','  ·  회전 확대','  ·  방향 보완','  ·  방향 보완'][j]
        label(.821,row['start_label']+version,14 if axis else 15,INK,'bold')
        ax = fig.add_axes([cx-.106,.277,.212,.525])
        map_panel(ax,result,grid,boxes)
        label(.234,f"양쪽 벽 {row['walls_pct']:.1f}%   ·   {row['west']+row['east']}/161",14,SEEN,'bold')
        label(.198,f"서쪽 {row['west']}/79    동쪽 {row['east']}/82    회전 {row['sweeps']}회",11,MUTED)
        label(.157,f"상자  {row['faces1']} + {row['faces2']}면     마커  {row['tags']}/3",12,
              INK if row['complete_views'] else MISS,'bold')
        status = '종료' if row['completed'] else '중단'
        label(.121,f"{status} {row['end_sec']:.1f}초     ·     {row['metres']:.1f} m",11,MUTED)
    fig.add_artist(Line2D([.043,.957],[.097,.097],color='#cfdae4',lw=1))
    for x,text,c in [(.043,'★ 출발',START),(.115,'━ 우수법',LAP),(.21,'━ 상자 조사',TOUR),(.332,'■ 관측',SEEN),(.408,'■ 미관측',MISS)]:
        fig.text(x,.055,text,color=c,weight='bold',fontsize=11)
    fig.text(.514,.055,'화살표는 카메라 방향    ·    ● 종료    × 중단',fontsize=10.5)
    fig.text(.957,.055,'예상 노출 3회 이상 기준    ·    영상 판독 없음',ha='right',fontsize=10.5,color=MUTED)
    return fig


def summary(pairs):
    fig=plt.figure(figsize=(15,9.4))
    heading(fig,'양쪽 벽 관측률과 상자별 확인 면 수','같은 출발 자세 8개    ·    각 조건 1회')
    ax=fig.add_axes([.165,.183,.49,.603])
    ax.set(xlim=(0,100),ylim=(-.5,len(pairs)-.5),yticks=range(len(pairs)),xticks=range(0,101,20))
    ax.set_yticklabels([pair[0][0][0]['start_label'] for pair in pairs],fontsize=13)
    ax.set_xticklabels([f'{v}%' for v in range(0,101,20)],fontsize=10,color=MUTED)
    ax.invert_yaxis()
    ax.xaxis.grid(color='#dfe7ed')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i,pair in enumerate(pairs):
        old,new = [res[0][0] for res in pair]
        y = .786-(i+.5)*.603/len(pairs)
        ax.barh(i-.15,old['walls_pct'],.24,color='#a6b7cb')
        ax.barh(i+.15,new['walls_pct'],.24,color=SEEN)
        for dy,row in [(-.15,old),(.15,new)]:
            ax.text(row['walls_pct']+1.4,i+dy,f"{row['walls_pct']:.1f}%",va='center',fontsize=11,
                    color=MUTED if dy<0 else SEEN,weight='bold')
        for x,key in [(.701,'faces1'),(.792,'faces2'),(.897,'tags')]:
            maximum = 3 if key=='tags' else 4
            fig.text(x,y,f'{old[key]}  →  {new[key]}',ha='center',va='center',fontsize=13,weight='bold',
                     color=INK if new[key]==maximum else MISS)
        if i>0:
            fig.add_artist(Line2D([.652,.953],[y+.5*.603/len(pairs)]*2,color='#e0e7ed',lw=.8))
    for x,label in [(.701,'상자 1  /  4면'),(.792,'상자 2  /  4면'),(.897,'마커  /  3개')]:
        fig.text(x,.815,label,fontsize=11,ha='center',weight='bold')
    fig.text(.165,.815,'■ 이전',fontsize=12,color='#70869e',weight='bold')
    fig.text(.245,.815,'■ 관측 우선',fontsize=12,color=SEEN,weight='bold')
    early, full = [[sum(pair[k][0][0]['west'+suffix]+pair[k][0][0]['east'+suffix] for pair in pairs)
                    / (len(SITES)*len(pairs)) for k in range(2)] for suffix in ('_600','')]
    fig.text(.044,.092,f'평균 벽 관측률    첫 600초   {early[0]:.1%} → {early[1]:.1%}       /       종료까지   {full[0]:.1%} → {full[1]:.1%}',fontsize=12,weight='bold')
    fig.text(.957,.092,'그래프는 종료 시점 기준    ·    실행 상한 680초 → 1,200초',ha='right',fontsize=11,color=MUTED)
    fig.text(.044,.048,'벽과 마커는 거리·화각·입사각·가림을 통과한 예상 노출 3회가 기준입니다. 상자의 면 수는 주행기가 확인한 기록입니다.',fontsize=11,color=MUTED)
    return fig


def frequencies(pairs,grid,boxes):
    fig=plt.figure(figsize=(15,10))
    heading(fig,'어느 벽이 계속 보이지 않았나','서쪽과 동쪽 벽에 가상 마커를 25 cm 간격으로 배치해 평가')
    colors=['#d34458','#f27568','#fba881','#f6c99b','#f5dfb8','#9fd9ca','#51b8a1','#058d7a','#005d57']
    for k,title in enumerate(['이전','관측 우선']):
        seen=np.array([pair[k][1]>=3 for pair in pairs]).sum(axis=0)
        ax=fig.add_axes([.038+.335*k,.142,.31,.643])
        base(ax,grid)
        for i,b in enumerate(boxes,1):
            ax.add_patch(Polygon(b.vertices,fc=PAPER,ec='#955c16',lw=1))
            ax.text(*b.vertices.mean(0),str(i),ha='center',va='center',fontsize=10)
        for j,(side,i,h,x,y,n) in enumerate(SITES):
            ax.plot([x-.15*n]*2,[y-.113,y+.113],color=colors[seen[j]],lw=5,solid_capstyle='butt')
        ax.set_title(title,fontsize=16,pad=17,weight='bold')
        ax.text(.5,-.055,f'8회 모두 미관측   {sum(seen==0)}곳    /    항상 관측   {sum(seen==8)}곳',
                transform=ax.transAxes,ha='center',fontsize=11.5,color=INK)
        if k:
            stats = []
            for side,label in [('west','서쪽'),('east','동쪽')]:
                keep=np.array([s[0]==side for s in SITES])
                stats.append((label,f"{seen[keep].mean()/len(pairs):.1%}",f"8회 모두 미관측  {sum(seen[keep]==0)} / {keep.sum()}곳"))
    fig.text(.727,.775,'수정 후 평균 관측률',fontsize=15,weight='bold')
    for j,(label,rate,detail) in enumerate(stats):
        y=.696-j*.161
        fig.text(.727,y,label,fontsize=15,weight='bold')
        fig.text(.945,y,rate,fontsize=24,ha='right',weight='bold',color=SEEN)
        fig.text(.727,y-.046,detail,fontsize=12,color=MUTED)
    fig.text(.727,.377,'관측 기준을 충족한 주행 수',fontsize=13,weight='bold')
    for i,c in enumerate(colors):
        x=.736+i*.025
        fig.text(x,.323,'■',fontsize=22,color=c,ha='center')
        fig.text(x,.292,str(i),fontsize=10,ha='center',color=MUTED)
    fig.text(.727,.198,'진한 빨강은 여덟 번 모두 놓친 곳입니다.\n벽의 돌출부와 다리 뒤에서는 위치가\n조금만 달라져도 시야가 달라집니다.',fontsize=11.5,color=MUTED,linespacing=1.6)
    fig.text(.043,.037,'각 주행 종료까지 화각·거리·입사각·가림 조건을 통과한 표본 3회 이상을 관측으로 집계했습니다. 실제 마커 ID를 판독하지 않았습니다.',fontsize=11,color=MUTED)
    return fig


def sight_polygon(grid, eye, yaw, left, right):
    """Clip the illustrated FOV at occupied or unknown cells of the evaluation grid."""
    assert grid.origin_yaw==0.
    angles = yaw+np.deg2rad(np.linspace(right,left,241))
    rays = np.column_stack([np.cos(angles),np.sin(angles)])
    distance = np.linspace(0.,1.8,1+int(np.ceil(1.8/(grid.resolution/5))))
    beam = eye+rays[:,None,:]*distance[None,:,None]
    ix,iy = np.floor((beam-[grid.origin_x,grid.origin_y])/grid.resolution).astype(int).transpose(2,0,1)
    inside = (ix>=0)&(iy>=0)&(ix<grid.width)&(iy<grid.height)
    blocked = ~inside | (grid.data[np.where(inside,iy*grid.width+ix,0)]!=0)
    first = np.where(blocked.any(axis=1),blocked.argmax(axis=1),len(distance)-1)
    return np.vstack([eye,beam[np.arange(len(rays)),first]])


def camera_page(result, grid, boxes, markers):
    (row,trace,_,_,exposures),_,_ = result
    fig=plt.figure(figsize=(15,7.7))
    heading(fig,'기록된 경로로 추정한 마커 시야',row['start_label']+' 출발     /     실제 기록한 자세로 투영')
    width,_,k,*_=camera_calibration(BUNDLED,640)
    left,right = [np.rad2deg(np.arctan((k[2]-(width-1)*edge)/k[0])) for edge in (.08,.92)]
    for j,(tag,label) in enumerate(((817,'동쪽 벽'),(42,'상자 1'),(43,'상자 2'))):
        cx = .182+.318*j
        ids = exposures[str(tag)]
        marker = next(m for m in markers if m['id']==tag)
        target=np.array([marker['x'],marker['y']])
        if not ids:
            raise ValueError('Choose a run with all three exposures')
        # Select a measured valid exposure near the optical axis. No interpolated frames.
        _,x,y,a = trace[ids].T
        c,s = np.cos(a),np.sin(a)
        score = abs((target[0]-x)*s-(target[1]-y)*c)
        index=ids[int(score.argmin())]
        stamp,x,y,yaw=trace[index]
        eye = np.array([x+.08*np.cos(yaw),y+.08*np.sin(yaw)])
        centre = (eye+target)/2
        ax=fig.add_axes([cx-.144,.216,.288,.55])
        base(ax,grid)
        ax.set(xlim=centre[0]+np.array([-1.7,1.7]),ylim=centre[1]+np.array([-1.7,1.7]))
        for b in boxes:
            ax.add_patch(Polygon(b.vertices,fc=PAPER,ec='#955c16',lw=1.2,zorder=2))
        ax.plot(*trace[max(0,index-85):index+1,1:3].T,color=TOUR,lw=2,zorder=3)
        ax.add_patch(Wedge(eye,1.8,np.rad2deg(yaw)+right,np.rad2deg(yaw)+left,
                           fc='none',ec='#6c877e',ls='--',lw=1,alpha=.65,zorder=4))
        ax.add_patch(Polygon(sight_polygon(grid,eye,yaw,left,right),
                             fc='#68d7bc',ec=SEEN,lw=1.3,alpha=.48,zorder=4))
        ax.plot(*np.stack([eye,target]).T,color=SEEN,lw=1.5,ls='--',zorder=5)
        ax.add_patch(plt.Circle((x,y),.22,fc='#1d466d',ec='white',lw=1.2,zorder=6))
        ax.annotate('',xy=eye+.34*np.array([np.cos(yaw),np.sin(yaw)]),xytext=(x,y),
                    arrowprops=dict(arrowstyle='-|>',color='#0d223a',lw=2,mutation_scale=15),zorder=7)
        ax.scatter(*target,s=115,marker='s',fc=START,ec='white',lw=1.2,zorder=8)
        fig.text(cx,.802,f'{label}   ·   {tag}번',ha='center',fontsize=15,weight='bold')
        fig.text(cx,.164,f'{stamp:.1f}초    ·    거리 {np.linalg.norm(eye-target):.2f} m',ha='center',fontsize=13,weight='bold')
        fig.text(cx,.117,f'주행 전체에서 예상 노출 {len(ids)}회',ha='center',color=SEEN,fontsize=12)
    fig.text(.043,.045,'분홍 사각형은 평가용 마커 위치입니다. 점선은 1.8 m 화각, 초록색은 가림을 반영한 시야, 보라색은 직전 8.5초의 경로입니다. 영상 판독은 하지 않았습니다.',color=MUTED,fontsize=10.8)
    return fig


def export(pairs,grid,boxes):
    import json
    by_name={pair[1][0][0]['case']:pair for pair in pairs}
    selected = [item for case in ('origin','post') for item in by_name[case]]
    current = [pair[1] for pair in pairs]
    sample = next((res for res in current if res[0][0]['case']=='post' and res[0][0]['tags']==3),
                  next((res for res in current if res[0][0]['tags']==3),None))
    figures=[('overview',summary(pairs)),('comparison',maps(selected,grid,boxes,True)),
             ('walls',frequencies(pairs,grid,boxes)),
             ('front',maps(current[:4],grid,boxes)),('heading',maps(current[4:],grid,boxes))]
    if sample:
        markers=json.loads((HERE/sample[0][0]['name']/'world/markers.json').read_text())
        figures.append(('camera',camera_page(sample,grid,boxes,markers)))
    with PdfPages(HERE/'report.pdf') as pdf:
        for name,fig in figures:
            pdf.savefig(fig)
            fig.savefig(HERE/(name+'.png'),dpi=135)
            plt.close(fig)
