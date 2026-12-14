"""Consistent world-frame plots of the first metre and the full recorded tracks."""
import math

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

from trials import HERE, LAYOUT
from render import base, load_geometry, INK, MUTED, RED, SITES

WALL, BOX, SPAWN, ENTRY = '#376dae', '#00816e', '#b12f6a', '#8245ba'


def header(fig, title, section, note):
    fig.text(.038,.953,'092909    /    ROS 2 JAZZY     ·     D     /     '+section,fontsize=11,
             color=MUTED,weight='bold')
    fig.text(.038,.901,title,fontsize=23,weight='bold')
    fig.text(.962,.905,note,ha='right',fontsize=11.5,color=MUTED)
    fig.add_artist(Line2D([.038,.962],[.878,.878],lw=1,color='#cfdae4'))


def start_arrow(ax, r, length, width):
    x,y,a=r['start_x'],r['start_y'],math.radians(r['yaw_deg'])
    ax.annotate('',xy=(x+length*math.cos(a),y+length*math.sin(a)),xytext=(x,y),
                arrowprops=dict(arrowstyle='-|>',mutation_scale=14,color=SPAWN,lw=width,
                                shrinkA=0,shrinkB=0),zorder=12)


def departure_page(results, g, boxes):
    fig=plt.figure(figsize=(16,10.6))
    header(fig,'출발점에서 1 m 벗어나기까지','출발 구간 확대',
           '좌표와 장애물은 실제 배치 기준   ·   모든 그림은 북쪽이 위')
    cells=g.data.reshape(g.height,g.width)
    x,y,res=g.origin_x,g.origin_y,g.resolution
    extent=(x,x+g.width*res,y,y+g.height*res)
    colors=ListedColormap(['#e7edf2','#fbfcfd','#46596c'])
    for k,((r,t,*_),_) in enumerate(results):
        cx=.153+.232*(k%4)
        bottom=.532-.395*(k//4)
        ax=fig.add_axes([cx-.096,bottom,.192,.29])
        ax.imshow(np.where(cells<0,0,np.where(cells>25,2,1)),origin='lower',
                  extent=extent,cmap=colors,interpolation='nearest',vmin=0,vmax=2)
        for b in boxes:
            ax.add_patch(Polygon(b.vertices,fc='#ffcc70',ec='#b57315',lw=1.1))
        sx,sy=r['start_x'],r['start_y']
        ax.add_patch(Circle((sx,sy),1,ec='#b3c1ce',fc='none',ls='--',lw=1.05))
        ax.add_patch(Circle((sx,sy),.22,fc='#f9e3ef',ec=SPAWN,lw=1.25,zorder=5))
        start_arrow(ax,r,.36,2.4)
        ax.scatter(sx,sy,s=25,fc=SPAWN,zorder=13)
        stop=r['one_m_sec']
        sub=t if stop is None else t[t[:,0]<=stop+.005]
        ax.plot(*sub[:,1:3].T,color=BOX,lw=2.8,zorder=4)
        ax.scatter(*sub[-1,1:3],s=50,fc=BOX if stop is not None else RED,ec='white',zorder=7)
        ax.set(xlim=(sx-1.29,sx+1.29),ylim=(sy-1.29,sy+1.29),xticks=[],yticks=[])
        for spine in ax.spines.values():
            spine.set_color('#c9d5df')
        fig.text(cx,bottom+.306,f"{k+1:02d}  {r['start_label']}",ha='center',weight='bold',fontsize=14)
        text='1 m 미도달' if stop is None else f"{stop:.1f}초"
        fig.text(cx,bottom-.027,f"최소 여유 {100*r['gap_m']:.1f} cm   ·   {text}",
                 ha='center',fontsize=11.5,color=INK)
    fig.text(.044,.052,'분홍 원은 로봇 크기, 화살표는 출발 방향입니다. 초록 선은 로봇 중심이 반경 1 m 점선에 이를 때까지 이동한 경로입니다.',fontsize=11.5)
    fig.text(.044,.022,'진회색은 벽과 다리, 노란색은 상자입니다. 최소 여유는 출발 시 로봇 외곽에서 가장 가까운 장애물 또는 미확인 셀까지의 거리입니다.',fontsize=10.5,color=MUTED)
    return fig


def result_state(r):
    if r['false_lap']:
        return '완주 오판'
    if not r['completed']:
        return '조사 중단' if r['lap'] else '우수법 중단'
    return '여덟 면 확인' if r['eight_faces'] else '일부 미확인'


def paths_page(results,g,boxes,offset):
    fig=plt.figure(figsize=(16,10))
    header(fig,'정면 장애물별 주행 경로' if offset==0 else '출발 방향과 주변 공간별 주행 경로',
           f'{offset+1:02d} – {offset+4:02d}', '벽과 책상 다리 92묶음, 상자 두 개 고정   ·   좌표 단위 m')
    sites=np.array([[s[3]-.145*s[5],s[4]] for s in SITES])
    for j,((r,t,after,extra,_),counts) in enumerate(results):
        cx=.151+j*.233
        def text(y,s,size=11,c=INK,bold=False):
            fig.text(cx,y,s,ha='center',fontsize=size,color=c,weight='bold' if bold else 'normal')
        text(.839,f"{offset+j+1:02d}  {r['start_label']}",15,INK,True)
        text(.812,f"({r['start_x']:g}, {r['start_y']:g})   ·   {r['yaw_deg']:g}°",10.8,MUTED)
        ax=fig.add_axes([cx-.105,.26,.21,.535])
        base(ax,g)
        ax.plot(*t[:len(t)-len(after)+1,1:3].T,color=WALL,lw=1.65)
        if len(after):
            ax.plot(*after[:,1:3].T,color=BOX,lw=1.9)
        for i,b in enumerate(boxes,1):
            ax.add_patch(Polygon(b.vertices,fc='#ffc76c',ec='#aa6815',lw=1,zorder=6))
            ax.text(*b.vertices.mean(0),str(i),ha='center',va='center',fontsize=9,weight='bold',zorder=7)
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(t[:,1:3],axis=0),axis=1))]
        idx=np.searchsorted(arc,np.arange(1.7,arc[-1],3.2))
        _,x,y,a=t[idx].T
        ax.quiver(x,y,np.cos(a),np.sin(a),color=INK,angles='xy',scale_units='xy',scale=1.7,
                  width=.006,headwidth=4.3,headlength=5,zorder=5)
        ax.scatter(*sites.T,c=np.where(counts>=3,'#009d84','#ed6273'),marker='s',lw=0,s=9,zorder=4)
        if r['entry_x'] is not None:
            ax.scatter(r['entry_x'],r['entry_y'],s=200,fc='none',ec=ENTRY,lw=1.8,zorder=8)
        ax.scatter(*t[0,1:3],marker='*',s=145,fc=SPAWN,ec='white',lw=.65,zorder=9)
        ax.scatter(*t[-1,1:3],marker='o' if r['completed'] else 'X',color=INK if r['completed'] else RED,
                   s=37 if r['completed'] else 95,ec='white',lw=.8,zorder=9)
        for p in extra:
            ax.scatter(*p,marker='+',color=RED,s=90,zorder=10)
        text(.224,f"{result_state(r)}   {r['end_sec']:.1f}초",14,BOX if r['completed'] and r['eight_faces'] else RED,True)
        text(.185,f"{r['metres']:.1f} m    ·    양쪽 벽 {r['walls_pct']:.1f}%")
        text(.148,f"상자 확인 면   {r['faces1']} + {r['faces2']}" if r['lap'] else '상자 조사 미진입')
        text(.111,'    '.join(f"{tag}번 {r[tag+'_samples']}회" for tag in ('817','42','43')),10.5,MUTED)
    fig.add_artist(Line2D([.04,.96],[.084,.084],color='#cfdae4'))
    for x,s,c in [(.043,'★ 출발',SPAWN),(.108,'○ 복귀 기준점',ENTRY),(.206,'━ 우수법',WALL),(.29,'━ 상자 조사',BOX)]:
        fig.text(x,.048,s,color=c,fontsize=11,weight='bold')
    fig.text(.399,.048,'● 종료    × 중단    화살표는 카메라 방향',fontsize=10.5)
    fig.text(.96,.048,'첫 600초 예상 노출 3회 이상은 초록, 미달은 분홍    ·    영상 판독 없음',ha='right',fontsize=10.5,color=MUTED)
    return fig


def export(results, output=HERE):
    grid,boxes=load_geometry(HERE.parent/'slam-tour'/LAYOUT)
    with PdfPages(output/'routes.pdf') as pdf:
        for filename,fig in [('departures',departure_page(results,grid,boxes)),
                             ('front',paths_page(results[:4],grid,boxes,0)),
                             ('heading',paths_page(results[4:],grid,boxes,4))]:
            pdf.savefig(fig)
            fig.savefig(output/f'{filename}.png',dpi=130)
            plt.close(fig)
