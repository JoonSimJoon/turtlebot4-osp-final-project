"""Compare the two supplementary drives with the original runs, separately."""
import numpy as np

from atlas import FONT, PALETTE, base, heading, landmarks, label, status, INK, MUTED, RED
from evaluate import HERE, cases, trial, load
from report import plt


def draw_comparison():
    plt.rcParams.update(FONT)
    fig = plt.figure(figsize=(16,9))
    heading(fig,'092909    /    추가 시험    ·    D 동일 코드','배속 변경과 동일 배치 재주행')
    fig.text(.96,.902,'추가 주행은 14회 집계에서 제외',fontsize=13,ha='right',weight='bold')
    for k,(name,group,title) in enumerate([('shift','','배속'), ('shift','realtime','1배속'),
                                          ('far','','배속'), ('far','repeat','배속 재주행')]):
        g, boxes, _ = load(name)
        r, t, tail, _, _ = trial(name,cases()[name],check_run=group)
        center = .148+.235*k
        col = PALETTE[1+k%2]
        ax = fig.add_axes([center-.111,.227,.222,.568])
        base(ax,g)
        ax.plot(*t[:len(t)-len(tail)+1,1:3].T,lw=1.6,color='#8092a8')
        if len(tail):
            ax.plot(*tail[:,1:3].T,lw=1.9,color=col)
            _,x,y,yaw = tail[::75].T
            ax.quiver(x,y,np.cos(yaw),np.sin(yaw),angles='xy',scale_units='xy',scale=1.6,
                      color=INK,width=.0065,headwidth=4,zorder=4)
        if not r['completed']:
            ax.scatter(*t[-1,1:3],marker='X',s=74,color=RED,ec='white',lw=.8,zorder=8)
        landmarks(ax,boxes)
        def text(y,txt,sz=11,color=INK,bold=False):
            fig.text(center,y,txt,fontsize=sz,ha='center',color=color,weight='bold' if bold else 'normal')
        text(.818,label(name)+'   ·   '+title,15,col,True)
        text(.187,f"{r['end_sec']:.1f}초   ·   "+status(r),14,col if r['completed'] else RED,True)
        text(.15,f"외곽 {r['lap_sec']:.1f}초    조사 {r['post_lap_sec']:.1f}초" if len(tail) else "상자 조사 미진입")
        text(.114,f"벽 {r['walls_pct']:.1f}%    확인 면 {r['faces1']} + {r['faces2']}")
        text(.079,f"42번 {r['42_samples']}회    43번 {r['43_samples']}회",11,MUTED)
    fig.text(.04,.025,'회색은 우수법, 색 선은 상자 조사 구간입니다. 화살표는 카메라 방향이며 ×는 중단 위치입니다.',fontsize=11,color=MUTED)
    fig.text(.96,.025,'첫 600초 예상 노출 횟수   ·   영상 판독 없음',ha='right',fontsize=11,color=MUTED)
    fig.savefig(HERE/'checks.png',dpi=120)
    plt.close(fig)


if __name__=='__main__':
    draw_comparison()
