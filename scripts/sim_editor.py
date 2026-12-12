"""Interactive placement of recorded 092909 footprints. Runs without ROS nodes."""
from copy import deepcopy
import math
import os

import yaml

from sim_scene import BUNDLED, compose_layout, draw_layout
from sim_world import RecordedWorld
from tb4_mission.map_io import atomic_write


def apply_pose(layout, name, x, y, yaw):
    candidate = deepcopy(layout)
    obj = next(obj for obj in candidate['objects'] if obj['name']==name)
    obj.update(x=round(float(x),5), y=round(float(y),5), yaw_deg=round(yaw%360,2))
    scene = compose_layout(candidate)
    RecordedWorld(scene[0], scene[1])  # Same start-footprint check as simulate.
    return candidate, scene


def edit(destination):
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise ValueError('그래픽 화면이 필요합니다. 화면 없는 환경은 YAML과 --preview를 사용하세요.')
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt

    layout = yaml.safe_load((destination if destination.exists() else BUNDLED/'layout.yaml').read_text())
    scene = compose_layout(layout)
    history = []
    selected = None
    fig, ax = plt.subplots(figsize=(8, 9))
    fig.canvas.manager.set_window_title('092909 obstacle editor')
    fig.subplots_adjust(bottom=.13,top=.95)
    status = fig.text(.02,.01,'', fontsize=9)
    fig.text(.02,.06,'Click an object, then click its destination.  [ / ] rotate 15°   Esc deselect   U undo   S save',fontsize=9)

    def redraw(message):
        limits = (ax.get_xlim(),ax.get_ylim()) if ax.images else None
        ax.clear()
        draw_layout(ax, *scene)
        if selected is not None:
            x,y,_ = scene[2][selected]
            ax.scatter(x,y,s=100,facecolors='none',edgecolors='#c92345',linewidths=2)
        if limits:
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
        status.set_text(message)
        fig.canvas.draw_idle()

    def change(x,y,yaw):
        nonlocal layout, scene
        try:
            new_layout,new_scene = apply_pose(layout,selected,x,y,yaw)
        except ValueError as exc:
            redraw(str(exc))
            return
        history.append((layout,scene))
        layout,scene = new_layout,new_scene
        redraw(f'{selected}   ({x:.2f}, {y:.2f})   {yaw%360:.0f}°   •   Unsaved')

    def click(event):
        nonlocal selected
        if event.inaxes is not ax or event.button!=1 or fig.canvas.toolbar.mode:
            return
        if selected is None:
            poses=scene[2]
            if not poses:
                return
            nearest = min(poses,key=lambda name: math.dist(poses[name][:2],(event.xdata,event.ydata)))
            if math.dist(poses[nearest][:2],(event.xdata,event.ydata)) <= .45:
                selected = nearest
                redraw(f'Selected {selected}. Click its destination.')
            return
        change(event.xdata,event.ydata,math.degrees(scene[2][selected][2]))

    def key(event):
        nonlocal selected,layout,scene
        if event.key=='escape':
            selected=None
            redraw('Select an object.')
        elif event.key=='u' and history:
            layout,scene=history.pop()
            redraw('Undid last placement. Press S to save.')
        elif event.key=='s':
            dest = destination.resolve()
            atomic_write(dest,yaml.safe_dump(layout, sort_keys=False, allow_unicode=True, default_flow_style=None))
            redraw(f'Saved {dest}')
        elif selected is not None and event.key in ('[',']'):
            x,y,yaw=scene[2][selected]
            change(x,y,math.degrees(yaw)+(15 if event.key==']' else -15))

    # Matplotlib normally assigns S to saving the figure; here it saves the layout.
    fig.canvas.mpl_disconnect(fig.canvas.manager.key_press_handler_id)
    fig.canvas.mpl_connect('button_press_event',click)
    fig.canvas.mpl_connect('key_press_event',key)
    redraw(f'Editing {destination}   •   Select an object.')
    plt.show()
