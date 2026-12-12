#!/usr/bin/env python3
"""Offline local wall-controller preview on an initially unknown synthetic course."""
import argparse
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/tb4_mission'))
from tb4_mission.frontier import GridMap
from tb4_mission.right_wall import RightWallFollower, WallSettings, observe_walls


def laser_scan(x, y, yaw):
    # Only the simulated laser sees these walls. No ground-truth occupancy is passed to navigation.
    walls = [(-3., -.65), (1.24, -.65), (1.24, .02), (1.94, .02), (1.94, -.65), (5., -.65)]
    angles = np.arange(720)*math.tau/720
    dx, dy = np.cos(angles+yaw), np.sin(angles+yaw)
    ranges = np.full(len(angles), math.inf)
    for (ax, ay), (bx, by) in zip(walls, walls[1:]):
        sx, sy = bx-ax, by-ay
        cross = dx*sy-dy*sx
        cross[np.abs(cross)<1e-9] = np.nan
        distance = ((ax-x)*sy-(ay-y)*sx)/cross
        along = ((ax-x)*dy-(ay-y)*dx)/cross
        hit = (.05 < distance) & (distance <= 3.) & (along >= 0.) & (along <= 1.)
        ranges[hit] = np.minimum(ranges[hit], distance[hit])
    return SimpleNamespace(ranges=ranges, angle_min=0., angle_increment=math.tau/720, range_min=.05, range_max=3.)


def integrate(grid, scan, x, y, yaw):
    angles = yaw+np.arange(len(scan.ranges))*scan.angle_increment
    beams = np.column_stack((np.cos(angles), np.sin(angles)))
    origin = np.array([grid.origin_x,grid.origin_y])
    def paint(points, value):
        ij = np.floor((points-origin)/grid.resolution).astype(int)
        i, j = ij.T
        valid = (0<=i)&(i<grid.width)&(0<=j)&(j<grid.height)
        grid.data[j[valid]*grid.width+i[valid]] = value
    steps = np.arange(.02, scan.range_max, grid.resolution/2)
    free = steps < scan.ranges[:,None]-grid.resolution
    offsets = beams[:,None,:]*steps[None,:,None]
    paint((x,y)+offsets[free], 0)
    hits = np.isfinite(scan.ranges)
    paint((x,y)+beams[hits]*scan.ranges[hits,None], 100)


def simulate():
    grid = GridMap(160, 120, .05, -3., -2., 0., np.full(160*120, -1, dtype=np.int8))
    follower = RightWallFollower(WallSettings())
    # Start in open space facing the first wall, using the normal initial controller state.
    x, y, yaw = -1., .83, -math.pi/2
    path, frames = [], []
    route = None
    v = w = 0.
    previous = None
    for tick in range(320):
        scan = laser_scan(x,y,yaw)
        integrate(grid,scan,x,y,yaw)
        obs = observe_walls(scan, (0.,0.,0.), (0.,0.,0.,1.), .22, follower.settings.target_distance_m)
        if route is not None:
            # A simulated frame has this acquisition time and optical heading.
            route.record_frame(tick*.2, (x,y), yaw)
        v,w = follower.command(obs,yaw,tick*.2,position=(x,y),map_pose=(x,y,yaw),grid=grid,
                               robot_radius=.22, stopped=abs(v)<.02 and abs(w)<.06)
        path.append((x,y))
        if route is None and follower.protrusion_exit is not None:
            route = follower.protrusion_exit
        if (route is not None and
                ((route.phase in ('to_tip', 'observe_tip') and previous != route.phase) or route.complete)):
            frames.append((grid.data.copy().reshape(grid.height,grid.width), np.array(path), yaw, tick*.2))
        previous = route.phase if route is not None else None
        if route is not None and route.complete:
            return frames, route
        dt = .2
        chord = v*dt*np.sinc(w*dt/(2*math.pi))
        x += chord*math.cos(yaw+w*dt/2)
        y += chord*math.sin(yaw+w*dt/2)
        yaw += w*dt
    raise RuntimeError(f'The simulated exit did not complete: {follower.state}, {follower.failure}')


def render(output):
    frames, route = simulate()
    fig, axes = plt.subplots(1,3, figsize=(13,4.1), sharex=True, sharey=True, layout='constrained')
    palette = ListedColormap(['#c5cdd2','#fffefa','#27343b'])
    for index, (ax,(cells,path,yaw,t)) in enumerate(zip(axes,frames)):
        ax.imshow(np.where(cells<0,0,np.where(cells==0,1,2)), origin='lower', extent=(-3.,5.,-2.,4.),
                  cmap=palette, vmin=0,vmax=2, interpolation='nearest')
        ax.plot(*path.T, color='#236a9a',lw=2.5)
        ax.scatter(*path[0],color='#236a9a',s=16)
        ax.scatter(*route.corner,color='#bc521e',marker='x',s=44)
        ax.annotate('C',route.corner,xytext=(-8,-13),textcoords='offset points')
        ax.scatter(*route.stop,color='#087d64',s=25)
        ax.annotate('P',route.stop,xytext=(4,4),textcoords='offset points')
        if index == 1:
            ax.annotate('',route.corner,path[-1],arrowprops=dict(arrowstyle='->',color='#bc521e',lw=2.2))
        x,y = path[-1]
        ax.arrow(x,y,.23*math.cos(yaw),.23*math.sin(yaw), color='#236a9a',width=.018,head_width=.09)
        ax.set(xlim=(-1.35, max(3.5, frames[-1][1][-1,0]+.30)),ylim=(-1.,1.35),aspect='equal',xlabel='local x (m)')
        ax.set_title(f'{("Exit detected","Stopped and looking at C","Following the long wall")[index]}  |  {t:.1f} s',loc='left')
    axes[0].set_ylabel('local y (m)')
    fig.suptitle('Protrusion exit from incremental LiDAR scans',weight='bold',fontsize=17)
    fig.supxlabel('Blue: simulated motion     Orange: C and camera direction     Green: stop P     Gray: unknown     Black: physical wall', fontsize=10)
    fig.savefig(output,dpi=155)
    plt.close(fig)
    print(f'{output}  |  C {route.corner.round(2)}, P {route.stop.round(2)}, {route.frames} simulated frames, merged at {frames[-1][-1]:.1f} s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    render(parser.parse_args().output)
