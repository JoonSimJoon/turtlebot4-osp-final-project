#!/usr/bin/env python3
"""Analyze a saved TurtleBot run and render its estimated camera coverage offline."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Affine2D
import numpy as np
from PIL import Image
import yaml

from collect_logs import ROOT, select_run
sys.path.insert(0, str(ROOT / 'src/tb4_mission'))
from tb4_mission.frontier import GridMap
from tb4_mission.visual_coverage import VisualCoverage


COLORS = {'unseen': '#191f24', 'partial': '#e98118', 'observed': '#00824e'}
LABELS = {'unseen': 'No ray hit', 'partial': 'Partial view', 'observed': 'Good viewing conditions'}


def optional_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def rows(path):
    if path.is_file():
        with path.open(newline='') as stream:
            yield from csv.DictReader(stream)


def load_map(directory):
    meta = yaml.safe_load((directory / 'map.yaml').read_text())
    if meta.get('mode', 'trinary') != 'trinary':
        raise ValueError('Only trinary occupancy maps are supported.')
    pixels = np.asarray(Image.open(directory / meta['image']).convert('L'))[::-1]
    probability = pixels/255. if meta['negate'] else 1.-pixels/255.
    data = np.where(probability > meta['occupied_thresh'], 100,
                    np.where(probability < meta['free_thresh'], 0, -1)).astype(np.int8)
    h, w = pixels.shape
    return GridMap(w, h, meta['resolution'], *meta['origin'], data.ravel())


def events(directory):
    log = directory / 'console.log'
    pattern = re.compile(r'\[([\d.]+)\] \[explorer\]: (.*)')
    if not log.exists():
        return []
    result = []
    with log.open(errors='replace') as stream:
        for line in stream:
            match = pattern.search(line)
            if match and match[2].startswith(('Mission started', 'Mission finished', 'Right-wall',
                                              'Protrusion pass', 'Readiness lost', 'Sensors and Nav2 stable')):
                result.append((float(match[1]), match[2].strip()))
    return result


def recorded_poses(directory, frames, begin, end):
    poses = {}
    for r in rows(directory / 'sensor_tf.csv'):
        if (r['kind'] == 'tf' and r['status'] == 'ok' and (r['frame'], r['source_frame']) == frames
                and r['age_sec'] and 0. <= float(r['age_sec']) <= .8):
            stamp = float(r['stamp_sec'])
            if begin <= stamp <= end:
                poses[stamp] = [stamp, float(r['x']), float(r['y']), float(r['yaw_rad'])]
    return np.asarray([poses[key] for key in sorted(poses)]).reshape(-1, 4)


def at_time(poses, stamp):
    """Interpolate heading on the short arc and never bridge a TF outage."""
    i = np.searchsorted(poses[:, 0], stamp)
    if i < len(poses) and poses[i, 0] == stamp:
        return poses[i, 1:].copy()
    if not 0 < i < len(poses) or poses[i, 0]-poses[i-1, 0] > 2.5:
        return None
    a, b = poses[i-1], poses[i]
    diff = b[1:]-a[1:]
    diff[2] = math.remainder(diff[2], math.tau)
    return a[1:] + diff*((stamp-a[0])/(b[0]-a[0]))


def camera_states(directory, grid, poses, frame):
    vis = VisualCoverage()
    for snapshot in sorted((directory / 'marker_snapshots').glob('*.json')):
        cam = optional_json(snapshot)
        if len(cam.get('camera_k') or []) == 9 and cam.get('image_width') and cam.get('image_height'):
            vis.set_camera_info(SimpleNamespace(width=cam['image_width'], height=cam['image_height'],
                k=cam['camera_k'], d=cam.get('camera_d', []), distortion_model=cam.get('camera_distortion_model', '')))
            if vis.camera_signature:
                break
    saved = optional_json(directory / 'visual_coverage.json')
    metrics = saved.get('metrics', {})
    if saved and saved.get('frame_id', frame) != frame:
        raise ValueError('Coverage and trajectory frames differ.')
    if all(key in saved for key in COLORS) and metrics.get('processed_camera_poses', 0):
        states = {key: set(map(tuple, saved[key])) for key in COLORS}
        vis.patch_size = metrics.get('patch_size_m', vis.patch_size)
        fov = metrics.get('effective_camera_fov_deg')
        if not vis.camera_signature and fov:
            half = math.radians(fov)/2
            vis.camera_angles = vis._sample_angles(-half, half)
        return vis, states, 'recorded camera poses', fov
    if vis.camera_signature and len(poses):
        for i, (t, x, y, yaw) in enumerate(poses):
            if i and t-poses[i-1, 0] <= 2.5:
                for stamp in np.arange(poses[i-1, 0]+.2, t, .2):
                    vis.observe(grid, *at_time(poses, stamp))
            vis.observe(grid, x, y, yaw)
        return vis, vis.patch_states(grid), 'trajectory replay', math.degrees(vis.camera_angles[-1]-vis.camera_angles[0])
    return vis, {}, 'unavailable', None


def replay_wall_visits(directory, grid, vis, observed, poses):
    """Reconstruct separate sighting windows from sampled detector timestamps and base TF."""
    stamps = sorted({float(row['image_stamp_sec']) for row in rows(directory/'marker_quality.csv')})
    visits = defaultdict(list)
    sample_index = 0
    for stamp in stamps:
        pose = at_time(poses, stamp)
        if pose is None:
            continue
        hits = vis._robot_view(grid, *pose, candidates=observed)
        for patch in hits:
            windows = visits[patch]
            # Count a return only after a witnessed absence and a four-second gap.
            # This avoids counting adjacent frames and brief ray flicker at an edge.
            if not windows or (sample_index-windows[-1][2] > 1 and stamp-windows[-1][1] >= 4.):
                windows.append((stamp, stamp, sample_index))
            else:
                windows[-1] = (windows[-1][0], stamp, sample_index)
        sample_index += 1
    return visits


def render_visits(directory, grid, vis, states, poses, visits, targets):
    groups = {'unresolved': states['observed']-visits.keys(),
              'once': {p for p, windows in visits.items() if len(windows) == 1},
              'repeat': {p for p, windows in visits.items() if len(windows) >= 2}}
    fig, ax = plt.subplots(figsize=(7.8, 6.7), layout='constrained')
    ax.set_title('Wall sightings along the recorded route', loc='left', weight='bold', fontsize=16)
    data = np.asarray(grid.data).reshape(grid.height, grid.width)
    transform = Affine2D().rotate(grid.origin_yaw).translate(grid.origin_x, grid.origin_y)
    ax.imshow(np.where(data < 0, 0, np.where(data > 25, 1, 2)), origin='lower', interpolation='nearest',
              extent=(0, grid.width*grid.resolution, 0, grid.height*grid.resolution),
              transform=transform+ax.transData, cmap=ListedColormap(['#eceff0','#a2a7a9','#ffffff']))
    for group, color, label in [('unresolved','#8698a5','Count unresolved'),
                                ('once','#228352','One sighting'), ('repeat','#c82954','2+ sightings')]:
        segments = [vis.patch_segment(grid, p) for p in groups[group]]
        ax.add_collection(LineCollection(segments, linewidths=4, colors=color,
                                        label=f'{label} ({len(segments)})', zorder=4))
    for part in np.split(poses, np.flatnonzero(np.diff(poses[:, 0]) > 2.5)+1):
        ax.plot(part[:,1], part[:,2], color='#2c6195', lw=1.5, zorder=3)
    for marker, x, y in targets:
        ax.scatter(x, y, marker='*', s=130, color='#6a4089', zorder=5)
        ax.annotate(str(marker), (x,y), xytext=(7,3), textcoords='offset points', color='#6a4089')
    points = np.vstack((poses[:,1:3], np.array([p[:2] for p in states['observed']])*vis.patch_size))
    low, high = points.min(axis=0)-.45, points.max(axis=0)+.45
    ax.set(xlim=(low[0],high[0]), ylim=(low[1],high[1]), aspect='equal', xlabel='map x (m)', ylabel='map y (m)')
    ax.grid(alpha=.15)
    ax.legend(loc='upper left', fontsize=9)
    out = directory/'wall-repeat-analysis.png'
    fig.savefig(out, dpi=155)
    plt.close(fig)
    return out


def fan(grid, vis, pose):
    x, y, yaw = pose
    points = [(x, y)]
    # Clip the illustration even when the pose or ray ends outside the known map.
    for a in yaw+np.linspace(vis.camera_angles[0], vis.camera_angles[-1], 91):
        dx, dy = math.cos(a), math.sin(a)
        distance = vis.max_range
        for d in np.arange(0., vis.max_range, grid.resolution/3):
            cx, cy = grid.world_to_cell(x+d*dx, y+d*dy)
            if not grid.inside(cx, cy) or not 0 <= grid.data[cy*grid.width+cx] <= 25:
                distance = d
                break
        points.append((x+distance*dx, y+distance*dy))
    return np.asarray(points)


def pass_windows(log):
    start = viewing = None
    for t, msg in log:
        if msg.endswith(' -> approaching_protrusion.'):
            start, viewing = t, None
        elif msg.endswith(' -> viewing_protrusion.'):
            viewing = t
        elif start is not None and ' -> ' in msg and msg.startswith('Right-wall scan control'):
            if viewing is not None:
                yield start, viewing, t
            start = viewing = None


def corner_face_counts(corners, states, grid, patch_size, approach, exit_pose):
    """Identify a four-corner projection; skip ambiguous clusters instead of guessing."""
    if exit_pose is None or not states:
        return {}
    near = np.array([(c['x'], c['y']) for c in corners
                     if math.hypot(c['x']-exit_pose[0], c['y']-exit_pose[1]) <= 1.6])
    if len(near) != 4:
        return {}
    # Patch normals are quantized along grid axes. Use this breakdown only for
    # approximately axis-aligned protrusions matching the incoming wall direction.
    angle = math.remainder(approach[2]-grid.origin_yaw, math.tau)
    quarter = round(angle/(math.pi/2))
    if abs(angle-quarter*math.pi/2) > math.radians(20):
        return {}
    axis = grid.origin_yaw+quarter*math.pi/2
    front = np.array([math.cos(axis), math.sin(axis)])
    left = np.array([-front[1], front[0]])
    uv = near @ np.column_stack((front, left))
    low, high = uv.min(axis=0), uv.max(axis=0)
    if np.any(high-low < .3) or np.any(high-low > 1.5):
        return {}
    labels = (uv > (low+high)/2).astype(int)
    if len(set(map(tuple, labels))) != 4 or np.max(abs(uv-np.where(labels,high,low))) > .20:
        return {}
    results = {}
    for name, axis_index, normal_quarter in [('side',1,quarter+1), ('back',0,quarter)]:
        normal = (round(math.cos(normal_quarter*math.pi/2)),round(math.sin(normal_quarter*math.pi/2)))
        line = np.mean(uv[labels[:,axis_index] == 1, axis_index])
        groups = {}
        for state, patches in states.items():
            count = 0
            for col,row,nx,ny in patches:
                if (nx,ny) != normal:
                    continue
                point = np.array([col,row])*patch_size
                along, across = (point@front,point@left) if axis_index == 1 else (point@left,point@front)
                if (abs(across-line) <= patch_size*.68 and low[1-axis_index]-patch_size/2 <= along
                        <= high[1-axis_index]+patch_size/2):
                    count += 1
            groups[state] = count
        if sum(groups.values()):
            results[name] = groups
    return results


def render(directory, grid, vis, states, source, fov, poses, targets, samples, detail):
    korean = any(font.name == 'Noto Sans CJK JP' for font in font_manager.fontManager.ttflist)
    if korean:
        plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False})
    def label(english, ko):
        return ko if korean else english

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8))
    fig.subplots_adjust(left=.07, right=.98, top=.84, bottom=.19, wspace=.20)
    data = np.asarray(grid.data).reshape(grid.height, grid.width)
    bg = np.where(data < 0, 0, np.where(data > 25, 1, 2))
    transform = Affine2D().rotate(grid.origin_yaw).translate(grid.origin_x, grid.origin_y)
    layers = list(vis.layers(grid, states)) if states else []
    parts = np.split(poses, np.flatnonzero(np.diff(poses[:, 0]) > 2.5)+1)
    for i, ax in enumerate(axes):
        ax.imshow(bg, origin='lower', interpolation='nearest', extent=(0, grid.width*grid.resolution, 0,
                  grid.height*grid.resolution), transform=transform+ax.transData,
                  cmap=ListedColormap(['#dfe3e5','#929da2','#fcfcf9']), vmin=0, vmax=2)
        for state, _, segments in layers:
            ax.add_collection(LineCollection(segments, colors=COLORS[state], linewidth=2 if not i else 3.5, zorder=4))
        for part in parts:
            ax.plot(part[:, 1], part[:, 2], c='#245a92', lw=1.8, zorder=5)
        for marker, x, y in targets:
            ax.scatter(x, y, c='#922c73', marker='*', s=110, zorder=7)
            ax.annotate(str(marker), (x,y), xytext=(-3,7), textcoords='offset points', ha='right', color='#812367')
        if i:
            for j, (tag, pos) in enumerate(samples):
                color = ('#296caf', '#985281')[j % 2]
                if fov:
                    ax.fill(*fan(grid, vis, pos).T, facecolor=color, alpha=.19, zorder=2)
                x,y,yaw = pos
                ax.annotate('', (x+.23*math.cos(yaw), y+.23*math.sin(yaw)), (x,y),
                            arrowprops=dict(arrowstyle='-|>',color=color,lw=2), zorder=7)
                ax.annotate(tag, (x,y), xytext=(-6, 5), textcoords='offset points', ha='right', fontsize=9,
                            color=color, bbox=dict(fc='white', ec='none', alpha=.9, pad=1), zorder=8)
        if i and len(detail):
            xy = detail
            pad = .9
        else:
            occupied = np.argwhere(data >= 65)
            local = (occupied[:, ::-1]+.5)*grid.resolution
            xy = np.vstack((transform.transform(local), poses[:, 1:3], [(x,y) for _,x,y in targets]
                            or np.empty((0,2))))
            pad = .5
        if len(xy):
            low, high = xy.min(axis=0)-pad, xy.max(axis=0)+pad
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
        ax.set_aspect('equal'); ax.set_xlabel('map x (m)')
        ax.set_title(label('Whole run', '전체 주행') if not i else label('Route detail', '주행 구간 확대'), loc='left')
    axes[0].set_ylabel('map y (m)')
    fig.suptitle(label('Camera visibility along the recorded route', '주행 동선과 카메라 화각으로 본 벽면'), x=.07, ha='left', fontsize=19, weight='bold')
    fig.text(.07,.905, f'{directory.name}   |   {source}   |   '+(f'effective horizontal FOV {fov:.1f} deg' if fov else 'FOV unavailable'))
    handles = [Line2D([],[],color=COLORS[k],lw=4,label=label(LABELS[k], {'unseen':'미관측', 'partial':'부분 관측', 'observed':'관측 조건 양호'}[k])) for k in COLORS if states]
    handles += [Line2D([],[],color='#245a92',label=label('Route','실측 동선'))]
    if targets:
        handles.append(Line2D([],[],marker='*',ls='',color='#922c73',label=label('Confirmed marker','확정 마커')))
    if fov and samples:
        handles.append(Patch(fc='#a5bddb',label=label('Sample FOV','표시 시점 예상 화각')))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.07),frameon=False,ncol=len(handles))
    fig.text(.5,.04,label('Wall colors are cumulative estimates; cones use base heading, up to occlusion or 1.8 m.',
             '벽면 색은 주행 전체의 누적 추정입니다. 부채꼴은 로봇 중심과 방향 기준이며 가림 또는 1.8 m에서 끝납니다.'),
             ha='center',fontsize=9,color='#53616b')
    out = directory/'camera-route-analysis.png'
    fig.savefig(out,dpi=145,bbox_inches='tight'); plt.close(fig)
    return out


def analyze(directory):
    summary = optional_json(directory/'summary.json')
    log = events(directory)
    begin = next((t for t,m in log if m.startswith('Mission started')), -math.inf)
    end = next((t for t,m in reversed(log) if m.startswith('Mission finished')), math.inf)
    opts = dict(arg.split(':=',1) for arg in optional_json(directory/'session.json').get('command',[]) if ':=' in arg)
    frame = opts.get('map_frame','map')
    poses = recorded_poses(directory,(frame,opts.get('base_frame','base_link')),begin,end)
    if not math.isfinite(begin):
        begin = poses[0,0] if len(poses) else (log[0][0] if log else 0.)
    grid = load_map(directory)
    vis, states, source, fov = camera_states(directory, grid, poses, frame)
    final = optional_json(directory/'targets_finalized.json')
    if final.get('frame_id',frame) != frame:
        raise ValueError('Target and map frames differ.')
    confirmed = summary.get('target_ids',final.get('target_ids',[]))
    targets = [(int(r['id']),float(r['x']),float(r['y'])) for r in rows(directory/'targets.csv') if int(r['id']) in confirmed]
    decoded = {(r['id'], r['image_stamp_sec']) for r in rows(directory/'marker_events.csv')
               if r['status'] == 'id_detected'}
    detected = Counter(marker for marker, _ in decoded)
    wall = summary.get('right_wall') or {}
    print(f"{directory.name}  {summary.get('elapsed_sec','?')} s  {summary.get('reason','unknown')}")
    print(f"camera: {source}, FOV {fov}; wall patches:", {k:len(v) for k,v in states.items()})
    print("confirmed:", confirmed, "map positions:", targets, "decoded frames:", dict(detected))
    samples = []
    detail = poses[:,1:3]
    windows = list(pass_windows(log))
    if windows:
        start, viewing, finish = windows[-1]
        pos = at_time(poses,start)
        part = poses[(poses[:,0]>=start)&(poses[:,0]<=finish)]
        if pos is not None and len(part):
            left = np.array([-math.sin(pos[2]), math.cos(pos[2])])
            print(f"pass {start-begin:.1f}–{finish-begin:.1f} s, max left offset: {max(0.,np.max((part[:,1:3]-pos[:2])@left)):.2f} m")
            for name, counts in corner_face_counts(wall.get('detected_corners', []), states, grid,
                                                    vis.patch_size, pos, at_time(poses,finish)).items():
                print(f'{name} wall (cumulative, estimated):', counts)
        mid = (viewing+finish)/2
        pos = at_time(poses,mid)
        if pos is not None:
            samples.append((f'Pass {mid-begin:.0f}s',pos))
        detail = part[:,1:3]
        if len(part):
            nearby = [(c['x'],c['y']) for c in wall.get('detected_corners', [])
                      if math.dist((c['x'],c['y']),part[-1,1:3]) < 1.6]
            if nearby:
                detail = np.vstack((detail,nearby))
    inspections = [(t,m) for t,m in log if m.startswith('Right-wall camera check')]
    if inspections:
        t,msg = inspections[-1]
        pos = at_time(poses,t)
        if pos is not None:
            tag = 'Aborted' if 'aborted' in msg else 'Inspection'
            samples.append((f'{tag} {t-begin:.0f}s',pos))
            detail = np.vstack((detail,pos[:2]))
    for t,msg in log:
        if msg.startswith(('Right-wall camera check','Readiness lost','Sensors and Nav2 stable')):
            print(f'{t-begin:5.1f}s  {msg}')
    print('wall-follow distance (m):', wall.get('route_m'), 'inspection camera time (s):',wall.get('camera_view_sec'))
    if not samples and len(poses):
        for i in np.linspace(0,len(poses)-1,min(3,len(poses)),dtype=int):
            samples.append((f'{poses[i,0]-begin:.0f}s', poses[i,1:]))
    print(render(directory,grid,vis,states,source,fov,poses,targets,samples,detail))
    if len(poses) and states.get('observed') and vis.camera_signature and (directory/'marker_quality.csv').is_file():
        visits = replay_wall_visits(directory, grid, vis, states['observed'], poses)
        if visits:
            print('wall sightings (estimated):', dict(sorted(Counter(map(len, visits.values())).items())))
            for patch, windows in sorted(visits.items()):
                if len(windows) >= 2:
                    x, y = (cell*vis.patch_size for cell in patch[:2])
                    periods = ', '.join(f'{start-begin:.1f}-{stop-begin:.1f}s' for start,stop,_ in windows)
                    print(f'  ({x:.2f}, {y:.2f}), normal {patch[2:]}: {periods}')
            print(render_visits(directory, grid, vis, states, poses, visits, targets))



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', help='saved mission run directory (default: latest)')
    args = parser.parse_args()
    try:
        directory, warnings = select_run(args.run)
        for warning in warnings:
            print(warning,file=sys.stderr)
        analyze(directory)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'분석 실패: {error}\n')
