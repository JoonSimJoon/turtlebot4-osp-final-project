#!/usr/bin/env python3
"""Analyze a saved TurtleBot run and render its estimated camera coverage offline."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path
import re
import sys
import tempfile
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

from collect_logs import ROOT, select_run
sys.path.insert(0, str(ROOT / 'src/tb4_mission'))
from tb4_mission.map_io import load_map_yaml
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
    if not (directory/'map.yaml').is_file() and (directory/'simulation.json').is_file():
        snapshots = sorted((directory/'slam_frames').glob('*.npz'))
        if snapshots:
            return load_slam_frame(snapshots[-1])
    return load_map_yaml(directory/'map.yaml')


def load_slam_frame(path):
    with np.load(path, allow_pickle=False) as snapshot:
        cells = snapshot['cells']
        height, width = cells.shape
        return GridMap(width, height, float(snapshot['resolution']), *snapshot['origin'], cells.ravel())


def events(directory):
    from sim_clock import event_clock
    log = directory / 'console.log'
    convert = event_clock(directory)
    pattern = re.compile(r'\[([\d.]+)\] \[explorer\]: (.*)')
    if not log.exists():
        return []
    result = []
    with log.open(errors='replace') as stream:
        for line in stream:
            match = pattern.search(line)
            if match and match[2].startswith(('Mission started', 'Mission finished', 'Right-wall',
                                              'Protrusion pass', 'Readiness lost', 'Sensors and Nav2 stable',
                                              'Sensor reception: ')):
                result.append((convert(match[1]), match[2].strip()))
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
        source = ('estimated poses from TF (no images)' if optional_json(directory/'simulation.json').get('path_only')
                  else 'recorded camera poses')
        return vis, states, source, fov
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
        elif msg.endswith((' -> passing_protrusion.', ' -> viewing_protrusion.')):
            viewing = t
        elif start is not None and ' -> ' in msg and msg.startswith('Right-wall scan control'):
            if viewing is not None:
                yield start, viewing, t
            start = viewing = None


def inspection_turns(log):
    """Pair the outbound turn and return of each logged recess inspection."""
    start = returning = None
    for stamp, message in log:
        if message.startswith('Right-wall camera check at'):
            start = returning = None
        elif message.endswith('lead_in -> photographing.'):
            start = stamp
        elif message.endswith('photographing -> rejoining.'):
            returning = stamp
        elif message.startswith(('Right-wall camera check finished', 'Right-wall camera check aborted')):
            if start is not None and returning is not None:
                yield start, returning, stamp
            start = returning = None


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
    for name, axis_index, normal_quarter, edge in [('front',0,quarter+2,0), ('side',1,quarter+1,1),
                                                  ('back',0,quarter,1)]:
        normal = (round(math.cos(normal_quarter*math.pi/2)),round(math.sin(normal_quarter*math.pi/2)))
        line = np.mean(uv[labels[:,axis_index] == edge, axis_index])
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


def report_reception(directory, log):
    stops = []
    for _, message in log:
        if message.startswith('Sensor reception: '):
            try:
                sample = json.loads(message.removeprefix('Sensor reception: '))
            except json.JSONDecodeError:
                continue
            if sample.get('event') == 'stop':
                stops.append(sample)
    if not stops:
        return
    # Use laptop monotonic time: a wall-clock correction cannot move an event.
    arrivals = defaultdict(list)
    for row in rows(directory/'sensor_arrivals.csv'):
        arrivals[row['sensor']].append(float(row['monotonic_sec']))
    links = list(rows(directory/'robot_link.csv'))
    for stop in stops:
        now = stop['monotonic_sec']
        print(f"수신 정지 #{stop['episode']} ({stop['reason']}), 탐사 타이머 간격 {stop['tick_gap_sec']} s")
        for sensor in ('scan', 'odom', 'image'):
            times = arrivals[sensor]
            index = np.searchsorted(times, now, side='right')
            observer_age = round(now-times[index-1], 3) if index else None
            print(f"  {sensor}: 독립 기록 노드의 마지막 수신 후 {observer_age} s", end='')
            if sensor != 'image':
                print(f", 탐사 노드 수신 후 {stop[sensor+'_receive_age_sec']} s"
                      f", 메시지 나이 {stop[sensor+'_header_age_sec']} s", end='')
            print()
        near = [r for r in links if abs(float(r['monotonic_sec'])-now) <= 2.]
        if near:
            replies = [r['rtt_ms'] for r in near if r['rtt_ms']]
            print('  정지 전후 2초 로봇 ping:', dict(Counter(r['ping_status'] for r in near)),
                  'RTT(ms):', ', '.join(replies) or '측정 없음')


def sim_floor_pixels(grid):
    cells = np.asarray(grid.data).reshape(grid.height, grid.width)
    return np.where(cells < 0, 0, np.where(cells >= 65, 2, 1))


def draw_sim_floor(ax, grid):
    transform = Affine2D().rotate(grid.origin_yaw).translate(grid.origin_x, grid.origin_y)
    image = ax.imshow(sim_floor_pixels(grid), origin='lower', interpolation='nearest',
                      extent=(0, grid.width*grid.resolution, 0, grid.height*grid.resolution),
                      transform=transform+ax.transData, cmap=ListedColormap(['#dce1e5', '#fafafa', '#353e45']),
                      vmin=0, vmax=2)
    bounds = np.asarray([grid.cell_to_world(x,y) for x in (-.5, grid.width-.5) for y in (-.5, grid.height-.5)])
    ax.set(xlabel='x (m)', ylabel='y (m)', aspect='equal',
           xlim=(bounds[:,0].min()-.15, bounds[:,0].max()+.15), ylim=(bounds[:,1].min()-.15, bounds[:,1].max()+.15))
    return image


def plot_trace(ax, poses, label, color, style='-'):
    for i, part in enumerate(np.split(poses, np.flatnonzero(np.diff(poses[:,0]) > 2.5)+1)):
        if len(part):
            ax.plot(part[:,1], part[:,2], style, c=color, lw=1.8, label=label if i == 0 else None)


@contextmanager
def plot_output(path):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory)/path.name
        yield temporary
        temporary.replace(path)


def render_simulation_replay(directory, grid, poses, lap, boxes):
    """Replay actual SLAM updates, robot poses and the end-of-lap handoff."""
    from matplotlib.animation import PillowWriter
    from matplotlib.patches import FancyArrowPatch

    if len(poses) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.0, 6.6), layout='constrained')
    floor = draw_sim_floor(ax, grid)
    snapshots = sorted((directory/'slam_frames').glob('*.npz'))
    frame_times = [int(path.stem)*1e-9 for path in snapshots]
    current_frame = -1
    floor.set_visible(not snapshots)
    ax.set_xlabel('SLAM map (m)' if snapshots else 'Final SLAM map (m)')
    title = ax.set_title('', loc='left', fontsize=11, weight='bold')
    wall_line, = ax.plot([], [], color='#246997', linewidth=1.8)
    box_line, = ax.plot([], [], color='#a84285', linewidth=1.8)
    pointer = FancyArrowPatch((0, 0), (0, 0), arrowstyle='-|>', mutation_scale=16,
                              color='#ce4d0e', linewidth=2.5, zorder=6)
    ax.add_patch(pointer)
    outlines = []
    for box in boxes.values():
        vertices = np.asarray(box['vertices'] + [box['vertices'][0]])
        line, = ax.plot(*vertices.T, color='#168651', linewidth=2, visible=False)
        outlines.append(line)

    # Break the plotted line at outages. Preserve both actual poses on either side.
    gaps = np.flatnonzero(np.diff(poses[:, 0]) > 2.5) + 1
    trail = np.insert(poses, gaps, poses[gaps], axis=0)
    trail[gaps + np.arange(len(gaps)), 1:3] = np.nan
    split = np.searchsorted(trail[:, 0], lap, side='right')
    times = np.linspace(poses[0, 0], poses[-1, 0], min(150, len(poses)))
    writer = PillowWriter(fps=9)
    try:
        with plot_output(directory/'sim-drive.gif') as replay, writer.saving(fig, replay, dpi=85):
            for stamp in times:
                frame = np.searchsorted(frame_times, stamp, side='right') - 1
                if frame > current_frame:
                    visible = load_slam_frame(snapshots[frame])
                    floor.set_data(sim_floor_pixels(visible))
                    floor.set_extent((0, visible.width*visible.resolution, 0, visible.height*visible.resolution))
                    floor.set_transform(Affine2D().rotate(visible.origin_yaw)
                                        .translate(visible.origin_x, visible.origin_y) + ax.transData)
                    floor.set_visible(True)
                    current_frame = frame
                stop = np.searchsorted(trail[:, 0], stamp, side='right')
                wall_line.set_data(*trail[:min(stop, split), 1:3].T)
                box_line.set_data(*trail[split:stop, 1:3].T)
                for outline in outlines:
                    outline.set_visible(stamp >= lap)
                pose = at_time(poses, stamp)
                pointer.set_visible(pose is not None)
                if pose is not None:
                    x, y, yaw = pose
                    pointer.set_positions((x, y), (x+.65*math.cos(yaw), y+.65*math.sin(yaw)))
                stage = 'Right-wall mapping' if stamp < lap else 'After wall lap'
                title.set_text(f'{stage}   ·   {stamp - poses[0, 0]:.0f} s')
                writer.grab_frame()
    finally:
        plt.close(fig)


def render_simulation(directory, *, replay=True):
    """Compare routes in the recorded world and show decisions in the new SLAM frame."""
    grid = load_map(directory)
    summary = optional_json(directory/'summary.json') or optional_json(directory/'state.json')
    wall = summary.get('right_wall') or {}
    poses = recorded_poses(directory, ('map', 'base_link'), -math.inf, math.inf)
    lap = next((t for t, msg in events(directory) if msg.startswith('Right-wall lap complete')), math.inf)
    world = Path(optional_json(directory/'simulation.json').get('world') or '')
    if not world.is_absolute():
        world = directory/world
    reference = np.empty((0, 4))
    if world.is_file() and (world.parent/'reference-path.csv').is_file():
        reference = np.loadtxt(world.parent/'reference-path.csv', delimiter=',', skiprows=1, ndmin=2)
    elif world.is_file() and (world.parent/'sensor_tf.csv').is_file():
        source_events = events(world.parent)
        begin = next((t for t, msg in source_events if msg.startswith('Mission started')), -math.inf)
        end = next((t for t, msg in source_events if msg.startswith(('Right-wall lap complete', 'Mission finished'))), math.inf)
        reference = recorded_poses(world.parent, ('map', 'base_link'), begin, end)
    if len(reference):
        fig, (ref_ax, ax) = plt.subplots(1, 2, figsize=(12.5, 7.5), layout='constrained')
        draw_sim_floor(ref_ax, load_map_yaml(world))
        truth = np.asarray([[float(r[k]) for k in ('unix_sec', 'world_x', 'world_y')]
                            for r in rows(directory/'sim_ground_truth.csv')]).reshape(-1, 3)
        plot_trace(ref_ax, reference, 'Recorded lap (original layout)', '#a56313', '--')
        plot_trace(ref_ax, truth[truth[:,0] <= lap], 'Simulated wall lap', '#246997')
        plot_trace(ref_ax, truth[truth[:,0] > lap], 'Simulated route after lap', '#a84285')
        ref_ax.set_title(f'Recorded environment\n{world.parent.name}', loc='left', weight='bold')
        ref_ax.legend(loc='upper center', bbox_to_anchor=(.5, -.11), fontsize=9)
    else:
        fig, ax = plt.subplots(figsize=(7.6, 7.2), layout='constrained')
    draw_sim_floor(ax, grid)
    plot_trace(ax, poses[poses[:,0] <= lap], 'Wall lap', '#246997')
    plot_trace(ax, poses[poses[:,0] > lap], 'After lap', '#a84285')
    corners = [(c['x'], c['y']) for c in wall.get('detected_corners', []) if c.get('box_candidate')]
    if corners:
        ax.scatter(*zip(*corners), c='#df832b', s=16, label='Convex LiDAR corners')
    boxes = {}
    for key in ('box_inspections', 'queued_boxes', 'deferred_boxes'):
        for box in wall.get(key, []):
            boxes[tuple(box['center'])] = box
    # Keep plot IDs stable while inspections move between the queue and retry list.
    for i, center in enumerate(sorted(boxes, reverse=True), 1):
        box = boxes[center]
        vertices = np.asarray(box['vertices']+[box['vertices'][0]])
        ax.plot(*vertices.T, c='#168651', lw=2.5, label='Estimated boxes' if i == 1 else None)
        faces = box.get('faces') or []
        label = f'B{i}' + (f' · {faces.count("viewed")}/{len(faces)} faces' if faces else '')
        ax.annotate(label, center, xytext=(4, 6), textcoords='offset points', color='#0c6037',
                    bbox=dict(boxstyle='round,pad=.15', fc='white', alpha=.8, ec='none'))
    ax.set_title('New SLAM map\nSimulated mission', loc='left', weight='bold')
    if len(poses) or corners or boxes:
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.11), fontsize=9, ncol=2)
    path = directory/'sim-result.png'
    with plot_output(path) as output:
        fig.savefig(output, dpi=150)
    plt.close(fig)
    if replay:
        render_simulation_replay(directory, grid, poses, lap, boxes)
    return path


def analyze(directory, *, replay=True):
    summary = optional_json(directory/'summary.json')
    if not summary and (directory/'simulation.json').is_file():
        summary = optional_json(directory/'state.json')
    log = events(directory)
    report_reception(directory, log)
    begin = next((t for t,m in log if m.startswith('Mission started')), -math.inf)
    end = next((t for t,m in reversed(log) if m.startswith('Mission finished')), math.inf)
    opts = dict(arg.split(':=',1) for arg in optional_json(directory/'session.json').get('command',[]) if ':=' in arg)
    frame = opts.get('map_frame','map')
    poses = recorded_poses(directory,(frame,opts.get('base_frame','base_link')),begin,end)
    if not math.isfinite(begin):
        begin = poses[0,0] if len(poses) else (log[0][0] if log else 0.)
    grid = load_map(directory)
    if (directory/'simulation.json').is_file():
        print(render_simulation(directory, replay=replay))
        from sim_evaluation import evaluate
        evaluate(directory, summary, poses, log)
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
        for stamp, message in log:
            if not start <= stamp <= finish or not message.startswith('Readiness lost'):
                continue
            # Plot the last actual pose before the stop; TF may be missing during recovery.
            before = part[part[:,0] <= stamp]
            if len(before) and stamp-before[-1,0] <= 2.:
                samples.append((f'Before pause {before[-1,0]-begin:.0f}s', before[-1,1:]))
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
        if msg.startswith('Right-wall stop:'):
            before = poses[poses[:,0] <= t]
            if len(before) and t-before[-1,0] <= 2.:
                samples.append((f'Stop {t-begin:.0f}s',before[-1,1:]))
                detail = np.vstack((detail,before[-1,1:3]))
        if msg.startswith(('Right-wall stop:', 'Right-wall camera check','Readiness lost','Sensors and Nav2 stable')):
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
            turns = list(inspection_turns(log))
            for patch, windows in sorted(visits.items()):
                if len(windows) >= 2:
                    x, y = (cell*vis.patch_size for cell in patch[:2])
                    periods = ', '.join(f'{start-begin:.1f}-{stop-begin:.1f}s' for start,stop,_ in windows)
                    in_turn = sum(any(start <= a[0] < returning <= b[0] <= end for start, returning, end in turns)
                                  for a, b in zip(windows, windows[1:]))
                    print(f'  ({x:.2f}, {y:.2f}), normal {patch[2:]}: {periods}'
                          f' (same inspection turn/return: {in_turn}/{len(windows)-1})')
            print(render_visits(directory, grid, vis, states, poses, visits, targets))



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', help='saved mission run directory (default: latest)')
    parser.add_argument('--no-replay', action='store_true', help='skip rebuilding the simulation GIF')
    parser.add_argument('--sim-latest', action='store_true', help='analyze the latest local simulation')
    args = parser.parse_args()
    if args.sim_latest and args.run:
        parser.error('Specify either an explicit run or --sim-latest')
    try:
        if args.sim_latest:
            latest = max((Path.home()/'tb4-sim-runs').glob('*/simulation.json'), default=None)
            if latest is None:
                raise ValueError('아직 저장한 시뮬레이션 결과가 없습니다.')
            args.run = latest.parent
        directory, warnings = select_run(args.run)
        for warning in warnings:
            print(warning,file=sys.stderr)
        analyze(directory, replay=not args.no_replay)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'분석 실패: {error}\n')
