#!/usr/bin/env python3
"""Fast offline 092909 scoring. No ROS, rendering, detection or robot commands."""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/tb4_mission'))
from sim_scene import BUNDLED, compose, layers, reachable_inventory
from sim_world import camera_calibration
from tb4_mission.map_io import load_map_yaml


def resample(trace, limit=600.):
    """Virtual 10 Hz shutter common to older 2 Hz and newer recordings."""
    if len(trace) < 2 or not np.all(np.isfinite(trace[:, :4])) or np.any(np.diff(trace[:, 0]) <= 0):
        raise ValueError('Need at least two finite, strictly ordered poses')
    t = trace[:, 0]
    stamps = np.arange(max(0, math.ceil(t[0]*10)), math.floor(min(t[-1], limit)*10)+1)/10
    right = np.searchsorted(t, stamps).clip(1, len(t)-1)
    stamps = stamps[(t[right]-t[right-1] <= .75) | (stamps == t[right]) | (stamps == t[right-1])]
    return np.column_stack([stamps, *(np.interp(stamps, t, a) for a in
                                     (trace[:, 1], trace[:, 2], np.unwrap(trace[:, 3])))])


def side_sites(fixed):
    """Use the same side inventory as path-replay, snapped to physical cell edges."""
    if fixed.origin_yaw != 0:
        raise ValueError('092909 evaluation requires an axis-aligned grid')
    cells = reachable_inventory(fixed, (0., 0.))
    sites = {}
    for normal in (1, -1):
        free = np.roll(cells == 0, -normal, axis=1)
        free[:, -1 if normal == 1 else 0] = False
        for row, col in zip(*np.nonzero((cells >= 65) & free)):
            x, y = fixed.cell_to_world(int(col), int(row))
            x += normal*fixed.resolution/2
            i, j = round(x*4), round(y*4)
            if (normal == 1 and i > -30) or (normal == -1 and i < 4):
                continue
            # Several native cells can belong to one quarter-metre patch.
            point = (math.hypot(x-i/4, y-j/4), x, y)
            key = i, j, normal
            sites[key] = min(point, sites.get(key, point))
    for (i, j, normal), (_, x, y) in sorted(sites.items()):
        if any(all((i, j+k, normal) in sites for k in range(a, a+3)) for a in (-2, -1, 0)):
            yield ('west' if normal == 1 else 'east'), i, j, x, y, normal


class Exposure:
    def __init__(self, grid, poses, calibration):
        if grid.origin_yaw != 0:
            raise ValueError('Expected 092909 grid orientation')
        self.grid = grid
        self.width, self.height, self.k = calibration[:3]
        self.t, x, y, yaw = poses.T
        self.c, self.s = np.cos(yaw), np.sin(yaw)
        self.x, self.y = x+.08*self.c, y+.08*self.s

    def times(self, x, y, normal, size, height=.24, *, counts=None):
        """Check projected paper edges and sample sight lines across its width."""
        nx, ny = math.cos(normal), math.sin(normal)
        half = size*9/14  # Original ArUco plus a white margin on both sides
        dx, dy = x-self.x, y-self.y
        distance = np.hypot(dx, dy)
        near = (distance > 0) & (distance <= 1.8)
        ids = np.flatnonzero(near & (-(dx*nx+dy*ny) >= .5*distance))
        if counts is not None:
            counts.update(near=int(near.sum()), angle=len(ids), fov=0)
        if not len(ids):
            return self.t[ids]
        k = self.k
        for delta in (-half, half):
            u, v = dx[ids]-delta*ny, dy[ids]+delta*nx
            depth = self.c[ids]*u+self.s[ids]*v
            side = self.s[ids]*u-self.c[ids]*v
            # Rectified intrinsics. Multiply through by positive depth.
            projected = k[0]*side+k[2]*depth
            ids = ids[(depth > 0) & (projected >= .08*(self.width-1)*depth) &
                      (projected <= .92*(self.width-1)*depth) &
                      (k[5]*depth >= k[4]*(height+half-.24)) &
                      ((self.height-1-k[5])*depth >= k[4]*(.24-height+half))]
        if counts is not None:
            counts['fov'] = len(ids)
        g = self.grid
        step = g.resolution/2
        # Leave one cell of tolerance at the supporting surface. Unknown blocks sight.
        offsets = np.linspace(-half, half, math.ceil(2*half/step)+1)
        for delta in offsets:
            if not len(ids):
                break
            u, v = dx[ids]-delta*ny, dy[ids]+delta*nx
            length = np.hypot(u, v)
            frac = np.arange(0., length.max(), step)/length[:, None]
            active = frac*length[:, None] < length[:, None]-g.resolution
            cols = np.floor((self.x[ids,None]-g.origin_x+u[:,None]*frac)/g.resolution).astype(int)
            rows = np.floor((self.y[ids,None]-g.origin_y+v[:,None]*frac)/g.resolution).astype(int)
            inside = (cols >= 0) & (rows >= 0) & (cols < g.width) & (rows < g.height)
            occupied = g.data[np.where(inside, rows*g.width+cols, 0)] != 0
            ids = ids[~np.any(active & (~inside | occupied), axis=1)]
        return self.t[ids]


def score(grid, trace, tags, sites, size=.22, native=False, limit=600.):
    poses = trace[(trace[:, 0] >= 0) & (trace[:, 0] <= limit), :4] if native else resample(trace, limit)
    camera = Exposure(grid, poses, camera_calibration(BUNDLED, 640))
    result = {'samples':len(poses), 'size_m':size, 'source':'sensor_ticks' if native else 'virtual_10hz',
              'through_sec':round(float(poses[-1, 0]), 3) if len(poses) else None}
    for side in ('west', 'east'):
        counts = []
        for label, i, j, x, y, normal in sites:
            if label == side:
                times = camera.times(x, y, 0. if normal == 1 else math.pi, size)
                counts.append((i, j, len(times)))
        result[side] = {'total':len(counts), **{f'at_{n}':sum(c >= n for _, _, c in counts) for n in (1,3,5)}}
        gaps = {(i, j) for i, j, c in counts if c < 3}
        longest = 0
        for i, j in gaps:
            n = 1
            while (i, j+n) in gaps:
                n += 1
            longest = max(longest, n)
        result[side]['longest_gap_m'] = longest*.25
        result[side]['sites'] = counts
    result['markers'] = {}
    for tag in tags:
        times = camera.times(tag['x'], tag['y'], tag['normal_rad'], tag['size'], tag['height'])
        near = np.hypot(poses[:,1]-tag['x'], poses[:,2]-tag['y']) <= 2.
        result['markers'][str(tag['id'])] = {
            'samples':len(times), 'third_sec':round(float(times[2]), 3) if len(times)>=3 else None,
            'within_2m_sec':round(float(poses[near][0, 0]), 3) if near.any() else None}
    return result


def preview_sweeps(trace, turns, minimum_deg):
    """Screen larger angles on fixed paths. No new SLAM, braking or control feedback."""
    result = trace.copy()
    extra = 0.
    # Work backwards so indices and times for earlier turns stay unchanged.
    for t, degrees in reversed(turns):
        if degrees >= minimum_deg:
            continue
        window = np.flatnonzero((trace[:,0] >= t) & (trace[:,0] < t+5.))
        if len(window) < 2:
            continue
        peak = window[np.argmin(np.unwrap(trace[window,3]))]
        sweep = math.radians(minimum_deg-degrees)
        steps = math.ceil(sweep/.6*10)
        span = 2*steps/10
        added = np.tile(trace[peak], (2*steps, 1))
        ramp = np.linspace(0., sweep, steps+1)
        added[:,3] -= np.r_[ramp[1:], ramp[-2::-1]]
        added[:,0] += np.arange(1, 2*steps+1)/10
        result[peak+1:,0] += span
        result = np.insert(result, peak+1, added, axis=0)
        extra += span
    return result, round(extra, 1)


def turn_log(directory):
    from sim_clock import event_clock
    convert = event_clock(directory)
    log = (directory/'console.log').read_text(errors='replace')
    start = re.search(r'\[([\d.]+)\] \[explorer\]: Mission started', log)
    if not start:
        raise ValueError(f'No mission start in {directory}')
    pattern = r'\[([\d.]+)\] \[explorer\]: Right-wall camera survey: turn (\d+) degrees'
    begin = convert(start[1])
    return begin, [(convert(t)-begin, int(deg)) for t, deg in re.findall(pattern, log)]


def load_run(directory, native):
    meta = json.loads((directory/'simulation.json').read_text())
    if native and not meta.get('path_only'):
        raise ValueError('--native needs a path-only sensor trace')
    start, _ = turn_log(directory)
    path = directory/('sim_view_samples.csv' if native else 'sim_ground_truth.csv')
    if not path.exists():
        path = path.with_suffix('.csv.gz')
    trace = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    trace[:,0] -= start
    end = json.loads((directory/'summary.json').read_text())['elapsed_sec']
    trace = trace[(trace[:,0]>=0) & (trace[:,0]<=end), :4]
    if native and (not np.all(np.isfinite(trace)) or np.any(np.diff(trace[:,0]) <= 0)):
        raise ValueError('Invalid or duplicate sample times')
    world = directory/'world'
    return load_map_yaml(world/'map.yaml'), trace, json.loads((world/'markers.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='*', type=Path)
    parser.add_argument('--history', action='store_true', help='also rescore the 14 archived paths')
    parser.add_argument('--native', action='store_true', help='use recorded simulation sensor ticks')
    parser.add_argument('--size', type=float, default=.22, help='hypothetical wall marker width (m)')
    parser.add_argument('--preview-min-deg', type=int, choices=(65,85,105),
                        help='screen larger turns on native 45-degree survey logs without driving')
    parser.add_argument('--output', type=Path, help='write detailed JSON')
    args = parser.parse_args()
    if not (args.runs or args.history) or (args.native and args.history) or not 0 < args.size <= 1:
        parser.error('provide run directories or --history, with a valid size; --history uses virtual samples')
    if args.preview_min_deg and not args.native:
        parser.error('--preview-min-deg requires --native and a path-only run')
    sites = list(side_sites(layers()[2]))
    extra = {}
    runs = {}
    if args.history:
        html = (BUNDLED/'comparison/path-replay.html').read_text()
        data = json.loads(html.split('id="records">', 1)[1].split('</script>',1)[0])
        worlds = {key:compose(BUNDLED/name) for key,name in
                  [('default','layout.yaml'), ('moved','layout-moved.yaml')]}
        for name, run in data['runs'].items():
            grid, _, _, tags = worlds[run['info']['layout']]
            runs[name] = grid, np.array(run['trace']), tags
    for directory in args.runs:
        if directory.name in runs:
            parser.error(f'duplicate run name {directory.name}')
        grid, trace, tags = load_run(directory, args.native)
        if args.preview_min_deg:
            _, turns = turn_log(directory)
            if not turns:
                parser.error(f'No recorded camera turns in {directory}')
            trace, extra[directory.name] = preview_sweeps(trace, turns, args.preview_min_deg)
        runs[directory.name] = grid, trace, tags
    out = {}
    for name, run in runs.items():
        result = score(*run, sites, args.size, args.native)
        if name in extra:
            result.update(source='fixed_path_preview', minimum_deg=args.preview_min_deg, extra_s=extra[name])
            print(f'PREVIEW {args.preview_min_deg} deg, +{extra[name]} s', end=' ')
        out[name] = result
        print(name, *(f"{label}={result[label]['at_3']}/{result[label]['total']}" for label in ('west','east')),
              'third_sec', {k:v['third_sec'] for k,v in result['markers'].items()})
    if args.output:
        args.output.write_text(json.dumps(out, allow_nan=False, separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
