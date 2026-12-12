"""Offline truth comparisons for the portable simulation. No ROS publishers."""
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml
from tb4_mission.map_io import load_map_yaml, save_wall_coverage_map, write_json
from tb4_mission.visual_coverage import VisualCoverage
from sim_world import camera_calibration


def rotation(angle):
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def alignment(trace, poses):
    # Establish the two frames once near the start. Do not refit away SLAM drift.
    for stamp, x, y, heading in poses:
        i = int(np.searchsorted(trace[:, 0], stamp))
        if not 0 < i < len(trace) or trace[i,0]-trace[i-1,0] > 1.5:
            continue
        a,b = trace[i-1],trace[i]
        blend = (stamp-a[0])/(b[0]-a[0])
        xy = a[1:3]+blend*(b[1:3]-a[1:3])
        yaw = a[3]+blend*math.remainder(b[3]-a[3],math.tau)-heading
        axes = rotation(yaw)
        return axes, xy-axes@[x,y]
    return None


def map_scores(world, estimated, transform):
    axes, offset = transform
    rows,cols = np.nonzero(world.data.reshape(world.height,world.width)>=0)
    xy = np.column_stack(world.cell_to_world(cols,rows))
    local = ((xy-offset)@axes - (estimated.origin_x, estimated.origin_y))@rotation(estimated.origin_yaw)
    x,y = np.floor(local/estimated.resolution).astype(int).T
    inside = (x>=0)&(y>=0)&(x<estimated.width)&(y<estimated.height)
    sampled = np.full(len(x), -1)
    sampled[inside] = estimated.data[y[inside]*estimated.width+x[inside]]
    occupied = world.data[rows*world.width+cols]>=65
    hits = (sampled>=65)&occupied
    return {'known_fraction':float(np.mean(sampled>=0)),
            'occupied_iou':float(hits.sum()/max(1, np.count_nonzero((sampled>=65)|occupied))),
            'truth_known_cells':len(x)}


def fixed_coverage(directory, world, fixed, start, trace):
    cells = fixed.data.reshape(fixed.height, fixed.width)
    free = (cells==0).astype(np.uint8)
    traversable = cv2.distanceTransform(free,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*fixed.resolution>.22
    _,regions = cv2.connectedComponents(traversable.astype(np.uint8), connectivity=4)
    sx,sy = fixed.world_to_cell(*start[:2])
    if regions[sy,sx] == 0:
        raise ValueError('Invalid free-space start for evaluating fixed walls')
    radius = math.ceil(.22/fixed.resolution)+1
    reachable = cv2.dilate((regions==regions[sy,sx]).astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    inventory = np.where((reachable==0)&(cells==0),-1,cells)
    vis = VisualCoverage()
    width,height,k,_,_ = camera_calibration(directory/'world',640)
    vis.set_camera_info(SimpleNamespace(width=width,height=height,k=k,d=[0.]*5,distortion_model='plumb_bob'))
    patches = vis.surface_patches(replace(fixed,data=inventory.ravel()))
    with (directory/'marker_quality.csv').open() as stream:
        stamps = np.array(sorted({float(row['image_stamp_sec']) for row in csv.DictReader(stream)}))
    # Use actual camera arrival evidence near each 2 Hz ground-truth pose.
    indices = np.searchsorted(stamps, trace[:,0]-.15)
    valid = indices < len(stamps)
    valid[valid] = stamps[indices[valid]] <= trace[valid,0]+.15
    poses = trace[valid]
    for t,x,y,yaw in poses[:,:4]:
        vis.observe(world,x+.08*math.cos(yaw),y+.08*math.sin(yaw),yaw)
    states = {'observed':patches & vis.observed,'partial':(patches & vis.seen)-vis.observed,
              'unseen':patches-vis.seen-vis.observed}
    save_wall_coverage_map(world, directory/'sim-fixed-wall-fov.png',vis.layers(world,states),
                           title='Fixed walls: estimated camera coverage')
    from sim_wall_diagnostics import wall_diagnostics
    wall_diagnostics(directory, world, inventory, states, vis, poses, trace)
    return {key:len(value) for key,value in states.items()}


def mission_evidence(directory, summary, log, trace, tags):
    """Use the mission clock for both image confirmations and ground-truth checks."""
    from analyze_run import at_time, rows

    elapsed = summary.get('elapsed_sec')
    result = dict(mission_sec=elapsed, reason=summary.get('reason'), stop_confirmed=summary.get('stop_confirmed'))
    start = next((t for t, msg in log if msg.startswith('Mission started')), None)
    if start is None or elapsed is None:
        return result
    lap = next((t for t, msg in log if t >= start and msg.startswith('Right-wall lap complete')), None)
    entry = next((t for t, msg in log if t >= start and msg.startswith('Right-wall scan control:')
                  and msg.endswith(' -> following.')), None)
    result['wall_lap_sec'] = round(lap-start, 1) if lap is not None else None
    if entry is not None and lap is not None:
        original, returned = (at_time(trace[:, :4], t) for t in (entry, lap))
        if original is not None and returned is not None:
            result['lap_return_distance_m'] = round(math.dist(original[:2], returned[:2]), 3)
            result['lap_return_heading_rad'] = round(abs(math.remainder(returned[2]-original[2], math.tau)), 3)
    frames, confirmed = {}, {}
    for row in rows(directory/'marker_events.csv'):
        stamp = float(row['image_stamp_sec'])
        if not start <= stamp <= start+elapsed:
            continue
        tag = row['id']
        if row['status'] == 'id_detected':
            frames.setdefault(tag, set()).add(stamp)
        elif row['status'] == 'confirmed':
            confirmed[tag] = min(confirmed.get(tag, math.inf), stamp)
    result['decoded_frames'] = {tag: len(stamps) for tag, stamps in frames.items()}
    result['marker_confirmed_sec'] = {tag: round(stamp-start, 1) for tag, stamp in confirmed.items()}
    positions = trace[(start <= trace[:, 0]) & (trace[:, 0] <= start+elapsed)]
    approaches = {}
    for tag in tags:
        distances = np.hypot(positions[:, 1]-tag['x'], positions[:, 2]-tag['y'])
        arrivals = positions[distances <= 2., 0]
        approaches[str(tag['id'])] = round(arrivals[0]-start, 1) if len(arrivals) else None
    result['marker_within_2m_sec'] = approaches
    return result


def evaluate(directory, summary, poses, log=()):
    source = directory/'world'
    if not (source/'fixed.yaml').is_file():
        return
    world = load_map_yaml(source/'map.yaml')
    sim = json.loads((directory/'simulation.json').read_text())
    trace = np.loadtxt(directory/'sim_ground_truth.csv',delimiter=',',skiprows=1,ndmin=2)
    if not len(trace):
        return
    wall = summary.get('right_wall',{})
    tags = json.loads((source/'markers.json').read_text())
    score = {'wall_lap_complete':bool(wall.get('loop_completed')),
             'wall_lap_m':wall.get('route_m'),
             'blocked_simulation_steps':int(trace[-1,4])}
    score.update(mission_evidence(directory, summary, log, trace, tags))
    if (directory/'marker_quality.csv').is_file():
        score['fixed_wall_fov_patches'] = fixed_coverage(directory,world,load_map_yaml(source/'fixed.yaml'),
                                                       sim['start'],trace)
    transform = alignment(trace,poses)
    if transform is not None:
        for name in ('lap-map','map'):
            file = directory/(name+'.yaml')
            if file.is_file():
                score[name] = map_scores(world,load_map_yaml(file),transform)
        axes, offset = transform
        expected = [o for o in yaml.safe_load((source/'layout.yaml').read_text())['objects'] if o['label'] in (1,2)]
        # Repeated visits are the same inferred object.
        visits = {tuple(b['center']): b for key in ('queued_boxes','deferred_boxes','box_inspections')
                  for b in wall.get(key,[])}
        matches = {}
        extras = list(visits)
        if expected and visits:
            xy = np.array(list(visits))@axes.T+offset
            error = np.linalg.norm(np.array([[o['x'],o['y']] for o in expected])[:,None,:]-xy,axis=2)
            rows,cols = linear_sum_assignment(np.where(error<=.75,error,1e6))
            for i,j in zip(rows,cols):
                if error[i,j]<=.75:
                    key = list(visits)[j]
                    matches[expected[i]['name']] = {'center_error_m':round(float(error[i,j]),3),
                        'estimated_center_map_m':list(key), 'estimated_center_world_m':xy[j].tolist(),
                        'viewed_faces':visits[key]['faces'].count('viewed'), 'faces':visits[key]['faces']}
                    extras.remove(key)
        score['boxes'] = {o['name']:matches.get(o['name']) for o in expected}
        score['unmatched_estimates_world_xy'] = [(axes@xy+offset).tolist() for xy in extras]
        confirmed = {}
        if (directory/'targets.csv').is_file():
            with (directory/'targets.csv').open() as stream:
                confirmed = {int(r['id']): axes@[float(r['x']),float(r['y'])]+offset for r in csv.DictReader(stream)}
        score['markers'] = {str(m['id']): {'confirmed':m['id'] in confirmed,
            'error_m':round(math.dist(confirmed[m['id']],(m['x'],m['y'])),3) if m['id'] in confirmed else None}
            for m in tags}
        score['unexpected_marker_ids'] = sorted(set(confirmed)-{m['id'] for m in tags})
    write_json(directory/'sim-evaluation.json',score)
    print(directory/'sim-evaluation.json')
