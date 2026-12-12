"""Restore map-frame box observations, never a previous motion command."""
import csv
import json
import math
from pathlib import Path

import numpy as np
from .marker_geometry import rotate_vector


def probe_scan_clear(scan, translation, rotation, direction, distance, radius):
    """Check the swept disk and that the travel-facing half of the scan has coverage."""
    ranges = np.asarray(scan.ranges)
    angles = scan.angle_min + np.arange(len(ranges))*scan.angle_increment
    rays = (np.cos(angles)[:, None]*rotate_vector((1., 0., 0.), rotation)[:2] +
            np.sin(angles)[:, None]*rotate_vector((0., 1., 0.), rotation)[:2])
    finite = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    clearance = radius + .09
    if not scan.range_max > distance + clearance + math.hypot(*translation):
        return False
    valid = finite | np.isposinf(ranges)
    bearings = np.arctan2(rays[valid, 1], direction*rays[valid, 0])
    if not np.histogram(bearings, bins=18, range=(-math.pi/2, math.pi/2))[0].all():
        return False
    xy = ranges[finite, None]*rays[finite] + translation
    x = direction*xy[:, 0]
    return not np.any(np.hypot(x-np.clip(x, 0., distance), xy[:, 1]) <= clearance)


def saved_robot_pose(directory, map_frame, base_frame):
    """Use only the final map-to-base sample, if fresh at the end of logging."""
    path = Path(directory) / 'sensor_tf.csv'
    if not path.is_file():
        return None
    last = None
    end = 0.
    with path.open() as stream:
        for row in csv.DictReader(stream):
            try:
                end = float(row['receive_unix_sec'])
            except (KeyError, TypeError, ValueError):
                return None
            if (row['kind'], row['frame'], row['source_frame']) == ('tf', map_frame, base_frame):
                last = row
    if not last or last['status'] != 'ok':
        return None
    try:
        pose = {key: float(last[column]) for key, column in [('x', 'x'), ('y', 'y'), ('yaw', 'yaw_rad')]}
        elapsed = end - float(last['receive_unix_sec'])
        age = float(last['age_sec'])
        if (all(map(math.isfinite, pose.values())) and float(last['stamp_sec']) > 0
                and 0 <= elapsed <= 3. and -.2 <= age <= 3. - elapsed):
            return pose
    except (TypeError, ValueError):
        pass
    return None


def saved_targets(directory, frame):
    directory = Path(directory)
    receipt = directory / 'targets_finalized.json'
    if receipt.exists() and json.loads(receipt.read_text())['frame_id'] != frame:
        raise ValueError('Saved marker coordinates use a different map frame')
    with (directory / 'targets.csv').open() as stream:
        targets = {}
        for row in csv.DictReader(stream):
            i, x, y = int(row['id']), float(row['x']), float(row['y'])
            if not 0 <= i < 1024 or not all(map(math.isfinite, (x, y))) or i in targets:
                raise ValueError('Invalid saved marker ID or coordinates')
            targets[i] = dict(id=i, x=x, y=y)
    return targets


def saved_boxes(directory, frame, *, restart=False, require_four_faces=False):
    from .box_inspection import Box, BoxVisit

    wall = json.loads((Path(directory) / 'summary.json').read_text()).get('right_wall')
    if not wall or not wall.get('loop_completed') or wall.get('corner_frame') != frame:
        raise ValueError('Box resume requires a completed wall lap in the selected map frame')
    targets = {} if restart else saved_targets(directory, frame)
    pending, finished = [], []
    for key in ('box_inspections', 'queued_boxes', 'deferred_boxes'):
        for entry in wall.get(key, []):
            vertices = np.array(entry['vertices'], dtype=float)
            if vertices.shape != (4, 2) or not np.isfinite(vertices).all():
                raise ValueError('Invalid saved box vertices')
            edges = np.roll(vertices, -1, axis=0) - vertices
            turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
            if not (np.all(turns > 0) or np.all(turns < 0)) or len(entry['faces']) != 4:
                raise ValueError('Invalid saved box perimeter')
            box = Box(vertices, corner_indices={i-1 for i in entry['corner_numbers']}, require_four_faces=require_four_faces)
            visit = BoxVisit(box, tuple(entry['departure']), entry['wall_distance_m'], phase='queued')
            if restart:
                pending.append(visit)
                continue
            box.marker_ids = set(entry['marker_ids'])
            box.marker_positions = {i: (targets[i]['x'], targets[i]['y']) for i in box.marker_ids}
            box.faces = ['viewed' if f == 'viewed' else 'skipped_marker' if box.stop_for_marker else 'pending'
                         for f in entry['faces']]
            sections = entry.get('viewed_sections', [0]*4)
            if len(sections) != 4 or any(type(mask) is not int or not 0 <= mask <= 7 for mask in sections):
                raise ValueError('Invalid saved box face sections')
            box.viewed_sections = [7 if face == 'viewed' else mask for face, mask in zip(box.faces, sections)]
            box.closest_approach_m = entry.get('closest_approach_m')
            if entry.get('within_2m') and entry.get('approach_xy'):
                box.record_position(entry['approach_xy'])
            complete = box.approached if box.stop_for_marker else all(f == 'viewed' for f in box.faces)
            if complete:
                visit.phase = 'finished'
            (finished if complete else pending).append(visit)
    if not pending:
        if restart:
            raise ValueError('The selected run has no saved box candidates')
        raise ValueError('The selected run has no unfinished box candidates')
    return pending, finished, wall['detected_corners'], targets
