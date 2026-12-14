"""Targeted long-wall views inferred from the live SLAM grid and TF history."""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .fast_frontier import _distance, _distances
from .frontier import FrontierGoal


def _indices(grid, points):
    c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
    xy = points - (grid.origin_x, grid.origin_y)
    return np.floor(xy @ np.array([[c, -s], [s, c]]) / grid.resolution).astype(int)


def _free_at(grid, free, points):
    x, y = np.moveaxis(_indices(grid, points), -1, 0)
    inside = (x >= 0) & (x < grid.width) & (y >= 0) & (y < grid.height)
    return inside & free[np.where(inside, y, 0), np.where(inside, x, 0)]


def long_sides(grid):
    """Fit the room's axes to observed space, then follow each side's recesses."""
    cells = np.asarray(grid.data).reshape(grid.height, grid.width)
    free = (cells >= 0) & (cells <= 25)
    rows, cols = np.nonzero(free)
    if len(rows) < 100:
        return
    points = np.column_stack(grid.cell_to_world(cols, rows))
    centre, spans, angle = cv2.minAreaRect(points.astype(np.float32))
    if min(spans) < 2. or max(spans) < 1.15*min(spans):
        return
    yaw = math.radians(angle) + (math.pi/2 if spans[0] < spans[1] else 0.)
    tangent = np.array([math.cos(yaw), math.sin(yaw)])
    rows, cols = np.nonzero(cells >= 65)
    hits = np.column_stack(grid.cell_to_world(cols, rows))
    for sign in (-1, 1):
        normal = sign*np.array([-tangent[1], tangent[0]])  # into room
        near_side = (hits-centre) @ normal < -.30*min(spans)
        edge = hits[near_side & _free_at(grid, free, hits+normal*grid.resolution*1.6)]
        if not len(edge):
            continue
        # The outermost supported return in each strip rejects foreground legs.
        bins = np.rint((edge-centre) @ tangent/.20).astype(int)
        order = np.lexsort((edge @ normal, bins))
        keys, first = np.unique(bins[order], return_index=True)
        anchors = edge[order[first]] + .5*grid.resolution*normal
        depth = anchors @ normal
        support = ((abs(keys[:, None]-keys) <= 2) & (abs(depth[:, None]-depth) < .14))
        anchors = anchors[support.sum(axis=1) >= 3]
        if len(anchors):
            yield anchors, normal


def _unblocked(grid, free, eyes, targets, normal):
    """Check sight lines across the paper. Allow for the rasterized wall endpoint."""
    clear = np.ones(len(targets), dtype=bool)
    tangent = np.array([-normal[1], normal[0]])
    fractions = np.linspace(0, 1, math.ceil(3.6/grid.resolution)+1)
    for offset in (0., -.14, .14, -.07, .07):
        indices, = np.nonzero(clear)
        end = targets[indices]+offset*tangent+normal*grid.resolution*1.5
        start = eyes[indices]
        rays = start[:, None]+(end-start)[:, None]*fractions[None, :, None]
        clear[indices] = _free_at(grid, free, rays).all(axis=1)
    return clear


def covered(grid, free, anchors, normal, history, mount, angles):
    """Count only measured views with a full-width target inside the camera."""
    if not len(history):
        return np.zeros(len(anchors), dtype=bool)
    x, y, yaw = np.asarray(history).T
    c, s = np.cos(yaw), np.sin(yaw)
    eyes = np.column_stack((x+c*mount[0]-s*mount[1], y+s*mount[0]+c*mount[1]))
    pairs = cKDTree(eyes).sparse_distance_matrix(cKDTree(anchors), 1.8, output_type='coo_matrix')
    i, j = pairs.row, pairs.col
    delta = anchors[j]-eyes[i]
    keep = (pairs.data >= .42) & (-delta @ normal >= .5*pairs.data)
    tangent = np.array([-normal[1], normal[0]])
    for offset in (-.14, .14):
        dx, dy = (delta+offset*tangent).T
        bearing = np.arctan2(dy, dx)-yaw[i]-mount[2]
        bearing = (bearing+math.pi) % math.tau - math.pi
        keep &= (bearing >= min(angles)) & (bearing <= max(angles))
    i, j = i[keep], j[keep]
    visible = _unblocked(grid, free, eyes[i], anchors[j], normal)
    # Control samples arrive at 5 Hz. Require three distinct recorded poses.
    return np.bincount(j[visible], minlength=len(anchors)) >= 3


def next_view(grid, pose, history, mount, angles, radius, attempted):
    """Greedy set cover with obstacle-aware travel distance, refreshed after each stop."""
    cells = np.asarray(grid.data).reshape(grid.height, grid.width)
    free = (cells >= 0) & (cells <= 25)
    clearance = _distance(free)*grid.resolution - grid.resolution/math.sqrt(2)
    safe = clearance > radius+.05
    x, y = grid.world_to_cell(*pose[:2])
    if not grid.inside(x, y) or not safe[y, x]:
        return None, dict(reason='no_clear_departure')
    costs = _distances(safe, (y, x), grid.resolution)
    step = max(1, round(.15/grid.resolution))
    r, c = np.nonzero((np.isfinite(costs) & (clearance > radius+.19))[::step, ::step])
    r, c = r*step, c*step
    stops = np.column_stack(grid.cell_to_world(c, r))
    travel = costs[r, c]
    if attempted:
        travel[cKDTree(attempted).query(stops)[0] < .75] = np.inf
    best = None
    stats = dict(sites=0, missing=0, gain=0)
    for anchors, normal in long_sides(grid):
        seen = covered(grid, free, anchors, normal, history, mount, angles)
        missing = anchors[~seen]
        stats['sites'] += len(anchors)
        stats['missing'] += len(missing)
        if not len(missing):
            continue
        pairs = cKDTree(stops).sparse_distance_matrix(cKDTree(missing), 1.70, output_type='coo_matrix')
        i, j = pairs.row, pairs.col
        depth = (stops[i]-missing[j]) @ normal
        ok = (depth > .75) & (depth > .72*pairs.data) & np.isfinite(travel[i])
        i, j = i[ok], j[ok]
        visible = _unblocked(grid, free, stops[i], missing[j], normal)
        gain = np.bincount(i[visible], minlength=len(stops))
        if not np.any(gain):
            continue
        score = gain/(4.+travel)
        k = int(score.argmax())
        if best is None or score[k] > best.score:
            yaw = math.atan2(-normal[1], -normal[0])-mount[2]
            best = FrontierGoal(*map(float, stops[k]), yaw, float(travel[k]), 0, float(score[k]))
            stats['gain'] = int(gain[k])
    return best, stats
