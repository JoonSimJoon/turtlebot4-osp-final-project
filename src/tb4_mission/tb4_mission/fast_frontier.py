"""Bounded, ROS-independent information-per-travel-time frontier exploration.

NumPy/SciPy do the map-wide work. Rays stop at obstacles and only extrapolate
0.8 m into unknown space: information is an estimate, never a coverage guarantee.
Nav2 remains responsible for the current costmap, collisions and execution.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .corner_inspection import corner_viewpoints, right_angle_corners
from .frontier import FrontierGoal, known_line_of_sight


@dataclass(frozen=True)
class MappingPlan:
    goals: tuple
    frontier_cells: int
    reachable_cells: int
    candidate_count: int
    corner_goals: tuple = ()
    uninspected_corners: int = 0


class StartPositionBlocked(ValueError):
    """The current map cannot certify the robot's starting footprint."""


def _distance(mask):
    # Outside the map is not known free space.
    return ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]


def _travel_graph(reachable, resolution, penalty=None):
    """Exact 8-connected metric distances; diagonals cannot cut corners."""
    ids = np.full(reachable.shape, -1, dtype=np.int32)
    ids[reachable] = np.arange(np.count_nonzero(reachable), dtype=np.int32)
    sources, targets, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ya = slice(0, -dy or None)
        yb = slice(dy, None)
        xa = slice(0, -dx) if dx > 0 else slice(-dx, None) if dx < 0 else slice(None)
        xb = slice(dx, None) if dx > 0 else slice(0, dx) if dx < 0 else slice(None)
        valid = reachable[ya, xa] & reachable[yb, xb]
        if dy and dx:
            valid &= reachable[ya, xb] & reachable[yb, xa]
        a, b = ids[ya, xa][valid], ids[yb, xb][valid]
        sources.extend((a, b))
        targets.extend((b, a))
        step = np.full(a.size, math.hypot(dx, dy) * resolution)
        if penalty is not None:
            step *= 1 + np.maximum(penalty[ya, xa][valid], penalty[yb, xb][valid])
        weights.extend((step, step))
    size = np.count_nonzero(reachable)
    graph = coo_matrix((np.concatenate(weights),
                        (np.concatenate(sources), np.concatenate(targets))),
                       shape=(size, size)).tocsr()
    return ids, graph


def _distances(reachable, start, resolution):
    ids, graph = _travel_graph(reachable, resolution)
    costs = dijkstra(graph, directed=True, indices=int(ids[start]))
    result = np.full(reachable.shape, np.inf)
    result[reachable] = costs
    return result


def visible_unknown_area(grid, cell, sensor_range=3.0, unknown_depth=0.8, rays=96, _data=None):
    """Sample unique unknown cells, occlusion checked, in square meters.

The half-cell ray steps also check both adjacent cells at diagonal crossings.
An occupied or uncertain known cell blocks a ray, including corner grazes.
"""
    data = (_data if _data is not None else
            np.asarray(grid.data, dtype=np.int16).reshape(grid.height, grid.width))
    angles = np.arange(rays) * (2 * math.pi / rays)
    cs, sn = np.cos(angles), np.sin(angles)
    active = np.ones(rays, dtype=bool)
    first_unknown = np.full(rays, np.inf)
    previous_x = np.full(rays, cell[0], dtype=int)
    previous_y = np.full(rays, cell[1], dtype=int)
    seen = []
    for distance in np.arange(grid.resolution * 0.5, sensor_range + 1e-9,
                              grid.resolution * 0.5):
        x = np.floor(cell[0] + 0.5 + cs * distance / grid.resolution).astype(int)
        y = np.floor(cell[1] + 0.5 + sn * distance / grid.resolution).astype(int)
        active &= (x >= 0) & (y >= 0) & (x < grid.width) & (y < grid.height)
        indices = np.flatnonzero(active)
        if not indices.size:
            break
        xx, yy = x[indices], y[indices]
        blocked = data[yy, xx] > 25
        diagonal = (xx != previous_x[indices]) & (yy != previous_y[indices])
        blocked |= diagonal & ((data[previous_y[indices], xx] > 25) |
                               (data[yy, previous_x[indices]] > 25))
        active[indices[blocked]] = False
        unknown = indices[(~blocked) & (data[yy, xx] < 0)]
        first_unknown[unknown] = np.minimum(first_unknown[unknown], distance)
        active &= distance <= first_unknown + unknown_depth
        unknown = unknown[active[unknown]]
        seen.extend((y[unknown] * grid.width + x[unknown]).tolist())
        previous_x, previous_y = x, y
    return len(set(seen)) * grid.resolution ** 2


def frontier_near(grid, x, y, radius=0.85):
    """Does a known-free/unknown boundary still exist near a world-space goal?"""
    cx, cy = grid.world_to_cell(x, y)
    r = math.ceil(radius / grid.resolution)
    data = np.asarray(grid.data, dtype=np.int16).reshape(grid.height, grid.width)
    x0, x1 = max(0, cx-r), min(grid.width, cx+r+1)
    y0, y1 = max(0, cy-r), min(grid.height, cy+r+1)
    if x0 >= x1 or y0 >= y1:
        return False
    local = data[y0:y1, x0:x1]
    boundary = (local >= 0) & (local <= 25) & ndimage.binary_dilation(local < 0)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    return bool(np.any(boundary & ((xx-cx)**2 + (yy-cy)**2 <= r*r)))


def plan_mapping(grid, robot_x, robot_y, *, robot_yaw=0.0, robot_radius=0.22,
                 standoff=0.35, min_cluster_cells=4, min_goal_distance=0.35,
                 max_cells=200000, blacklist=(), linear_speed=0.2,
                 angular_speed=0.6, sensor_range=3.0, max_candidates=48,
                 inspected_corners=None):
    """Rank safe viewpoints by occlusion-aware information / estimated seconds.

    The entire connected free component is searched, without a local distance
    cutoff. Oversized maps/searches raise instead of claiming completion. Long
    or curved boundaries yield multiple spatially separated viewpoints.
    """
    if not all(math.isfinite(v) and v > 0 for v in
               (linear_speed, angular_speed, sensor_range)):
        raise ValueError('Planning speeds and sensor range must be finite and positive')
    if robot_radius < 0 or standoff < 0 or max_candidates < 1 or max_cells < 1:
        raise ValueError('Invalid mapping planner limits')
    if len(grid.data) > max_cells * 5:
        raise ValueError('Map too large for bounded mapping search')
    data = np.asarray(grid.data, dtype=np.int16).reshape(grid.height, grid.width)
    free = (data >= 0) & (data <= 25)
    occupied = data >= 65
    clearance = _distance(~occupied) * grid.resolution
    safe = free & (clearance > robot_radius + math.sqrt(0.5) * grid.resolution)
    cx, cy = grid.world_to_cell(robot_x, robot_y)
    if not grid.inside(cx, cy):
        raise StartPositionBlocked(
            f'Robot is outside map: pose=({robot_x:.3f}, {robot_y:.3f}), cell=({cx}, {cy})')
    if not safe[cy, cx]:
        raise StartPositionBlocked(
            'Robot is outside obstacle-clear known free space: '
            f'pose=({robot_x:.3f}, {robot_y:.3f}), cell=({cx}, {cy}), '
            f'occupancy={int(data[cy, cx])}, clearance={clearance[cy, cx]:.3f}m, '
            f'required>{robot_radius + math.sqrt(0.5) * grid.resolution:.3f}m')
    labels, _ = ndimage.label(safe)
    reachable = labels == labels[cy, cx]
    count = int(np.count_nonzero(reachable))
    if count > max_cells:
        raise ValueError('Reachable component exceeds mapping search limit')
    frontier = reachable & ndimage.binary_dilation(data < 0)
    frontier_count = int(np.count_nonzero(frontier))
    corners = right_angle_corners(grid, occupied, inspected_corners) if inspected_corners is not None else ()
    if not frontier_count and not corners:
        return MappingPlan((), 0, count, 0)
    costs = _distances(reachable, (cy, cx), grid.resolution)
    unknown_clearance = _distance(free) * grid.resolution
    eligible = reachable & (unknown_clearance >= max(standoff, robot_radius +
                                                   math.sqrt(0.5)*grid.resolution))
    yy, xx = np.indices(data.shape)
    eligible &= np.hypot(xx-cx, yy-cy) * grid.resolution >= min_goal_distance
    # Transform blacklist coordinates into the map lattice once (origins can rotate).
    for bx, by, radius in blacklist:
        dx, dy = bx-grid.origin_x, by-grid.origin_y
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        bx = (c*dx+s*dy)/grid.resolution - 0.5
        by = (-s*dx+c*dy)/grid.resolution - 0.5
        eligible &= np.hypot(xx-bx, yy-by)*grid.resolution > radius
    corner_goals = corner_viewpoints(grid, corners, eligible, costs, (robot_x, robot_y),
                                    robot_yaw, linear_speed, angular_speed)
    if not frontier_count:
        return MappingPlan((), 0, count, 0, corner_goals, len(corners))
    groups, _ = ndimage.label(frontier, structure=np.ones((3, 3)))
    sizes = np.bincount(groups.ravel())
    near_frontier, closest = ndimage.distance_transform_edt(~frontier, return_indices=True)
    eligible &= near_frontier * grid.resolution <= max(standoff, robot_radius) + 0.4
    rows, cols = np.nonzero(eligible)
    if not rows.size:
        return MappingPlan((), frontier_count, count, 0, corner_goals, len(corners))
    fy, fx = closest[:, rows, cols]
    group_ids = groups[fy, fx]
    keep = sizes[group_ids] >= min_cluster_cells
    rows, cols, fy, fx, group_ids = (v[keep] for v in (rows, cols, fy, fx, group_ids))
    # One representative per ~1 m boundary tile and cluster. Shortlist by route
    # cost before ray scoring, retaining wide frontiers and nearby small openings.
    stride = max(1, round(1.0/grid.resolution))
    tiles_x, tiles_y = math.ceil(grid.width/stride), math.ceil(grid.height/stride)
    keys = (group_ids*tiles_y + fy//stride)*tiles_x + fx//stride
    preference = costs[rows, cols] + np.abs(near_frontier[rows, cols]*grid.resolution-standoff)
    order = np.argsort(preference, kind='stable')
    _, first = np.unique(keys[order], return_index=True)
    choices = order[np.sort(first)][:max_candidates]
    goals = []
    for i in choices:
        row, col = int(rows[i]), int(cols[i])
        x, y = grid.cell_to_world(col, row)
        front_x, front_y = grid.cell_to_world(int(fx[i]), int(fy[i]))
        if not known_line_of_sight(grid, x, y, front_x, front_y):
            continue
        gain = visible_unknown_area(grid, (col, row), sensor_range=sensor_range, _data=data)
        if gain <= 0:
            continue
        bearing = math.atan2(y-robot_y, x-robot_x)
        turn = abs(math.atan2(math.sin(bearing-robot_yaw), math.cos(bearing-robot_yaw)))
        distance = float(costs[row, col])
        seconds = 2.0 + distance/linear_speed + turn/angular_speed
        score = gain/seconds
        yaw = math.atan2(front_y-y, front_x-x)
        goals.append(FrontierGoal(x, y, yaw, distance, int(sizes[group_ids[i]]), score))
    return MappingPlan(tuple(sorted(goals, key=lambda g: g.score, reverse=True)),
                       frontier_count, count, len(choices), corner_goals, len(corners))
