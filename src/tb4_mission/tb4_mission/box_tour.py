"""Order whole-box inspections on the loop-closing SLAM grid."""
from functools import lru_cache
import math

import numpy as np

from .box_route import BoxRouteGrid
from .fast_frontier import _distances


def best_order(options, cost):
    """Open tour over ordered view sequences, with no return-to-start leg.

    The state is the subset of completed boxes and the last exit pose. Keep
    each box contiguous so the existing frame verifier owns one box at a time.
    """
    @lru_cache(None)
    def solve(remaining, last):
        if not remaining:
            return 0., ()
        best = (math.inf, ())
        for index, choices in enumerate(options):
            if not (remaining & (1 << index)):
                continue
            for k, sequence in enumerate(choices):
                travel = sum(cost(a, b) for a, b in zip((last, *sequence), sequence))
                if not math.isfinite(travel):
                    continue
                suffix, order = solve(remaining ^ (1 << index), sequence[-1])
                if travel+suffix < best[0]:
                    best = travel+suffix, ((index, k), *order)
        return best

    return solve((1 << len(options))-1, 0)


def _choices(inspection, grid, pose, safe, reachable):
    # Opposite corners are defined in the fitted box frame, even on rotated boxes.
    # Keep the first clear two-face pose per corner, shifting for table legs.
    views = {}
    offsets = [(0., 0.), (0., .10), (-.20, 0.), (.20, 0.), (0., .25),
               (-.30, .15), (.30, .15)]
    for corner in range(4):
        for angle, extra in offsets:
            view = inspection._candidate(corner, angle, extra)
            if view is None:
                continue
            x, y = grid.world_to_cell(*view.xy)
            if (grid.inside(x, y) and math.isfinite(reachable[y, x])
                    and inspection._pose_clear(grid, view) and inspection.view_visible(grid, view)):
                views[corner] = view
                break
    pairs = [(views[i], views[(i+2) % 4]) for i in views if (i+2) % 4 in views]
    if pairs:
        return pairs
    # No clear diagonal. Include a multi-stop alternative in the same tour
    # when all four faces can still be reached.
    if inspection.select_view(grid, pose[:2], travel=(safe, reachable)):
        if len({side for v in inspection.plan for side in v.sides if v.section is None}) == 4:
            return [tuple(inspection.plan), tuple(reversed(inspection.plan))]
    return []


def plan_tour(grid, pose, inspections, polygons):
    """Return ordered (queue index, suggested views) and diagnostics. No live state writes."""
    if not inspections or len(inspections) > 8:
        return [], dict(reason='queue_size')
    first = inspections[0]
    obstacles = BoxRouteGrid(grid, polygons, first.live_points, first.radius,
                             first.route_points[len(first.live_points):], departure_recovery=True)
    start = obstacles.start_cell(pose[:2])
    if start is None:
        return [], dict(reason='start_clearance')
    safe = obstacles.gap > obstacles.required + grid.resolution/2
    reachable = _distances(safe, start[::-1], grid.resolution)
    choices, indices = [], []
    for i, inspection in enumerate(inspections):
        paths = _choices(inspection, grid, pose, safe, reachable)
        if paths:
            choices.append(paths)
            indices.append(i)
    if not choices:
        return [], dict(reason='no_complete_views')

    # Cache each unique viewpoint's distance field only until the small
    # pairwise cost matrix has been filled.
    poses = [pose]
    nodes = {}
    def node(view):
        if id(view) not in nodes:
            nodes[id(view)] = len(poses)
            poses.append((*view.xy, view.yaw))
        return nodes[id(view)]

    options = [[tuple(node(v) for v in seq) for seq in paths] for paths in choices]
    cells = [start[::-1], *(grid.world_to_cell(*p[:2])[::-1] for p in poses[1:])]
    seconds = np.full((len(poses), len(poses)), math.inf)
    for i, (x, y, yaw) in enumerate(poses):
        distances = reachable if i == 0 else _distances(safe, cells[i], grid.resolution)
        for j, (u, v, heading) in enumerate(poses):
            direction = math.atan2(v-y, u-x)
            turn = abs(math.remainder(direction-yaw, math.tau)) + abs(math.remainder(heading-direction, math.tau))
            seconds[i, j] = distances[cells[j]]/.23 + turn/.60
    elapsed, order = best_order(options, lambda i, j: seconds[i, j])
    if not order:
        return [], dict(reason='disconnected')
    plan = [(indices[i], choices[i][k]) for i, k in order]
    return plan, dict(estimated_motion_sec=round(elapsed, 2),
                      combinations=math.factorial(len(choices))*math.prod(map(len, choices)),
                      order=[dict(queue_index=i, corners=[v.corner+1 if v.corner is not None else None for v in seq],
                                  views=[[float(v.xy[0]), float(v.xy[1]), v.yaw] for v in seq])
                             for i, seq in plan],
                      local_only=[i for i in range(len(inspections)) if i not in indices])
