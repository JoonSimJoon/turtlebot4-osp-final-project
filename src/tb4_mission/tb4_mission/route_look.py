"""Choose at most one optional centre-facing pause on a checked box path."""
from dataclasses import replace
import math

import numpy as np

from .box_inspection import BoxView


def bearing(xy, centre):
    return math.atan2(centre[1]-xy[1], centre[0]-xy[0])


def difference(a, b):
    return abs(math.remainder(a-b, math.tau))


def plan_with_look(inspection, grid, pose, polygons, budget):
    """Run on the planning snapshot. Only send a prefix, then replan from rest."""
    routes = inspection.checked_entry_routes(grid, pose, polygons)
    if not routes or inspection.box.look_attempted or not inspection.box.observed_from:
        return routes
    lengths = [np.linalg.norm(np.diff(np.asarray(r.poses)[:, :2], axis=0), axis=1) for r in routes]
    # Reserve motion, path handoffs, heading changes and regular frame verification.
    spare = budget - sum(float(x.sum())/.20 + 9. for x in lengths)
    if spare < 5.:
        return routes
    centre = inspection.box.vertices.mean(axis=0)
    bearings = [bearing(p, centre) for p in inspection.box.observed_from]
    bearings.extend(bearing(v.xy, centre) for v in inspection.plan)
    path = routes[0].poses
    distances = np.r_[0., np.cumsum(lengths[0])]
    candidates = []
    last = 0.
    for i, (x, y, heading) in enumerate(path):
        along = distances[i]
        if along < .55 or distances[-1]-along < .55 or along-last < .09:
            continue
        last = along
        distance = math.dist((x, y), centre)
        if not .78 <= distance <= 1.8:
            continue
        optical = bearing((x, y), centre)
        gap = min(difference(optical, a) for a in bearings)
        yaw = math.remainder(optical-inspection.mount[2], math.tau)
        turn = difference(yaw, heading)
        # A sector already in the forward camera is not worth a stop.
        if gap < math.radians(53) or turn < math.radians(32):
            continue
        cost = 4. + turn/.42 + turn/.60
        if cost > spare:
            continue
        # Prefer a new aspect between the planned diagonals, allowing for
        # orientation error in the fitted rectangle. Penalize turns both ways.
        gain = 16.*min(1., gap/(math.pi/2)) - cost
        if gain > 0.:
            candidates.append((gain, i, yaw, optical, cost))
    for _, i, yaw, optical, cost in sorted(candidates, reverse=True):
        xy = np.asarray(path[i][:2])
        c, s = math.cos(yaw), math.sin(yaw)
        camera = xy+np.array([[c, -s], [s, c]]) @ inspection.mount[:2]
        side = max(range(4), key=lambda j: (camera-centre) @ inspection.box.face(j)[1])
        view = BoxView(None, (side,), centre, xy, yaw, camera, float(distances[i]), look_sec=cost)
        if not inspection._pose_clear(grid, view) or not inspection.view_visible(grid, view):
            continue
        inspection.view = view
        inspection.plan = [view, *inspection.plan]
        prefix = replace(routes[0], poses=path[:i]+((*path[i][:2], yaw),))
        return [prefix, replace(routes[0], poses=path[i:]), *routes[1:]]
    return routes
