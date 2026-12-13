"""Score potential printed markers on SLAM-estimated faces, without tag locations."""
from itertools import combinations, permutations, product
import math

import numpy as np

# A 22 cm code and its white border, as in the team's virtual wall test.
PAPER_HALF_M = .22 * 9 / 14
MISS_COST_SEC = 12.
STOP_COST_SEC = 5.


def face_quality(inspection, view, side, vertical_slope):
    """Expected usable fraction of three possible sites on a fully visible face.

    Call only after the full face passes the live LiDAR and SLAM ray tests.
    Assume print centre at camera height. Taper the score close to cutoff
    angles to allow for heading error on arrival.
    """
    box = inspection.box
    mid, normal = box.face(side)
    edge = box.vertices[(side+1) % 4]-box.vertices[side]
    width = float(np.linalg.norm(edge))
    slack = width/2-PAPER_HALF_M
    if slack < 0:
        return 0.
    tangent = edge/width
    axis = view.yaw+inspection.mount[2]
    forward = np.array([math.cos(axis), math.sin(axis)])
    low, high = inspection.fov
    quality = 0.
    for shift in (-.55*slack, 0., .55*slack):
        ray = mid+shift*tangent-view.camera_xy
        distance = float(np.linalg.norm(ray))
        if not 0. < distance <= 1.8:
            continue
        cosine = float(-ray @ normal)/distance
        if cosine < .5:
            continue
        margin = math.radians(60)-math.acos(min(1., cosine))
        for end in (ray-PAPER_HALF_M*tangent, ray+PAPER_HALF_M*tangent):
            angle = math.remainder(math.atan2(end[1], end[0])-axis, math.tau)
            depth = float(end @ forward)
            if depth*vertical_slope < PAPER_HALF_M:
                margin = 0.
                break
            margin = min(margin, angle-low, high-angle)
        quality += max(0., min(1., margin/math.radians(3)))
    return quality/3


def marker_choices(inspection, grid, safe, reachable, vertical_slope, keep_near, *, clearance=None):
    """Optionally keep the nearest pose alongside the clearest pose per face set."""
    candidates = {}

    def consider(view):
        x, y = grid.world_to_cell(*view.xy)
        if not (grid.inside(x, y) and safe[y, x] and math.isfinite(reachable[y, x])
                and inspection._pose_clear(grid, view) and inspection.view_visible(grid, view)):
            return
        scores = [face_quality(inspection, view, s, vertical_slope) for s in view.sides]
        # Equal-quality candidates prefer the smaller offset from the box.
        rank = (sum(scores), min(scores), -math.dist(view.camera_xy, view.target))
        key = tuple(sorted(view.sides))
        candidates.setdefault(key, []).append((rank, view, scores))

    faces = set(range(4))
    offsets = [(angle, extra) for angle in (0., -.16, .16) for extra in (0., .15, .30, .45)]
    for view in inspection._corner_views(grid, faces, offsets, shifted=True):
        consider(view)
    for view in inspection._face_views(faces):
        consider(view)

    paths, losses = [], {}
    # Two representatives bound the distance matrix to 16 poses per box.
    options = {}
    for key, group in candidates.items():
        clearest = max(group, key=lambda item: item[0])
        nearest = max(group, key=lambda item: (item[0][2], item[0][:2]))
        options[key] = []
        representatives = (clearest, nearest) if keep_near else (clearest,)
        if clearance is not None:
            # Allow for the controller stopping short of the nominated pose.
            # Prefer room to depart again, then retain a shorter alternative.
            def room(item):
                x, y = grid.world_to_cell(*item[1].xy)
                return min(.15, float(clearance[y, x]))

            def robust(item):
                quality, worst, distance = item[0]
                return quality + 3*room(item), worst, distance

            first = max(group, key=robust)
            distinct = [item for item in group if math.dist(item[1].xy, first[1].xy) >= .18]
            representatives = [first]
            if distinct:
                representatives.append(max(distinct, key=lambda item: robust(item)[0]+.8*item[0][2]))
        for _, view, scores in representatives:
            if id(view) not in losses:
                options[key].append(view)
                losses[id(view)] = sum(1.-q for q in scores)
    for n in (2, 3, 4):
        for keys in combinations(candidates, n):
            if sum(map(len, keys)) == 4 and set().union(*keys) == faces:
                for cover in product(*(options[key] for key in keys)):
                    paths.extend(permutations(cover))
    return paths, losses
