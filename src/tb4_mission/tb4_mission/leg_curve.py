"""One finite, gently varying aisle-facing line per connected row of chair legs."""
from collections import defaultdict
import math

import cv2
import numpy as np


LEG_PADDING_M = .12
SAMPLE_M = .05
MAX_ROW_SLOPE = .50   # 50 cm lateral change per metre along the row.
SMOOTH_RADIUS_M = .30


def _row_curve(points, edges):
    # Sort the geometry along the row itself, independent of scan bearing or
    # the robot's heading. Choose the normal that points into the observed aisle.
    center = points.mean(axis=0)
    offsets = points-center
    variances, axes = np.linalg.eigh(offsets.T@offsets)
    tangent = axes[:, -1]
    if variances[-1] <= 1.5*variances[0] and np.linalg.norm(center) > 1e-6:
        # A square cluster has no reliable long axis. Use its aisle-facing side.
        tangent = np.array([-center[1], center[0]])/np.linalg.norm(center)
    normal = np.array([-tangent[1], tangent[0]])
    if normal@center > 0.:
        tangent, normal = -tangent, -normal
    along, depth = offsets@tangent, offsets@normal
    count = 1+max(1, math.ceil(np.ptp(along)/SAMPLE_M))
    stations = np.linspace(along.min(), along.max(), count)
    face = np.full(count, -np.inf)
    for i, j in edges:
        if along[j] < along[i]:
            i, j = j, i
        covered = (stations >= along[i]) & (stations <= along[j])
        if along[j]-along[i] > 1e-8:
            face[covered] = np.maximum(face[covered], np.interp(stations[covered], along[[i,j]], depth[[i,j]]))
    # Include tips between sample stations, including links perpendicular to the row.
    step = stations[1]-stations[0]
    np.maximum.at(face, np.rint((along-stations[0])/step).astype(int), depth)

    # Carry a protruding leg gently into neighboring spans. Short recesses
    # between chair feet do not need their own turn.
    reach = np.arange(count)*step*MAX_ROW_SLOPE
    ahead = np.maximum.accumulate(face+reach)-reach
    behind = np.maximum.accumulate((face-reach)[::-1])[::-1]+reach
    profile = np.maximum(ahead, behind)
    radius = min(count-1, max(1, round(SMOOTH_RADIUS_M/step)))
    kernel = np.bartlett(2*radius+3)[1:-1]
    smooth = np.convolve(np.pad(profile, radius, mode='edge'), kernel/kernel.sum(), mode='valid')
    # Restore clearance lost to averaging at a tip. Keep the endpoints finite.
    smooth += np.max(profile-smooth)+LEG_PADDING_M
    curve = center + stations[:, None]*tangent + smooth[:, None]*normal
    return cv2.approxPolyDP(curve.astype(np.float32), .005, False).reshape(-1, 2).astype(float)


def chair_leg_curves(links):
    """Keep disconnected rows separate, even if their camera bearings overlap."""
    neighbors = defaultdict(set)
    for link in links:
        a, b = tuple(link.start), tuple(link.end)
        neighbors[a].add(b)
        neighbors[b].add(a)

    remaining = set(neighbors)
    while remaining:
        root = remaining.pop()
        group, pending = [root], [root]
        while pending:
            new = neighbors[pending.pop()] & remaining
            remaining.difference_update(new)
            pending.extend(new)
            group.extend(new)
        group.sort()
        index = {p: i for i, p in enumerate(group)}
        edges = [(i, index[q]) for i, p in enumerate(group) for q in neighbors[p] if i < index[q]]
        yield _row_curve(np.asarray(group), edges)
