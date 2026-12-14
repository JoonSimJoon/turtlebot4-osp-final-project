"""Straight aisle-facing boundaries for connected rows of chair legs."""
from collections import defaultdict

import numpy as np


LEG_PADDING_M = .12
TIP_BAND_M = .12  # Maximum depth of the candidate tip line behind the outermost foot.


def _row_front(points):
    center = points.mean(axis=0)
    offsets = points-center
    variances, axes = np.linalg.eigh(offsets.T@offsets)
    tangent = axes[:, -1]
    if variances[-1] <= 1.5*variances[0] and np.linalg.norm(center) > 1e-6:
        # Compact clusters have no dominant row direction. Start with their aisle face.
        tangent = np.array([-center[1], center[0]])/np.linalg.norm(center)
    normal = np.array([-tangent[1], tangent[0]])
    if normal@center > 0.:
        tangent, normal = -tangent, -normal
    along, depth = offsets@tangent, offsets@normal

    # Estimate the direction from two well-separated exposed feet. A lone tip
    # sets the clearance but should not turn the whole guide towards a recess.
    third = np.ptp(along)/3
    first = np.flatnonzero(along <= along.min()+third)
    last = np.flatnonzero(along >= along.max()-third)
    a, b = first[np.argmax(depth[first])], last[np.argmax(depth[last])]
    baseline = points[b]-points[a]
    tip_tangent = baseline / np.linalg.norm(baseline)
    tip_normal = np.array([-tip_tangent[1], tip_tangent[0]])
    overhang = ((points-points[a])@tip_normal).max()
    if tip_normal@center <= 0. and tip_tangent@tangent >= np.cos(np.deg2rad(30.)) and overhang <= TIP_BAND_M:
        tangent, normal = tip_tangent, tip_normal
        along, depth = offsets@tangent, offsets@normal

    # This support line leaves every measured foot on the wall side. End it
    # at the measured row limits so the next doorway remains open.
    face = center + (depth.max()+LEG_PADDING_M)*normal
    return np.array([face+along.min()*tangent, face+along.max()*tangent])


def chair_leg_curves(links):
    """Yield one pair of guide endpoints per connected component of measured links."""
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
        yield _row_front(np.asarray(sorted(group)))
