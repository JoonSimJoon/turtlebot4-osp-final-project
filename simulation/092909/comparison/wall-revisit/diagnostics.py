"""Evaluation only. Scan reachable map cells for potential wall views."""
import math

import numpy as np
from scipy.ndimage import label

from score_exposure import Exposure, BUNDLED, camera_calibration
from tb4_mission.fast_frontier import _distance


def view_counts(grid, sites, start):
    # Pad outside and exclude unknown. Subtract the cell half-diagonal, so
    # every edge between adjacent retained centres has clear disk support.
    free = grid.data.reshape(grid.height, grid.width) == 0
    clearance = _distance(free)*grid.resolution-grid.resolution/math.sqrt(2)
    # Four neighbours, no diagonal shortcuts. Only test this connected room.
    groups, _ = label(clearance >= .22+.05)
    component = groups[grid.world_to_cell(*start[:2])[::-1]]
    if component == 0:
        raise ValueError('Start lacks clearance for offline diagnostic')
    y, x = np.nonzero(groups==component)
    xy = np.column_stack(grid.cell_to_world(x,y))
    calibration = camera_calibration(BUNDLED, 640)
    for side, i, j, x, y, normal in sites:
        dx, dy = x-xy[:,0], y-xy[:,1]
        d = np.hypot(dx,dy)
        candidates = (d<=1.88) & (-normal*dx >= .5*d)
        points = xy[candidates]
        angles = np.arctan2(dy[candidates],dx[candidates])
        camera = Exposure(grid, np.column_stack((np.arange(len(points)),points,angles)), calibration)
        hits = camera.times(x,y,0. if normal==1 else math.pi,.22)
        yield dict(side=side, i=i, j=j, x=x, y=y, feasible_centres=len(hits))
