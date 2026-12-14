"""Estimate travel between inspection poses from the lap-closing SLAM snapshot."""
import math

import cv2
import numpy as np
from scipy.sparse.csgraph import dijkstra

from .fast_frontier import _travel_graph
from .launch_config import smoothing_limits


_LIMITS = smoothing_limits(.23, .60)


def ramp_seconds(distance, axis):
    """Rest-to-rest time with triangular or trapezoidal speed profile."""
    if distance <= 1.e-8:
        return 0.
    ramp = 1/_LIMITS['max_accel'][axis] - 1/_LIMITS['max_decel'][axis]
    peak = min(_LIMITS['max_velocity'][axis], math.sqrt(2*distance/ramp))
    return distance/peak + peak*ramp/2


def _time(line, yaw, goal_yaw):
    elapsed = 0.
    for a, b in zip(line, line[1:]):
        heading = math.atan2(b[1]-a[1], b[0]-a[0])
        elapsed += ramp_seconds(abs(math.remainder(heading-yaw, math.tau)), 2)
        elapsed += ramp_seconds(math.dist(a, b), 0)
        yaw = heading
    return elapsed + ramp_seconds(abs(math.remainder(goal_yaw-yaw, math.tau)), 2)


def motion_matrix(grid, safe, clearance, poses, cells):
    """Use the A* clearance preference and count turns around intervening obstacles.

    The simplified polyline is only for timing. Actual paths must still pass
    BoxRouteGrid.plan and first_block against fresh SLAM, TF and scan data.
    """
    ids, graph = _travel_graph(safe, grid.resolution, 5*np.maximum(0., .17-clearance))
    rows, cols = np.nonzero(safe)
    centres = np.column_stack(grid.cell_to_world(cols, rows))
    nodes = [int(ids[cell]) for cell in cells]
    times = np.full((len(poses), len(poses)), math.inf)
    # Bound memory to one predecessor tree. Reverse legs have different yaw costs.
    for i, start in enumerate(nodes[:-1]):
        if start < 0:
            continue
        _, pred = dijkstra(graph, indices=start, return_predecessors=True)
        for j in range(i+1, len(nodes)):
            node = nodes[j]
            chain = []
            while node >= 0 and node != start:
                chain.append(node)
                node = int(pred[node])
            if node < 0:
                continue
            a, b = poses[i], poses[j]
            points = np.vstack((a[:2], centres[chain[:0:-1]], b[:2])).astype(np.float32)
            # Suppress raster stair steps, retaining obstacle-scale bends.
            line = cv2.approxPolyDP(points, 1.6*grid.resolution, False).reshape(-1, 2).tolist()
            times[i, j] = _time(line, a[2], b[2])
            times[j, i] = _time(line[::-1], b[2], a[2])
    np.fill_diagonal(times, 0.)
    return times
