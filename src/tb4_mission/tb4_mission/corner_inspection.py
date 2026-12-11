"""Find right-angle obstacle corners and nearby LiDAR viewpoints."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .frontier import FrontierGoal, known_line_of_sight


NEARBY_CORNER_ROUTE_M = 2.5
MAX_INSPECTION_DISTANCE_M = 1.1


@dataclass(frozen=True)
class CornerGoal(FrontierGoal):
    corner: tuple[float, float]


def right_angle_vertices(occupied, resolution, *, angle_tolerance_deg=20.):
    """Yield an outline vertex and its two neighboring vertices in grid cells."""
    contours, _ = cv2.findContours(occupied.astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    min_edge_cells = .20 / resolution
    max_cos = math.sin(math.radians(angle_tolerance_deg))
    for contour in contours:
        polygon = cv2.approxPolyDP(contour, 1.25, True).reshape(-1, 2)
        if len(polygon) < 3:
            continue
        before = np.roll(polygon, 1, axis=0) - polygon
        after = np.roll(polygon, -1, axis=0) - polygon
        before_lengths = np.linalg.norm(before, axis=1)
        after_lengths = np.linalg.norm(after, axis=1)
        right_angle = np.abs(np.sum(before * after, axis=1)) <= max_cos * before_lengths * after_lengths
        supported = (before_lengths >= min_edge_cells) & (after_lengths >= min_edge_cells)
        for index in np.flatnonzero(right_angle & supported):
            yield polygon[index], polygon[index-1], polygon[(index+1) % len(polygon)]


def right_angle_corners(grid, occupied, inspected):
    """Use observed obstacle outlines, including both indentations and protrusions."""
    corners = []
    for (x, y), _, _ in right_angle_vertices(occupied, grid.resolution):
        point = grid.cell_to_world(int(x), int(y))
        if any(math.dist(point, other) <= .18 for other in inspected):
            continue
        if any(math.dist(point, other) <= max(.10, 1.5 * grid.resolution) for other in corners):
            continue
        corners.append(point)
    return corners


def corner_visible(grid, viewpoint, corner, *, max_distance=MAX_INSPECTION_DISTANCE_M):
    """Check the known-free part of the line of sight to an occupied endpoint."""
    cx, cy = grid.world_to_cell(*corner)
    if not grid.inside(cx, cy) or grid.data[cy * grid.width + cx] < 65:
        return False
    distance = math.dist(viewpoint, corner)
    if not 0 < distance <= max_distance:
        return False
    # Stop outside the occupied endpoint cell so the free-space ray can reach it.
    fraction = min(1., 1.25 * grid.resolution / distance)
    end_x = corner[0] + fraction * (viewpoint[0] - corner[0])
    end_y = corner[1] + fraction * (viewpoint[1] - corner[1])
    return known_line_of_sight(grid, *viewpoint, end_x, end_y)


def corner_viewpoints(grid, corners, eligible, distances, robot, robot_yaw,
                      linear_speed, angular_speed):
    """Pick a reachable view for each corner, preferring a different angle."""
    bearings = np.arange(16) * math.tau / 16
    offsets = [(radius * math.cos(angle), radius * math.sin(angle))
               for radius in (.55, .70, .85) for angle in bearings]
    goals = []
    for corner in corners:
        current_bearing = math.atan2(robot[1] - corner[1], robot[0] - corner[0])
        options = []
        cells = {grid.world_to_cell(corner[0] + dx, corner[1] + dy) for dx, dy in offsets}
        for cx, cy in sorted(cells):
            if not grid.inside(cx, cy) or not eligible[cy, cx]:
                continue
            route = float(distances[cy, cx])
            if not math.isfinite(route):
                continue
            x, y = grid.cell_to_world(cx, cy)
            if not .50 <= math.dist((x, y), corner) <= .90:
                continue
            bearing = math.atan2(y - corner[1], x - corner[0])
            angle_change = abs(math.remainder(bearing - current_bearing, math.tau))
            arrival_bearing = math.atan2(y - robot[1], x - robot[0])
            turn = abs(math.remainder(arrival_bearing - robot_yaw, math.tau))
            seconds = 2.0 + route / linear_speed + turn / angular_speed
            score = (1.0 + angle_change / math.pi) / seconds
            options.append(CornerGoal(x, y, math.atan2(corner[1]-y, corner[0]-x),
                                      route, 0, score, corner))
        for goal in sorted(options, key=lambda option: option.score, reverse=True):
            if corner_visible(grid, (goal.x, goal.y), corner):
                goals.append(goal)
                break
    return tuple(sorted(goals, key=lambda goal: goal.score, reverse=True))
