"""Map-frame support for synthetic chair-leg walls at the room perimeter."""
import math

import cv2
import numpy as np


def _outside(mask):
    padded = np.pad(mask.astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(padded, None, (0, 0), 2)
    return padded[1:-1, 1:-1] == 2


class PerimeterBand:
    # Distance to a measured perimeter wall, independent of robot standoff.
    width_m = 1.20

    def __init__(self, grid):
        self.grid = grid
        cells = np.asarray(grid.data).reshape(grid.height, grid.width)
        occupied = (cells >= 65).astype(np.uint8)
        radius = max(1, round(.05/grid.resolution))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        solid = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, kernel)
        # Narrow posts can interrupt the wall behind them in several places.
        # Group nearby fragments for the length test only. Only original
        # occupied cells can be anchors and the padded length doesn't count.
        pad = max(1, round(.10/grid.resolution))
        grouped = cv2.dilate(occupied, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*pad+1,)*2))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
        long_wall = (np.max(stats[:, 2:4], axis=1)-2*pad)*grid.resolution >= 1.60
        long_wall[0] = False
        # A wall must border exterior unknown space or enclose mapped free
        # space. An isolated obstacle or an interior pocket of unknown cells
        # does not establish a room boundary.
        reach = max(1, math.ceil(.15/grid.resolution))
        def nearby(mask):
            return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                              iterations=reach).astype(bool)

        exterior_unknown = _outside(cells < 0)
        # Include walls touching the map edge even on a tightly cropped map.
        behind = np.pad(exterior_unknown, 1, constant_values=True)
        borders_unknown = nearby(behind)[1:-1, 1:-1]
        exterior_open = _outside(solid == 0)
        enclosed_free = ~exterior_open & (cells >= 0) & (cells <= 25)
        room_edge = borders_unknown | (nearby(exterior_open) & nearby(enclosed_free))
        anchors = occupied.astype(bool) & long_wall[labels] & room_edge
        distance = cv2.distanceTransform((~anchors).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.mask = distance <= self.width_m/grid.resolution
        # Cache separate compact returns once per SLAM grid. Exclude fragments
        # of the perimeter wall itself and components joined to a larger object.
        _, _, stats, centers = cv2.connectedComponentsWithStats(occupied)
        extent = np.linalg.norm(stats[:, 2:4]-1, axis=1)*grid.resolution
        candidates = centers[(extent <= .36) & (stats[:, 4] >= 2)]
        col, row = np.rint(candidates).astype(int).T
        keep = self.mask[row, col] & (distance[row, col]*grid.resolution > .15)
        self.feet = np.column_stack(grid.cell_to_world(*candidates[keep].T))

    def contains(self, points, pose=None):
        """Look up map points, or base_link points at the supplied scan pose."""
        xy = np.asarray(points, dtype=float)
        if pose is not None:
            c, s = math.cos(pose[2]), math.sin(pose[2])
            xy = xy @ np.array([[c, s], [-s, c]]) + pose[:2]
        g = self.grid
        c, s = math.cos(g.origin_yaw), math.sin(g.origin_yaw)
        cells = np.floor((xy - (g.origin_x, g.origin_y)) @ np.array([[c, -s], [s, c]]) / g.resolution).astype(int)
        x, y = cells.T
        inside = (x >= 0) & (x < g.width) & (y >= 0) & (y < g.height)
        result = np.zeros(len(x), dtype=bool)
        result[inside] = self.mask[y[inside], x[inside]]
        return result

    def supported_edges(self, edges, pose=None):
        if not edges:
            return []
        starts, ends = np.array([(edge.start, edge.end) for edge in edges]).transpose(1, 0, 2)
        delta = ends-starts
        count = 1 + max(1, math.ceil(2*np.linalg.norm(delta, axis=1).max()/self.grid.resolution))
        points = starts[:, None] + delta[:, None]*np.linspace(0., 1., count)[None, :, None]
        supported = self.contains(points.reshape(-1, 2), pose).reshape(len(edges), count).all(axis=1)
        return [edge for edge, keep in zip(edges, supported) if keep]
