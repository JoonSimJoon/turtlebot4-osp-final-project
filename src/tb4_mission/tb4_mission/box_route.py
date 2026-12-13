"""Footprint-checked routes between box viewpoints on the current occupancy grid."""
import heapq
import math
from functools import cached_property

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .fast_frontier import _distance
from .surface_navigation import SurfacePath


class BoxRouteGrid:
    def __init__(self, grid, polygons, scan_points, radius, virtual_points=(), *, departure_recovery=False):
        self.grid = grid
        self.departure_recovery = departure_recovery
        self.required = radius + .09
        self.half_cell = grid.resolution / math.sqrt(2)
        cells = np.asarray(grid.data).reshape(grid.height, grid.width)
        # Bit masks preserve coincident evidence (e.g. a LiDAR return on a mapped box).
        sources = np.where(cells < 0, 1, np.where(cells > 25, 2, 0)).astype(np.uint8)
        box_mask = np.zeros_like(sources)
        for vertices in polygons:
            polygon = np.int32([grid.world_to_cell(*vertex) for vertex in vertices])
            cv2.fillConvexPoly(box_mask, polygon, 4)
        sources |= box_mask
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        for points, flag in ((scan_points, 8), (virtual_points, 16)):
            if len(points):
                local = (np.asarray(points) - [grid.origin_x, grid.origin_y]) @ np.array([[c, -s], [s, c]])
                x, y = np.floor(local / grid.resolution).astype(int).T
                inside = (x >= 0) & (y >= 0) & (x < grid.width) & (y < grid.height)
                sources[y[inside], x[inside]] |= flag
        self.sources = sources
        free = (sources == 0).astype(np.uint8)
        self.free = free
        # Include the outside of the map. Only the first ring of blocked cells
        # can be the closest obstacle to a free point.
        padded = np.pad(free, 1)
        boundary = (cv2.dilate(padded, np.ones((3, 3), np.uint8)) > 0) & (padded == 0)
        rows, cols = np.nonzero(boundary)
        self.boundary_sources = np.pad(sources, 1, constant_values=1)[rows, cols]
        self.obstacles = cKDTree(np.column_stack(grid.cell_to_world(cols-1, rows-1)))

    def _departure_prefix(self, samples, distances, limits):
        """Certify a short exit from the tracking margin after braking.

        Each chord must still clear the circular footprint plus 4 cm, cell
        half-diagonal and sampling uncertainty. Only accept increasing clearance
        until the normal margin is restored, within 20 cm of the measured pose.
        """
        if not self.departure_recovery or distances[0] > limits[0]:
            return 0
        clear = np.flatnonzero(distances > limits)
        if not len(clear) or clear[0] == 0:
            return 0
        end = clear[0]
        if (np.any(distances[:end+1] <= limits[:end+1]-.05)
                or np.any(np.diff(distances[:end+1]) < -1e-7)
                or np.linalg.norm(np.diff(samples[:end+1], axis=0), axis=1).sum() > .20):
            return 0
        return end

    def _clear(self, samples, spacing, extra=0., *, departure=False):
        # Distances to cell centers minus their half-diagonal bound the distance
        # to the occupied squares. Half the sample gap covers the whole segment.
        xy = np.asarray(samples)
        x, y = self.grid.world_to_cell(*xy[0])
        if not self.grid.inside(x, y) or not self.free[y, x]:
            return False
        distances = self.obstacles.query(xy)[0]
        limit = self.required + self.half_cell + spacing/2 + extra
        if departure:
            begin = self._departure_prefix(xy, distances, np.full(len(xy), limit))
            distances = distances[begin:]
        return distances.min() > limit

    def first_block(self, pose, poses):
        """Return the first failed footprint, measured along the remaining centerline."""
        points = np.asarray(poses)[:, :2]
        start = np.asarray(pose[:2])
        distance = float(np.linalg.norm(points[0]-start))
        if distance > .3:
            return dict(source='path_deviation', ahead_m=0., cross_track_m=round(distance, 3))
        # An identical start must occur once. A duplicate would get a zero
        # chord allowance, hiding the actual first chord from _departure_prefix.
        connector = np.linspace(start, points[0], math.ceil(distance/.025)+1)
        samples = np.vstack((connector[:-1], points))
        steps = np.linalg.norm(np.diff(samples, axis=0), axis=1)
        distances, indices = self.obstacles.query(samples)
        # Each sample certifies half of the adjoining chords.
        radius = self.required+self.half_cell+np.maximum(np.r_[0., steps], np.r_[steps, 0.])/2
        cx, cy = self.grid.world_to_cell(*start)
        outside = not self.grid.inside(cx, cy)
        if outside or self.sources[cy, cx]:
            i, flags, obstacle = 0, 1 if outside else self.sources[cy, cx], start
        else:
            begin = self._departure_prefix(samples, distances, radius)
            blocked = np.flatnonzero(distances[begin:] <= radius[begin:])+begin
            if not len(blocked):
                return None
            i = blocked[0]
            flags = self.boundary_sources[indices[i]]
            obstacle = self.obstacles.data[indices[i]]
        names = ('unknown_map', 'occupied_map', 'box', 'lidar_return', 'virtual_boundary')
        return dict(source='+'.join(name for bit, name in enumerate(names) if flags & (1 << bit)),
                    ahead_m=float(steps[:i].sum()), obstacle_xy=obstacle.round(3).tolist(),
                    route_xy=samples[i].round(3).tolist())

    def path_clear_from(self, pose, poses):
        return self.first_block(pose, poses) is None

    def rejoin(self, pose, route):
        """Trim the already-travelled prefix and validate a short connector."""
        xy = np.asarray(route.poses)[:, :2]
        start = np.asarray(pose[:2])
        nearest = int(np.argmin(np.linalg.norm(xy-start, axis=1)))
        suffix = route.poses[nearest:]
        block = self.first_block(pose, suffix)
        if block is not None:
            return None, block
        delta = xy[nearest]-start
        length = np.linalg.norm(delta)
        samples = np.linspace(start, xy[nearest], max(1, math.ceil(length/.025))+1)
        heading = math.atan2(delta[1], delta[0])
        prefix = tuple((float(x), float(y), heading) for x,y in samples[:-1]) if length > 1.e-6 else ()
        return SurfacePath(prefix+suffix, route.kind), None

    def _chain(self, start, goal, gap):
        res = self.grid.resolution
        sx, sy = start
        gx, gy = goal
        if not (self.grid.inside(sx, sy) and self.grid.inside(gx, gy)
                and min(gap[sy, sx], gap[gy, gx]) > self.required):
            return []
        costs = {start: 0.}
        previous = {start: None}
        queue = [(0., 0., start)]
        while queue:
            _, cost, cell = heapq.heappop(queue)
            if cost != costs[cell]:
                continue
            if cell == goal:
                chain = []
                while cell is not None:
                    chain.append(np.array(self.grid.cell_to_world(*cell)))
                    cell = previous[cell]
                return chain[::-1]
            x, y = cell
            for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                u, v = x+dx, y+dy
                if not self.grid.inside(u, v):
                    continue
                step = res*math.hypot(dx, dy)
                room = min(gap[y, x], gap[v, u])
                if (room-step/2 <= self.required or
                        (dx and dy and min(gap[y, u], gap[v, x]) <= self.required)):
                    continue
                candidate = cost + step*(1 + 5*max(0., self.required+.17-room))
                if candidate < costs.get((u, v), math.inf):
                    costs[u, v] = candidate
                    previous[u, v] = cell
                    heapq.heappush(queue, (candidate+res*math.hypot(gx-u, gy-v), candidate, (u, v)))
        return []

    @cached_property
    def gap(self):
        return _distance(self.free)*self.grid.resolution - self.half_cell

    def start_cell(self, xy):
        """Connect the measured pose to the inflated grid, including near a cell edge."""
        x, y = self.grid.world_to_cell(*xy)
        if not self.grid.inside(x, y) or not self.free[y, x]:
            return None
        threshold = self.required + self.grid.resolution/2
        if self.gap[y, x] > threshold and self._clear([xy], 0.):
            return x, y
        neighbors = [(cx, cy) for cy in range(y-2, y+3) for cx in range(x-2, x+3)
                     if self.grid.inside(cx, cy) and self.gap[cy, cx] > threshold]
        for cell in sorted(neighbors, key=lambda c: math.dist(xy, self.grid.cell_to_world(*c))):
            center = self.grid.cell_to_world(*cell)
            length = math.dist(xy, center)
            count = max(1, math.ceil(length/.025))
            if self._clear(np.linspace(xy, center, count+1), length/count, departure=True):
                return cell
        return None

    def plan(self, start, goals):
        gap = self.gap
        legs = []
        a = np.asarray(start[:2])
        for x, y, goal_yaw in goals:
            b = np.array([x, y])
            start_cell = self.start_cell(a)
            if start_cell is None:
                return []
            chain = self._chain(start_cell, self.grid.world_to_cell(*b), gap)
            if not chain:
                return []
            chain = [a, *chain, b]
            poses = []
            i = 0
            while i < len(chain)-1:
                # Prefer longer straight sections with an extra 6 cm when available.
                last = 1 if i == 0 and not self._clear([a], 0.) else len(chain)-1
                for j in range(last, i, -1):
                    delta = chain[j]-chain[i]
                    length = np.linalg.norm(delta)
                    count = max(1, math.ceil(length/.025))
                    samples = np.linspace(chain[i], chain[j], count+1)
                    extra = .06 if j > i+1 else 0.
                    if self._clear(samples, length/count, extra, departure=(i == 0 and j == 1)):
                        break
                else:
                    return []
                heading = math.atan2(delta[1], delta[0])
                poses.extend((float(px), float(py), heading) for px, py in samples[:-1] if length > 1.e-6)
                i = j
            poses.append((x, y, goal_yaw))
            legs.append(SurfacePath(tuple(poses), 'box'))
            a = b
        return legs
