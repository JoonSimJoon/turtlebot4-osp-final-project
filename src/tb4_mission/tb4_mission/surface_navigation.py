"""Camera coverage scoring for the optional surface-view exploration profile."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from .frontier import FrontierGoal
from .mission_logic import exploration_utility


def _angle(value):
    return math.atan2(math.sin(value), math.cos(value))


@dataclass(frozen=True)
class SurfaceHit:
    patch: tuple
    weight: float


@dataclass(frozen=True)
class SurfacePath:
    poses: tuple[tuple[float, float, float], ...]
    kind: str
    cycles: int = 0
    extra_patches: int = 0
    wall: WallSegment | None = None
    wavelength: float = 0.


@dataclass(frozen=True)
class SurfaceRoute:
    goal: FrontierGoal
    path: SurfacePath
    map_area: float
    wall_length: float
    score: float


@dataclass(frozen=True)
class WallSegment:
    x: float
    y: float
    ux: float
    uy: float
    length: float

    def project(self, x, y):
        dx, dy = x-self.x, y-self.y
        return dx*self.ux+dy*self.uy, -dx*self.uy+dy*self.ux


SURFACE_MARGIN_M = .09


def surface_path_clear(grid, poses, robot_radius, *, unknown_radius=None, right_margin=None,
                       departure_margin=None):
    """Check the swept footprint. departure_margin is for straight escape segments only."""
    # Points are spaced by at most 0.08 m along the center line. The two
    # neighboring disks cover the chord between them, with extra tracking room.
    padding = (robot_radius + SURFACE_MARGIN_M) / grid.resolution
    unknown_limit = padding if unknown_radius is None else unknown_radius / grid.resolution
    departure_limit = None if departure_margin is None else (robot_radius + departure_margin) / grid.resolution
    c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)

    def lattice(x, y):
        dx, dy = x-grid.origin_x, y-grid.origin_y
        return (c*dx+s*dy)/grid.resolution, (-s*dx+c*dy)/grid.resolution

    if departure_limit is not None:
        poses = tuple(poses)
        if not poses:
            return False
        sx, sy = lattice(*poses[0][:2])
        ex, ey = lattice(*poses[-1][:2])
        travel_x, travel_y = ex-sx, ey-sy
    inside_margin = False
    for x, y, heading in poses:
        px, py = lattice(x, y)
        inside_margin = False
        if right_margin is not None:
            # Project the entire grid cell onto the lane normal. Clip only
            # cells wholly outside the right edge of the passing footprint.
            nx, ny = -math.sin(heading-grid.origin_yaw), math.cos(heading-grid.origin_yaw)
            limit = -(robot_radius+right_margin)/grid.resolution
            half_cell = .5*(abs(nx)+abs(ny))
        for row in range(math.floor(py-padding), math.floor(py+padding)+1):
            for col in range(math.floor(px-padding), math.floor(px+padding)+1):
                gap = math.hypot(max(col-px, px-col-1, 0.), max(row-py, py-row-1, 0.))
                if gap > padding:
                    continue
                inside = grid.inside(col, row)
                value = grid.data[row*grid.width+col] if inside else -1
                if value > 25 or (value < 0 and gap <= unknown_limit):
                    if (right_margin is not None and
                            (col+.5-px)*nx+(row+.5-py)*ny+half_cell < limit):
                        continue
                    if departure_limit is not None and value > 25:
                        # Only relax a cell already in the starting margin. Moving
                        # away from its nearest point increases clearance all along the segment.
                        dx = sx - min(max(sx, col), col+1)
                        dy = sy - min(max(sy, row), row+1)
                        if departure_limit < math.hypot(dx, dy) <= padding and dx*travel_x + dy*travel_y > 0.:
                            inside_margin = True
                            continue
                    return False
    return not inside_margin  # The final footprint must recover the full padding.


class SurfaceNavigation:
    """Track observed faces in map coordinates and choose a frontier viewing pose."""

    max_range = 1.8
    ray_step = math.radians(5)
    patch_size = 0.25
    max_goals = 8
    ranking_half_steps = 5
    ranking_min_incidence = .7
    wave_wavelength = 1.5
    min_wave_wavelength = 1.2

    def __init__(self):
        self.observed = set()

    def _ray_cells(self, grid, x, y, yaw, distance_limit):
        """Traverse cells up to the range limit without cutting occupied corners."""
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        rx, ry = x - grid.origin_x, y - grid.origin_y
        gx, gy = (c*rx+s*ry)/grid.resolution, (-s*rx+c*ry)/grid.resolution
        cx, cy = math.floor(gx), math.floor(gy)
        dx, dy = math.cos(yaw-grid.origin_yaw), math.sin(yaw-grid.origin_yaw)
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        tx = ((cx + (sx > 0) - gx) / dx) if abs(dx) > 1e-9 else math.inf
        ty = ((cy + (sy > 0) - gy) / dy) if abs(dy) > 1e-9 else math.inf
        ix = abs(1/dx) if abs(dx) > 1e-9 else math.inf
        iy = abs(1/dy) if abs(dy) > 1e-9 else math.inf
        if not grid.inside(cx, cy) or not 0 <= grid.data[cy*grid.width+cx] <= 25:
            return None
        while min(tx, ty)*grid.resolution <= distance_limit:
            if abs(tx-ty) < 1e-9:
                # An exact corner hit does not certify either surface face.
                if not all(grid.inside(a, b) and 0 <= grid.data[b*grid.width+a] <= 25
                           for a, b in ((cx+sx, cy), (cx, cy+sy), (cx+sx, cy+sy))):
                    break
                cx, cy, tx, ty = cx+sx, cy+sy, tx+ix, ty+iy
                continue
            if tx <= ty:
                distance, tx, cx, incidence, nx, ny = tx, tx+ix, cx+sx, abs(dx), -sx, 0
            else:
                distance, ty, cy, incidence, nx, ny = ty, ty+iy, cy+sy, abs(dy), 0, -sy
            if not grid.inside(cx, cy):
                break
            yield cx, cy, distance*grid.resolution, incidence, nx, ny

    def _first_face(self, grid, x, y, yaw, distance_limit):
        """Find the exposed face where a ray first leaves known free space."""
        for cx, cy, distance, incidence, nx, ny in self._ray_cells(grid, x, y, yaw, distance_limit):
            value = grid.data[cy*grid.width+cx]
            if 0 <= value <= 25:
                continue
            if value >= 65:
                return cx, cy, distance, incidence, nx, ny
            break
        return None

    def _ray_face(self, grid, x, y, yaw, *, min_distance=.6, min_incidence=.7):
        """Return a face that also meets the reliable viewing conditions."""
        face = self._first_face(grid, x, y, yaw, self.max_range)
        if face is None:
            return None
        cx, cy, distance, incidence, nx, ny = face
        if distance < min_distance or incidence < min_incidence:
            return None
        fit = 1.0 if 1.2 <= distance <= 1.6 else .65
        return SurfaceHit(self._patch_key(grid, cx, cy, nx, ny), fit*incidence)

    def _patch_key(self, grid, cx, cy, nx, ny):
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        wx, wy = grid.cell_to_world(cx, cy)
        wx += (c*nx-s*ny)*grid.resolution/2
        wy += (s*nx+c*ny)*grid.resolution/2
        return round(wx/self.patch_size), round(wy/self.patch_size), nx, ny

    def observe(self, grid, x, y, yaw):
        """Record surfaces from a received, synchronized camera frame."""
        # Only count the central view. A glancing view near the edge of the
        # preview may miss a small ArUco marker.
        for i in range(-3, 4):
            hit = self._ray_face(grid, x, y, yaw+i*self.ray_step, min_incidence=.5)
            if hit is not None:
                self.observed.add(hit.patch)

    def wave_path(self, grid, x, y, yaw, goal, *, robot_radius, exclusions):
        """Generate a continuous forward wave when it exposes more surface."""
        dx, dy = goal.x-x, goal.y-y
        length = math.hypot(dx, dy)
        if not 1.75 <= length <= 6.0:
            return None
        bearing = math.atan2(dy, dx)
        if abs(_angle(bearing-yaw)) > math.radians(50):
            return None
        ux, uy = dx/length, dy/length
        cycles = self._wave_cycles(length)
        wavelength = length/cycles
        samples = math.ceil(length/.08)
        spacing = length/samples
        stride = max(1, round(.18/spacing))

        def visible(poses):
            patches = set()
            for px, py, heading in poses[::stride]:
                for ray in range(-5, 6, 2):
                    hit = self._ray_face(grid, px, py, heading+ray*self.ray_step, min_incidence=.45)
                    if hit is not None and hit.patch not in self.observed:
                        patches.add(hit.patch)
            return patches

        straight = visible(tuple((x+i*spacing*ux, y+i*spacing*uy, bearing)
                                 for i in range(samples+1)))
        for scale in (1., .65):
            best = None
            for side in (1, -1):
                amplitude = side*scale*min(.34, .62*wavelength/math.tau)
                poses = []
                for i in range(samples+1):
                    distance = i*spacing
                    phase = math.tau*distance/wavelength
                    sine, cosine = math.sin(phase), math.cos(phase)
                    envelope = (1-cosine)/2
                    offset = amplitude*sine*envelope
                    slope = amplitude*math.tau/wavelength*(cosine*envelope+sine*sine/2)
                    poses.append((x+distance*ux-offset*uy, y+distance*uy+offset*ux,
                                  _angle(bearing+math.atan(slope))))
                poses[-1] = (goal.x, goal.y, bearing)
                # Ignore a prior failed region the robot already occupies, but
                # do not steer a wave into any other excluded region.
                if any(math.hypot(px-bx, py-by) <= radius
                       for bx, by, radius in exclusions if math.hypot(x-bx, y-by) > radius
                       for px, py, _ in poses):
                    continue
                if not surface_path_clear(grid, poses, robot_radius):
                    continue
                gain = len(visible(poses) - straight)
                if gain and (best is None or gain > best.extra_patches):
                    best = SurfacePath(tuple(poses), 'wave', cycles, gain, wavelength=wavelength)
            if best is not None:
                return best
        return None

    def _wave_cycles(self, length):
        return min(max(1, round(length/self.wave_wavelength)),
                   math.floor(length/self.min_wave_wavelength + 1e-9))

    def _wall_segments(self, grid, x, y):
        import cv2
        import numpy as np

        col, row = grid.world_to_cell(x, y)
        radius = math.ceil(7./grid.resolution)
        min_col, min_row = max(0, col-radius), max(0, row-radius)
        max_col, max_row = min(grid.width, col+radius+1), min(grid.height, row+radius+1)
        cells = np.asarray(grid.data, dtype=np.int8).reshape(grid.height, grid.width)
        occupied = (cells[min_row:max_row, min_col:max_col] >= 65).astype(np.uint8)
        lines = cv2.HoughLinesP(occupied, 1., math.pi/90,
                               threshold=max(5, round(.65/grid.resolution)),
                               minLineLength=max(3, round(1.45/grid.resolution)),
                               maxLineGap=max(1, round(.18/grid.resolution)))
        if lines is None:
            return []
        segments = []
        for c1, r1, c2, r2 in lines.reshape(-1, 4):
            sx, sy = grid.cell_to_world(c1+min_col, r1+min_row)
            ex, ey = grid.cell_to_world(c2+min_col, r2+min_row)
            length = math.hypot(ex-sx, ey-sy)
            if length >= 1.45:
                segments.append(WallSegment(sx, sy, (ex-sx)/length, (ey-sy)/length, length))
        return sorted(segments, key=lambda wall: wall.length, reverse=True)[:12]

    def _right_wall_routes(self, context, x, y, yaw, walls):
        grid = context.grid
        candidates = {}
        for wall in walls:
            along, gap = wall.project(x, y)
            if gap < 0.:
                # The free side must be left of the directed wall tangent.
                wall = WallSegment(wall.x+wall.ux*wall.length, wall.y+wall.uy*wall.length,
                                   -wall.ux, -wall.uy, wall.length)
                along, gap = wall.length-along, -gap
            if not (-.9 <= along <= wall.length and .31 <= gap <= 2.2):
                continue
            for advance in (1.55, 3.1, 4.65):
                end = min(wall.length-.36, along+advance)
                length = end-along
                if length < .75:
                    continue
                for standoff in (.90, .72):
                    gx = wall.x+wall.ux*end-wall.uy*standoff
                    gy = wall.y+wall.uy*end+wall.ux*standoff
                    cx, cy = grid.world_to_cell(gx, gy)
                    if not grid.inside(cx, cy) or cy*grid.width+cx not in context.reachable:
                        continue
                    heading = math.atan2(wall.uy, wall.ux)
                    key = round(gx/.35), round(gy/.35), round(heading/.3)
                    # Keep forward/connected walls in the shortlist around corners.
                    cost = .6*length + 2.*abs(standoff-gap) + abs(_angle(heading-yaw))
                    if key not in candidates or cost < candidates[key][0]:
                        goal = FrontierGoal(gx, gy, heading, length, 0, 0.)
                        candidates[key] = cost, goal, wall, along, gap, standoff
        for _, goal, wall, along, gap, standoff in sorted(candidates.values(), key=lambda item: item[0])[:14]:
            path = self._right_wall_wave(goal, wall, along, gap, standoff, 1.)
            if path is not None:
                yield goal, path
                if path.cycles:
                    yield goal, self._right_wall_wave(goal, wall, along, gap, standoff, .72)

    def _right_wall_wave(self, goal, wall, along, gap, standoff, scale):
        """Weave toward a wall on the right and advance monotonically along it."""
        length = goal.path_distance
        cycles = self._wave_cycles(length)
        if cycles == 0 or abs(gap-standoff) > .85:
            # Join the observation lane or finish a short tail toward a corner.
            # The next full-length leg can resume the high-frequency weave.
            return self._curve_from_wall(goal, wall, along, gap)
        wavelength = length/cycles
        frequency = math.tau/wavelength
        amplitude = scale*min(.76/frequency, (standoff-.37)/2)
        approach = min(length, max(.42, 2.*abs(gap-standoff)))
        samples = math.ceil(length/.06)
        poses = []
        for i in range(samples+1):
            advance = length*i/samples
            t = min(1., advance/approach)
            blend = t*t*(3-2*t)
            base_offset = gap+(standoff-gap)*blend
            base_slope = (standoff-gap)*6*t*(1-t)/approach
            phase = frequency*advance
            offset = base_offset+amplitude*(math.cos(phase)-1)
            slope = base_slope-amplitude*frequency*math.sin(phase)
            px = wall.x+wall.ux*(along+advance)-wall.uy*offset
            py = wall.y+wall.uy*(along+advance)+wall.ux*offset
            heading = math.atan2(wall.uy+wall.ux*slope, wall.ux-wall.uy*slope)
            poses.append((px, py, heading))
        return SurfacePath(tuple(poses), 'wall', cycles, wall=wall, wavelength=wavelength)

    def _curve_from_wall(self, goal, wall, along, gap):
        x = wall.x+wall.ux*along-wall.uy*gap
        y = wall.y+wall.uy*along+wall.ux*gap
        heading = _angle(goal.yaw-math.radians(42))
        path = self._curve(x, y, replace(goal, yaw=heading), 'wall')
        return replace(path, wall=wall) if path is not None else None

    def _curve(self, x, y, goal, kind):
        """Sample a smooth path whose terminal tangent can look into a wall."""
        dx, dy = goal.x-x, goal.y-y
        length = math.hypot(dx, dy)
        if not .65 <= length <= 6.0:
            return None
        bearing = math.atan2(dy, dx)
        end_yaw = goal.yaw if kind == 'wall' else bearing
        arm = length/3
        p1x, p1y = dx/3, dy/3
        p2x, p2y = dx-arm*math.cos(end_yaw), dy-arm*math.sin(end_yaw)
        # The control-polygon edge lengths bound each sampled chord.
        samples = math.ceil(3*max(arm, math.hypot(p2x-p1x, p2y-p1y))/.08)
        poses = []
        for i in range(samples+1):
            t, u = i/samples, 1-i/samples
            px = 3*u*u*t*p1x+3*u*t*t*p2x+t**3*dx
            py = 3*u*u*t*p1y+3*u*t*t*p2y+t**3*dy
            vx = u*u*p1x+2*u*t*(p2x-p1x)+t*t*(dx-p2x)
            vy = u*u*p1y+2*u*t*(p2y-p1y)+t*t*(dy-p2y)
            heading = math.atan2(vy, vx)
            if poses and abs(_angle(heading-poses[-1][2])) > 2.7*math.dist((x+px, y+py), poses[-1][:2]):
                return None
            poses.append((x+px, y+py, heading))
        return SurfacePath(tuple(poses), kind)

    def _visible_unknown(self, grid, x, y, sensor_range, bin_cells):
        unknown = set()
        for ray in range(24):
            unknown_start = None
            for cx, cy, distance, _, _, _ in self._ray_cells(grid, x, y, ray*math.tau/24, sensor_range):
                value = grid.data[cy*grid.width+cx]
                if value > 25:
                    break
                if value < 0 and unknown_start is None:
                    unknown_start = distance
                if unknown_start is not None and distance-unknown_start > .55:
                    break  # Unknown geometry could occlude the rest of this ray.
                if value < 0:
                    unknown.add((cx//bin_cells, cy//bin_cells))
        return unknown

    def _route_observations(self, grid, path, walls, sensor_range, bin_cells, initial_unknown):
        unknown, surfaces = set(), {}
        poses = path.poses
        camera_spacing = .16 if path.cycles else .42
        last_x, last_y = poses[0][:2]
        lidar_x, lidar_y = last_x, last_y
        for i, (x, y, yaw) in enumerate(poses[1:], start=1):
            final_pose = i == len(poses)-1
            if final_pose or math.hypot(x-last_x, y-last_y) >= camera_spacing:
                last_x, last_y = x, y
                for ray in range(-3, 4):
                    hit = self._ray_face(grid, x, y, yaw+ray*self.ray_step, min_incidence=.5)
                    if hit is not None and hit.patch not in self.observed:
                        surfaces[hit.patch] = max(surfaces.get(hit.patch, 0.), hit.weight*(1.-.08*abs(ray)))
            if final_pose or math.hypot(x-lidar_x, y-lidar_y) >= .42:
                lidar_x, lidar_y = x, y
                unknown.update(self._visible_unknown(grid, x, y, sensor_range, bin_cells))
        wall_length = 0.
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        for (px, py, nx, ny), weight in surfaces.items():
            normal_x, normal_y = c*nx-s*ny, s*nx+c*ny
            for wall in ((path.wall,) if path.wall is not None else walls):
                if path.wall is not None and -wall.uy*normal_x+wall.ux*normal_y < .45:
                    continue
                along, gap = wall.project(px*self.patch_size, py*self.patch_size)
                if -.2 <= along <= wall.length+.2 and abs(gap) <= .19:
                    wall_length += weight*self.patch_size
                    break
        return len(unknown-initial_unknown)*(bin_cells*grid.resolution)**2, wall_length

    def select_route(self, context, goals, x, y, yaw, *, robot_radius, exclusions,
                     linear, angular, sensor_range, failures, failure_radius):
        """Score certified routes by estimated LiDAR and wall visibility per second."""
        if not context.reachable:
            return None
        grid = context.grid
        walls = self._wall_segments(grid, x, y)
        bin_cells = max(1, round(.25/grid.resolution))
        initial_unknown = self._visible_unknown(grid, x, y, sensor_range, bin_cells)
        candidates = list(self._right_wall_routes(context, x, y, yaw, walls))
        for i, goal in enumerate(goals[:6]):
            candidates.append((goal, self._curve(x, y, goal, 'frontier')))
            if i < 2:
                candidates.append((goal, self.wave_path(grid, x, y, yaw, goal,
                                                       robot_radius=robot_radius, exclusions=exclusions)))
        outside_exclusions = [(bx, by, radius) for bx, by, radius in exclusions
                              if math.hypot(x-bx, y-by) > radius]
        best = None
        best_wall = None
        for goal, path in candidates:
            if path is None:
                continue
            poses = path.poses
            if any(math.hypot(px-bx, py-by) <= radius for bx, by, radius in outside_exclusions
                   for px, py, _ in poses):
                continue
            if not surface_path_clear(grid, poses, robot_radius):
                continue
            map_area, wall_length = self._route_observations(
                grid, path, walls, sensor_range, bin_cells, initial_unknown)
            if path.wall is not None and wall_length < .12:
                continue
            gain = map_area + 2.5*wall_length
            if gain == 0.:
                continue
            if not surface_path_clear(grid, [pose for pose in poses if math.dist((x, y), pose[:2]) >= .45],
                                   robot_radius+.12):
                gain *= .68
            distance = sum(math.dist(a[:2], b[:2]) for a, b in zip(poses, poses[1:]))
            turn = abs(_angle(poses[0][2]-yaw)) + .5*sum(
                abs(_angle(b[2]-a[2])) for a, b in zip(poses, poses[1:]))
            score = exploration_utility(gain, distance, turn, goal.x, goal.y,
                                        linear=linear, angular=angular,
                                        failures=failures, failure_radius=failure_radius)
            route = SurfaceRoute(replace(goal, yaw=poses[-1][2], path_distance=distance),
                                 path, map_area, wall_length, score)
            if path.wall is not None:
                if best_wall is None or score > best_wall.score:
                    best_wall = route
            elif best is None or score > best.score:
                best = route
        return best_wall or best

    def select(self, grid, ordered_goals, x, y, yaw, *, baseline, linear, angular,
               failures, failure_radius):
        """Rescore a bounded shortlist without moving its collision-checked XY goals."""
        best_goal, best_gain = ordered_goals[0], 0
        best_score = baseline(best_goal)
        for goal in ordered_goals[:self.max_goals]:
            travel_yaw = math.atan2(goal.y-y, goal.x-x)
            rays = [self._ray_face(grid, goal.x, goal.y, goal.yaw+i*self.ray_step,
                                   min_incidence=self.ranking_min_incidence)
                    for i in range(72)]
            # Twelve possible approach headings, using identical visibility rays.
            for direction in range(0, 72, 6):
                heading = _angle(goal.yaw+direction*self.ray_step)
                surfaces = {}
                for i in range(-self.ranking_half_steps, self.ranking_half_steps+1):
                    hit = rays[(direction+i) % 72]
                    if hit is not None and hit.patch not in self.observed:
                        weight = hit.weight*(1.0-.08*abs(i))
                        surfaces[hit.patch] = max(weight, surfaces.get(hit.patch, 0.0))
                if not surfaces:
                    continue
                map_gain = goal.score*(.5+goal.path_distance)
                view_gain = min(.55*sum(surfaces.values())*self.patch_size, .8*map_gain)
                total_turn = abs(_angle(travel_yaw-yaw))+abs(_angle(heading-travel_yaw))
                value = exploration_utility(map_gain+view_gain, goal.path_distance, total_turn,
                                            goal.x, goal.y, linear=linear, angular=angular,
                                            failures=failures, failure_radius=failure_radius)
                if value > best_score:
                    best_goal, best_gain = replace(goal, yaw=heading), len(surfaces)
                    best_score = value
        return best_goal, best_gain
