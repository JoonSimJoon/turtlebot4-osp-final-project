"""Inspect the four outward-facing sides of isolated, corner-supported obstacles."""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .box_boundary import combined_boundary, exclude_leg_wall_boxes
from .box_route import BoxRouteGrid
from .fast_frontier import _distance, _distances
from .frontier import FrontierGoal, known_line_of_sight
from .right_wall import LEG_MAX_WIDTH_M, WallSettings
from .surface_navigation import surface_path_clear


BOX_APPROACH_DISTANCE_M = 2.0


@dataclass
class Box:
    vertices: np.ndarray
    faces: list = field(default_factory=lambda: ['pending']*4)
    marker_ids: set = field(default_factory=set)
    corner_indices: set = field(default_factory=set)

    blockers: np.ndarray = field(default_factory=lambda: np.empty((0, 2)), repr=False)
    selected_corners: list = field(default_factory=list)

    marker_positions: dict = field(default_factory=dict)
    closest_approach_m: float | None = None
    approach_pose: tuple | None = None
    approach_marker_distance_m: float | None = None
    # Three contiguous thirds per face, credited from actual camera frames.
    viewed_sections: list = field(default_factory=lambda: [0]*4)

    require_four_faces: bool = False
    look_attempted: bool = False
    observed_from: list = field(default_factory=list)
    multi_corner_support: bool = False
    mapped_wall_distance: float | None = None

    @property
    def stop_for_marker(self):
        return bool(self.marker_ids) and not self.require_four_faces

    @property
    def approached(self):
        return self.approach_pose is not None

    def record_position(self, xy):
        distance = self.surface_distance(xy)
        if self.closest_approach_m is None or distance < self.closest_approach_m:
            self.closest_approach_m = distance
        if self.marker_ids and not self.approached and distance <= BOX_APPROACH_DISTANCE_M:
            marker_distance = min((math.dist(xy, p) for p in self.marker_positions.values()), default=None)
            if marker_distance is None or marker_distance <= BOX_APPROACH_DISTANCE_M:
                self.approach_pose = tuple(xy)
                self.approach_marker_distance_m = marker_distance
        return self.approached

    def same_object(self, other):
        return (bool(self.corner_indices & other.corner_indices) or
                math.dist(self.vertices.mean(axis=0), other.vertices.mean(axis=0)) < .20)

    def beside_wall(self, pose, wall, max_distance):
        """Project the center onto the measured wall tangent and inward normal."""
        heading = pose[2]+wall.heading
        dx, dy = self.vertices.mean(axis=0)-pose[:2]
        along = dx*math.cos(heading)+dy*math.sin(heading)
        wall_distance = wall.distance-dx*math.sin(heading)+dy*math.cos(heading)
        tolerance = .08
        if self.multi_corner_support:
            # A wall sample abreast of the footprint can miss the centre
            # between scans. Keep the same inward and range constraints.
            tangent = np.array([math.cos(heading), math.sin(heading)])
            tolerance += float(np.ptp(self.vertices @ tangent))/2
        if abs(along) <= tolerance and 0. < wall_distance <= max_distance:
            return float(wall_distance)
        return None

    def inspection_distance(self, samples, max_distance, *, wall_fallback=False):
        gaps = (self.beside_wall(pose, wall, max_distance) for pose, wall in samples)
        gap = min((d for d in gaps if d is not None), default=None)
        if (gap is None and wall_fallback and self.multi_corner_support
                and self.mapped_wall_distance is not None and 0. < self.mapped_wall_distance <= max_distance):
            return self.mapped_wall_distance, True
        return gap, False

    def face(self, index):
        a, b = self.vertices[index], self.vertices[(index+1) % 4]
        midpoint = (a+b)*.5
        normal = midpoint-self.vertices.mean(axis=0)
        return midpoint, normal/np.linalg.norm(normal)

    def surface_distance(self, xy):
        a = self.vertices
        edge = np.roll(a, -1, axis=0)-a
        fraction = np.clip(np.sum((xy-a)*edge, axis=1)/np.sum(edge*edge, axis=1), 0., 1.)
        return float(np.min(np.linalg.norm(a+edge*fraction[:, None]-xy, axis=1)))


def supported_edges(vertices, points, resolution):
    """Measure the longest continuous occupied run on each fitted side, in metres."""
    spans = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        length = np.linalg.norm(b-a)
        axis = (b-a)/length
        along = (points-a) @ axis
        across = (points-a) @ np.array([-axis[1], axis[0]])
        hits = np.sort(along[(along >= 0.) & (along <= length) & (abs(across) <= 1.6*resolution)])
        # Allow one missing scan cell. Do not bridge a row of isolated feet.
        runs = np.split(hits, np.flatnonzero(np.diff(hits) > 2.5*resolution)+1)
        spans.append(max((float(np.ptp(run)) for run in runs if len(run) >= 3), default=0.))
    return spans


def check_box_evidence(box, points, corners, resolution, *, retry_centers=False):
    """Require adjacent sides longer than leg-sized returns and repeated LiDAR evidence."""
    spans = supported_edges(box.vertices, points, resolution)
    threshold = LEG_MAX_WIDTH_M + resolution
    adjacent = max(min(spans[i-1], span) for i, span in enumerate(spans))
    records = [corners[i] for i in box.corner_indices]
    scans = sum(c.get('lidar_observations', 0) for c in records)
    hits = [(c['x'], c['y']) for c in records if c.get('lidar_observations', 0) >= 2]
    separated = any(math.dist(a, b) > threshold for i, a in enumerate(hits) for b in hits[:i])
    if retry_centers and separated and adjacent <= threshold:
        # minAreaRect is padded by half a cell per side for collision checks.
        # Retry on cell centres only with independent corners and four long
        # continuous edges. Never shrink the footprint used for navigation.
        v = box.vertices
        edges = np.roll(v, -1, axis=0)-v
        axes = edges/np.linalg.norm(edges, axis=1)[:, None]
        inset = v + .5*resolution*(axes-np.roll(axes, 1, axis=0))
        inner = supported_edges(inset, points, resolution)
        for record in records:
            record['center_edge_spans_m'] = [round(s, 3) for s in inner]
        if min(inner) > threshold:
            adjacent = min(inner)
    reason = ('short_adjacent_edges' if adjacent <= threshold else
              'single_lidar_hit' if scans < 2 else None)
    box.multi_corner_support = reason is None and separated
    for record in records:
        record['edge_spans_m'] = [round(s, 3) for s in spans]
        record['multi_corner_support'] = box.multi_corner_support
        if reason:
            record['inspection_filter'] = reason
    return reason is None


def find_boxes(grid, corners, wall_gap, *, leg_gap=WallSettings.leg_gap_m, observed_leg_wall=(),
               perimeter=None, corroborate_small=False, box_evidence=False, retry_centers=False):
    """Group LiDAR corners by occupied component, excluding walls and their vicinity."""
    occupied = (np.asarray(grid.data).reshape(grid.height, grid.width) >= 65).astype(np.uint8)
    # Close small scan gaps before testing connectivity to the room boundary.
    radius = max(1, round(.05/grid.resolution))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    mask = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    wall_labels = np.maximum(stats[:, 2], stats[:, 3])*grid.resolution >= 1.6
    wall_labels[0] = False
    walls = wall_labels[labels]
    clearance = cv2.distanceTransform((~walls).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)*grid.resolution
    assigned = {}
    search = math.ceil(.18/grid.resolution)
    for i, corner in enumerate(corners):
        if not corner.get('box_candidate'):
            continue
        corner['inspection_filter'] = 'no_compact_component'
        col, row = grid.world_to_cell(corner['x'], corner['y'])
        if not grid.inside(col, row):
            continue
        x0, y0 = max(0, col-search), max(0, row-search)
        yy, xx = np.nonzero(occupied[y0:row+search+1, x0:col+search+1])
        if len(xx):
            xx, yy = xx+x0, yy+y0
            ds = (xx-col)**2+(yy-row)**2
            j = int(ds.argmin())
            if labels[yy[j], xx[j]] and math.sqrt(ds[j])*grid.resolution <= .18:
                assigned.setdefault(labels[yy[j], xx[j]], []).append(i)
    boxes = []
    for component, indices in assigned.items():
        yy, xx = np.nonzero(labels == component)
        if wall_labels[component] or clearance[yy, xx].min() < wall_gap:
            for i in indices:
                corners[i]['inspection_filter'] = 'near_wall'
            continue
        samples = np.column_stack((xx, yy)).astype(np.float32)
        center, size, angle = cv2.minAreaRect(samples)
        if min(size)*grid.resolution < .15 or max(size)*grid.resolution > 1.6:
            continue
        # A single transient convex corner on a chair-foot-sized return can
        # satisfy the rectangle fit. Look for another LiDAR scan or corner.
        if (corroborate_small and min(size)*grid.resolution <= LEG_MAX_WIDTH_M+grid.resolution
                and max(size)*grid.resolution <= LEG_MAX_WIDTH_M+2*grid.resolution
                and sum(corners[i].get('lidar_observations', 0) for i in indices) < 2):
            for i in indices:
                corners[i]['inspection_filter'] = 'uncorroborated_small_return'
            continue
        vertices = cv2.boxPoints((center, (size[0]+1., size[1]+1.), angle))
        box = Box(np.array([grid.cell_to_world(float(x), float(y)) for x, y in vertices]))
        box.corner_indices.update(indices)
        if box_evidence:
            # Only original occupied cells of this component count, never
            # the synthetic cells filled by the morphology operation above.
            raw = occupied[yy, xx].astype(bool)
            points = np.column_stack(grid.cell_to_world(xx[raw], yy[raw]))
            if not check_box_evidence(box, points, corners, grid.resolution, retry_centers=retry_centers):
                continue
            # Reuse the distance transform of long SLAM components. The
            # virtual leg guides are not physical walls in this measurement.
            col, row = grid.world_to_cell(*box.vertices.mean(axis=0))
            if box.multi_corner_support and grid.inside(col, row) and walls.any():
                box.mapped_wall_distance = float(clearance[row, col])
        boxes.append(box)
        for i in indices:
            corners[i]['inspection_filter'] = 'isolated_box'
    return exclude_leg_wall_boxes(grid, boxes, corners, wall_gap, leg_gap, observed_leg_wall, perimeter=perimeter)


def match_box_markers(boxes, targets, *, grid=None, clearance=None, scan_points=()):
    for marker_id, xy in targets.items():
        if any(marker_id in box.marker_ids for box in boxes):
            continue
        distances = sorted((box.surface_distance(xy), i) for i, box in enumerate(boxes))
        if not distances or distances[0][0] > .22:
            continue
        if len(distances) > 1 and distances[1][0]-distances[0][0] < .08:
            continue
        box = boxes[distances[0][1]]
        # A marker may already have been reported while still on the room wall.
        if grid is not None and (len(scan_points) or not len(box.blockers)):
            observed = combined_boundary(grid, box.vertices, clearance, scan_points)
            if observed is not None:
                _, box.blockers = observed
        if len(box.blockers) and np.linalg.norm(box.blockers-xy, axis=1).min() <= distances[0][0]+.06:
            continue
        box.marker_ids.add(marker_id)
        box.marker_positions[marker_id] = tuple(xy)
        if box.stop_for_marker:
            box.faces = ['skipped_marker' if f in ('pending', 'navigating', 'observing') else f for f in box.faces]


@dataclass
class BoxVisit:
    box: Box
    departure: tuple
    wall_distance: float
    phase: str = 'inspecting'
    departure_plan: list = field(default_factory=list)
    unplanned_faces: tuple = ()
    suggested_views: tuple = ()

    def report(self, index):
        return dict(id=index, center=self.box.vertices.mean(axis=0).tolist(),
                    vertices=self.box.vertices.tolist(), faces=self.box.faces.copy(), viewed_sections=self.box.viewed_sections.copy(),
                    marker_ids=sorted(self.box.marker_ids), departure=list(self.departure),
                    corner_numbers=sorted(i+1 for i in self.box.corner_indices),
                    departure_plan=self.departure_plan, unplanned_faces=self.unplanned_faces,
                    closest_approach_m=self.box.closest_approach_m, within_2m=self.box.approached,
                    approach_xy=self.box.approach_pose, marker_distance_m=self.box.approach_marker_distance_m,
                    inspection_result=('marker_confirmed' if self.box.stop_for_marker and self.box.approached else
                                       'marker_approach_pending' if self.box.stop_for_marker else
                                       'four_faces_viewed' if all(s == 'viewed' for s in self.box.faces) else
                                       'deferred' if self.phase == 'deferred' else 'incomplete'), wall_distance_m=self.wall_distance,
                    selected_corners=[i+1 for i in self.box.selected_corners], phase=self.phase)


@dataclass
class BoxView:
    corner: int | None
    sides: tuple
    target: np.ndarray
    xy: np.ndarray
    yaw: float
    camera_xy: np.ndarray
    path_distance: float = math.inf
    section: int | None = None
    look_sec: float | None = None

    @property
    def location(self):
        return (*self.camera_xy.round(3), round(self.yaw, 2), self.section)


def projected_scan(pose, points, leg_boundary):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    rotation = np.array([[c, s], [-s, c]])
    live = (np.empty((0, 2)) if points is None else
            np.asarray(points).reshape(-1, 2) @ rotation + pose[:2])
    routes = live
    if leg_boundary:
        links = [np.linspace(edge.start, edge.end, 1+max(1, math.ceil(math.dist(edge.start, edge.end)/.025)))
                 for edge in leg_boundary]
        routes = np.vstack((live, np.vstack(links) @ rotation + pose[:2]))
    return live, routes


class BoxInspection:
    """Visit reachable viewpoints until the marker or all four faces are verified."""

    def __init__(self, box, angles, mount, radius):
        self.box = box
        self.fov = min(angles), max(angles)
        self.mount = mount
        self.radius = radius
        self.phase = 'entry'
        self.view = None
        self.interrupted_view = None
        self.plan = []
        self.missing_faces = ()
        self.plan_failure = None
        self.suggested_views = ()
        self.used = set()
        self.approach_attempts = []
        self.live_points = np.empty((0, 2))
        self.route_points = self.live_points
        self.arrived = None
        self.started_view = None
        self.frames = {}
        self.no_view_since = None
        self.stationary_attempt = None
        self.best_view_error = math.inf
        self.view_progress_time = None

    def update_scan(self, pose, points, leg_boundary=()):
        self.live_points, self.route_points = projected_scan(pose, points, leg_boundary)

    def _in_frame(self, camera, yaw, points):
        for dx, dy in points-camera:
            angle = math.remainder(math.atan2(dy, dx)-yaw, math.tau)
            if not self.fov[0] <= angle <= self.fov[1] or math.hypot(dx, dy) > 1.8:
                return False
        return True

    def _view_at(self, corner, sides, target, camera):
        delta = target-camera
        optical = math.atan2(delta[1], delta[0])
        yaw = math.remainder(optical-self.mount[2], math.tau)
        c, s = math.cos(yaw), math.sin(yaw)
        xy = camera-np.array([[c, -s], [s, c]]) @ self.mount[:2]
        return BoxView(corner, sides, target, xy, yaw, camera)

    def _candidate(self, corner, angle=0., extra_distance=0., *, min_distance=.65):
        v = self.box.vertices
        tip = v[corner]
        adjacent = v[[(corner-1) % 4, (corner+1) % 4]]
        edges = tip-adjacent
        outward = (edges/np.linalg.norm(edges, axis=1)[:, None]).sum(axis=0)
        outward /= np.linalg.norm(outward)
        sideward = np.array([-outward[1], outward[0]])
        direction = math.cos(angle)*outward+math.sin(angle)*sideward
        for distance in np.arange(max(min_distance, self.radius+.12), 1.8-extra_distance, .05):
            camera = tip+distance*direction
            optical = math.atan2(-direction[1], -direction[0])
            if self._in_frame(camera, optical, adjacent):
                return self._view_at(corner, ((corner-1) % 4, corner), tip, camera+extra_distance*direction)
        return None

    def _corner_views(self, grid, remaining, offsets, *, shifted=False, min_distance=.65):
        for corner in range(4):
            if not remaining.intersection(((corner-1) % 4, corner)):
                continue
            if not shifted and self._corner_blocked(grid, corner):
                continue
            for angle, extra_distance in offsets:
                view = self._candidate(corner, angle, extra_distance, min_distance=min_distance)
                if view is not None:
                    yield view

    def _face_views(self, remaining):
        for side in sorted(remaining):
            target, normal = self.box.face(side)
            tangent = np.array([-normal[1], normal[0]])
            for distance in (.75, 1.10, 1.40, 1.60):
                for offset in (0., -.30, .30):
                    camera = target+distance*normal+offset*tangent
                    yield self._view_at(None, (side,), target, camera)

    def _section_views(self, remaining):
        for side in sorted(remaining):
            a, b = self.box.vertices[[side, (side+1) % 4]]
            _, normal = self.box.face(side)
            tangent = (b-a)/np.linalg.norm(b-a)
            for section in range(3):
                if self.box.viewed_sections[side] & (1 << section):
                    continue
                target = a+(section+.5)*(b-a)/3
                for distance in (.70, 1., 1.35, 1.60):
                    for degrees in (0, -20, 20, -40, 40, -60, 60):
                        angle = math.radians(degrees)
                        camera = target+distance*(math.cos(angle)*normal+math.sin(angle)*tangent)
                        view = self._view_at(None, (side,), target, camera)
                        view.section = section
                        yield view

    def _visible(self, grid, camera, optical, side, section=None, *, paper_half=None):
        vertices = self.box.vertices
        a, b = vertices[side], vertices[(side+1) % 4]
        mid, normal = self.box.face(side)
        if paper_half is not None:
            width = math.dist(a, b)
            if width < 2*paper_half:
                return False
            offset = (b-a)*(paper_half/width)
            a, b = mid-offset, mid+offset
        elif section is not None:
            edge = (b-a)/3
            a, b = a+section*edge, a+(section+1)*edge
        if (camera-mid) @ normal <= 0. or not self._in_frame(camera, optical, np.array([a,b])):
            return False
        # End rays immediately outside the mapped face so its occupied cells
        # cannot occlude themselves. Include edge and interior samples.
        front = self.live_points[(self.live_points-mid) @ normal > grid.resolution]
        for point in np.linspace(a, b, max(3, math.ceil(math.dist(a,b)/grid.resolution)+1)):
            end = point+normal*(.75*grid.resolution)
            if not known_line_of_sight(grid, *camera, *end):
                return False
            ray = point-camera
            t = ((front-camera) @ ray)/max(ray @ ray, 1e-8)
            if np.any((t > 0.) & (t < 1.) &
                      (np.linalg.norm(front-camera-t[:, None]*ray, axis=1) <= .71*grid.resolution)):
                return False
        return True

    def _corner_blocked(self, grid, corner):
        tip = self.box.vertices[corner]
        clearance = self.radius+.09
        col, row = grid.world_to_cell(*tip)
        span = math.ceil(clearance/grid.resolution)+1
        returns = list(self.live_points[np.linalg.norm(self.live_points-tip, axis=1) <= clearance])
        for y in range(row-span, row+span+1):
            for x in range(col-span, col+span+1):
                if grid.inside(x,y) and 0 <= grid.data[y*grid.width+x] <= 25:
                    continue
                point = grid.cell_to_world(x,y)
                if math.dist(point, tip) <= clearance:
                    returns.append(point)
        # Ignore the rasterized box itself, including half a cell at its edge.
        polygon = self.box.vertices.astype(np.float32)
        return any(cv2.pointPolygonTest(polygon, tuple(map(float,p)), True) < -.71*grid.resolution
                   for p in returns)

    def _travel_costs(self, grid, xy):
        # Include live returns in the same padded grid as unknown and occupied
        # cells. A clear camera pose alone says nothing about the route to it.
        cells = np.asarray(grid.data).reshape(grid.height, grid.width)
        free = ((cells >= 0) & (cells <= 25)).astype(np.uint8)
        # Sparse returns on a box must not create a shortcut through its interior.
        vertices = np.array([grid.world_to_cell(*p) for p in self.box.vertices], dtype=np.int32)
        cv2.fillConvexPoly(free, vertices, 0)
        if len(self.live_points):
            c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
            offsets = self.live_points-np.array([grid.origin_x, grid.origin_y])
            cols, rows = np.floor(offsets@np.array([[c, -s], [s, c]])/grid.resolution).astype(int).T
            inside = (cols >= 0) & (rows >= 0) & (cols < grid.width) & (rows < grid.height)
            free[rows[inside], cols[inside]] = False
        safe = _distance(free)*grid.resolution > self.radius+.09+math.sqrt(.5)*grid.resolution
        x, y = grid.world_to_cell(*xy)
        if not grid.inside(x, y) or not safe[y, x]:
            return safe, None
        return safe, _distances(safe, (y, x), grid.resolution)

    def marker_goal(self, grid, xy):
        """Choose a reachable point inside the grading radius, facing along travel."""
        if self.box.record_position(xy):
            self.end_patrol()
            return None
        self.arrived = None
        if len(self.approach_attempts) >= 3:
            return None
        _, costs = self._travel_costs(grid, xy)
        if costs is None:
            return None
        rows, cols = np.nonzero(np.isfinite(costs))
        x, y = grid.cell_to_world(cols, rows)
        # The fitted box is a rectangle. Project onto its two unit axes to
        # measure point-to-surface distance for every reachable free cell.
        v = self.box.vertices
        axes = np.array([v[1]-v[0], v[3]-v[0]])
        lengths = np.linalg.norm(axes, axis=1)
        offsets = np.column_stack((x, y))-v.mean(axis=0)
        outside = np.maximum(np.abs(offsets @ (axes/lengths[:, None]).T)-lengths/2, 0.)
        distances = np.linalg.norm(outside, axis=1)
        if self.box.marker_positions:
            marker_distances = np.minimum.reduce([np.hypot(x-mx, y-my)
                                                  for mx, my in self.box.marker_positions.values()])
            distances = np.maximum(distances, marker_distances)
        eligible = distances <= BOX_APPROACH_DISTANCE_M
        for previous in self.approach_attempts:
            eligible &= np.hypot(x-previous[0], y-previous[1]) > .25
        # Leave room for Nav2's arrival tolerance wherever the map permits.
        interior = eligible & (distances <= BOX_APPROACH_DISTANCE_M-.30)
        choices = np.flatnonzero(interior if interior.any() else eligible)
        if not len(choices):
            return None
        i = choices[np.argmin(costs[rows[choices], cols[choices]])]
        goal = (float(x[i]), float(y[i]))
        self.approach_attempts.append(goal)
        self.phase = 'approaching_marker'
        return FrontierGoal(*goal, math.atan2(goal[1]-xy[1], goal[0]-xy[0]),
                            float(costs[rows[i], cols[i]]), 0, 0.)

    def select_view(self, grid, xy, *, connected_to=None, travel=None, excluded=()):
        self.view = None
        self.plan = []
        remaining = {i for i, status in enumerate(self.box.faces) if status in ('pending', 'partial')}
        self.missing_faces = tuple(sorted(i+1 for i in remaining))
        if not remaining or self.box.stop_for_marker:
            return False
        safe, costs = self._travel_costs(grid, xy) if travel is None else travel
        if costs is None:
            return False
        if connected_to is not None:
            cx, cy = grid.world_to_cell(*connected_to)
            if not grid.inside(cx, cy) or not math.isfinite(costs[cy, cx]):
                return False
        # Each bit is a box face. Every candidate lies in the same reversible
        # free-space component, so each leg (and a return to start) is possible.
        needed = sum(1 << side for side in remaining)
        candidates = []
        for group in (self._corner_views(grid, remaining, [(0., 0.)]),
                      self._corner_views(grid, remaining, [(0., d) for d in (.05, .10, .15)]),
                      self._corner_views(grid, remaining, [(-.30, 0.), (.30, 0.), (0., .35),
                                                           (-.30, .35), (.30, .35)], shifted=True),
                      self._face_views(remaining),
                      self._corner_views(grid, remaining, [(0., 0.)], min_distance=.42)):
            for view in group:
                x, y = grid.world_to_cell(*view.xy)
                if (view.location in self.used or view.location in excluded or not grid.inside(x, y)
                        or not math.isfinite(costs[y, x]) or not self._pose_clear(grid, view)):
                    continue
                view.sides = tuple(i for i in view.sides if i in remaining and
                                   self._visible(grid, view.camera_xy, view.yaw+self.mount[2], i))
                if view.sides:
                    mask = sum(1 << side for side in view.sides)
                    candidates.append((view, mask, (y, x)))
            # Find the minimum number of stops for each reachable subset.
            masks = {mask for _, mask, _ in candidates}
            stops = [0] + [math.inf]*15
            for missing in range(1, 16):
                stops[missing] = min((1+stops[missing & ~mask] for mask in masks if missing & mask),
                                     default=math.inf)
            if stops[needed] == math.ceil(len(remaining)/2):
                break
        self.missing_faces = tuple(i+1 for i in sorted(remaining) if not any((1 << i) & mask for mask in masks))
        for side_number in self.missing_faces:
            needed &= ~(1 << (side_number-1))
        if not needed:
            # A chair or unknown cell can hide just one end. Look at a visible
            # third and replan the remaining thirds from the new position.
            options = []
            for part in self._section_views(remaining):
                cx, cy = grid.world_to_cell(*part.xy)
                if part.location in self.used or part.location in excluded or not grid.inside(cx, cy):
                    continue
                part.path_distance = float(costs[cy, cx])
                if math.isfinite(part.path_distance):
                    options.append(part)
            self.view = next((v for v in sorted(options, key=lambda v: v.path_distance)
                              if self._pose_clear(grid, v) and self.view_visible(grid, v)), None)
            if self.view is None:
                return False
            self.plan = [self.view]
            return True
        while needed:
            # Among views preserving the minimum stop count, pick the shortest
            # obstacle-aware next leg. Re-evaluate the suffix before each goal.
            eligible = ((view, mask, cell) for view, mask, cell in candidates
                        if stops[needed & ~mask] == stops[needed]-1)
            view, mask, cell = min(eligible, key=lambda item: costs[item[2]])
            view.path_distance = float(costs[cell])
            self.plan.append(view)
            needed &= ~mask
            if needed:
                costs = _distances(safe, cell, grid.resolution)
        self.view = self.plan[0]
        return True

    def _pose_clear(self, grid, view):
        return (surface_path_clear(grid, [(*view.xy, view.yaw)], self.radius)
                and not np.any(np.linalg.norm(self.live_points-view.xy, axis=1) <= self.radius+.09))

    def view_visible(self, grid, view):
        if view.look_sec is not None:
            from .marker_view import PAPER_HALF_M
            return self._visible(grid, view.camera_xy, view.yaw+self.mount[2], view.sides[0],
                                 paper_half=PAPER_HALF_M)
        if view.section is not None:
            return self._visible(grid, view.camera_xy, view.yaw+self.mount[2], view.sides[0], view.section)
        return all(self._visible(grid, view.camera_xy, view.yaw+self.mount[2], side) for side in view.sides)

    def choose_entry_view(self, grid, xy, *, travel=None, excluded=()):
        view, self.interrupted_view = self.interrupted_view, None
        if view is not None and view.location not in excluded and self._pose_clear(grid, view):
            cx, cy = grid.world_to_cell(*view.xy)
            _, costs = self._travel_costs(grid, xy) if travel is None else travel
            if (costs is not None and grid.inside(cx, cy) and math.isfinite(costs[cy, cx])
                    and self.view_visible(grid, view)):
                view.path_distance = float(costs[cy, cx])
                self.view = view
                self.plan = [view]
                return True
        return self.select_view(grid, xy, travel=travel, excluded=excluded)

    def checked_entry_routes(self, grid, pose, polygons):
        """Certify a reachable tour, then replan after actual observations."""
        self.plan_failure = None
        obstacles = BoxRouteGrid(grid, polygons, self.live_points, self.radius,
                                 self.route_points[len(self.live_points):], departure_recovery=self.box.require_four_faces)
        # Even an axial A* step needs an extra half cell of clearance at both ends.
        safe = obstacles.gap > obstacles.required + grid.resolution/2
        start = obstacles.start_cell(pose[:2])
        if start is None:
            self.missing_faces = tuple(i+1 for i, f in enumerate(self.box.faces) if f in ('pending', 'partial'))
            self.plan_failure = dict(reason='start_clearance', block=obstacles.first_block(pose,[pose]))
            return []
        travel = safe, _distances(safe, start[::-1], grid.resolution)
        # The global plan is a suggestion. Recheck coverage, full footprint,
        # and the paths to all remaining stops against current SLAM and LiDAR.
        if self.suggested_views and self.interrupted_view is None and not self.box.stop_for_marker:
            remaining = {i for i, face in enumerate(self.box.faces) if face in ('pending', 'partial')}
            proposed = [v for v in self.suggested_views if remaining.intersection(v.sides)
                        and v.location not in self.used]
            if (proposed and remaining.issubset({i for v in proposed for i in v.sides})
                    and all(self._pose_clear(grid, v) and self.view_visible(grid, v) for v in proposed)):
                routes = obstacles.plan(pose, [(*v.xy, v.yaw) for v in proposed])
                if routes:
                    self.plan, self.view = proposed, proposed[0]
                    self.missing_faces = ()
                    self.view.path_distance = sum(math.dist(a[:2], b[:2])
                                                  for a, b in zip(routes[0].poses, routes[0].poses[1:]))
                    return routes
        excluded = set()
        while self.choose_entry_view(grid, pose[:2], travel=travel, excluded=excluded):
            start = pose
            routes = []
            for view in self.plan:
                goal = (*view.xy, view.yaw)
                leg = obstacles.plan(start, [goal]) if self.view_visible(grid, view) else []
                if not leg:
                    excluded.add(view.location)
                    break
                routes.extend(leg)
                start = goal
            else:
                return routes
        self.plan_failure = dict(reason='no_reachable_view', missing_faces=self.missing_faces)
        return []

    def observe_here(self, grid, pose):
        """Hold the current heading if a pending face already fits in the live camera view."""
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        camera = np.array([x, y]) + np.array([[c,-s],[s,c]]) @ self.mount[:2]
        optical = yaw + self.mount[2]
        sides = tuple(i for i, face in enumerate(self.box.faces) if face in ('pending', 'partial')
                      and self._visible(grid, camera, optical, i))
        if not sides:
            return False
        if self.stationary_attempt is not None:
            previous, previous_sides = self.stationary_attempt
            if (math.dist(previous[:2], pose[:2]) < .08
                    and abs(math.remainder(previous[2]-yaw, math.tau)) < math.radians(8)
                    and set(sides).issubset(previous_sides)):
                return False
        self.stationary_attempt = pose, sides
        target = camera + [math.cos(optical), math.sin(optical)]
        self.view = BoxView(None, sides, target, np.array([x,y]), yaw, camera, 0.)
        self.plan = []
        self.interrupted_view = None
        self.phase = 'observing'
        return True

    def entry_goal(self, grid, xy, now):
        if self.box.stop_for_marker:
            return self.marker_goal(grid, xy)
        return self.finish_entry_check(self.choose_entry_view(grid, xy), now)

    def finish_entry_check(self, found, now):
        if not found:
            if all(s == 'viewed' for s in self.box.faces):
                self.end_patrol()
            elif self.no_view_since is None:
                self.no_view_since = now
            elif now-self.no_view_since >= 2.:
                self.end_patrol()
            return None
        self.no_view_since = None
        return self.dispatch_view()

    def dispatch_view(self):
        view = self.view
        if view.look_sec is not None:
            self.box.look_attempted = True
        if view.corner is not None:
            self.box.selected_corners.append(view.corner)
        self.phase = 'approaching'
        return FrontierGoal(*view.xy, view.yaw, view.path_distance, 0, 0.)

    def navigation_result(self, success):
        if self.phase == 'approaching_marker':
            self.phase = 'entry'  # Recheck actual map/base distance after every result.
        elif self.phase == 'approaching':
            if success:
                self.phase = 'observing'
            else:
                self.used.add(self.view.location)
                self.interrupt()

    def interrupt(self, *, retry_goal=False):
        if (retry_goal and self.phase == 'approaching' and self.view is not None
                and self.view.look_sec is None):
            self.interrupted_view = self.view
        self.arrived = self.started_view = self.no_view_since = None
        self.best_view_error, self.view_progress_time = math.inf, None
        self.frames.clear()
        if self.phase == 'approaching_marker':
            self.approach_attempts.pop()  # Sensor handoff, retry from a fresh pose.
        if self.phase in ('approaching', 'approaching_marker', 'observing'):
            self.phase = 'entry'

    def end_patrol(self):
        for i, status in enumerate(self.box.faces):
            if status == 'pending':
                self.box.faces[i] = 'skipped_marker' if self.box.stop_for_marker else 'unobserved'
        self.phase = 'done'
        self.arrived = None

    def record_frame(self, grid, xy, optical_yaw, stamp):
        if self.arrived is None or stamp < self.arrived or self.box.stop_for_marker:
            return
        if self.view.look_sec is not None:
            return  # A supplementary glance never completes a required face.
        for side in self.view.sides:
            if self.box.faces[side] == 'viewed':
                continue
            section = self.view.section
            if not self._visible(grid, np.asarray(xy), optical_yaw, side, section):
                continue
            stamps = self.frames.setdefault(side, [])
            if not stamps or stamp > stamps[-1]:
                stamps.append(stamp)
                self.box.faces[side] = 'partial'
                if len(stamps) >= 3 and stamp-stamps[0] >= .6:
                    self.box.viewed_sections[side] |= 7 if section is None else (1 << section)
                    if self.box.viewed_sections[side] == 7:
                        self.box.faces[side] = 'viewed'
                    self.box.observed_from.append(tuple(xy))

    def observe(self, grid, pose, obs, stopped, now, stamp):
        if self.box.stop_for_marker:
            if self.box.record_position(pose[:2]):
                self.end_patrol()
            else:
                self.interrupt()
            return 0.
        if all(s == 'viewed' for s in self.box.faces):
            self.end_patrol()
            return 0.
        if self.started_view is None:
            self.started_view = now
        view = self.view
        c, s = math.cos(pose[2]), math.sin(pose[2])
        camera = pose[:2]+np.array([[c,-s],[s,c]]) @ self.mount[:2]
        delta = view.target-camera
        error = math.remainder(math.atan2(delta[1],delta[0])-self.mount[2]-pose[2], math.tau)
        aligned = abs(error) <= math.radians(4)
        if self.view_progress_time is None or abs(error) < self.best_view_error-math.radians(3):
            self.best_view_error, self.view_progress_time = abs(error), now
        if not aligned or not stopped:
            self.arrived = None
            self.frames.clear()
        elif self.arrived is None:
            self.arrived = stamp
        if view.look_sec is not None:
            if ((self.arrived is not None and stamp-self.arrived >= .65)
                    or now-self.started_view >= view.look_sec or now-self.view_progress_time >= 3.):
                self.interrupt()
                return 0.
        elif (all(self.box.faces[s] == 'viewed' for s in view.sides)
                or (view.section is not None and self.box.viewed_sections[view.sides[0]] & (1 << view.section))
                or now-self.view_progress_time >= 6. or now-self.started_view >= 18.):
            self.used.add(view.location)
            self.interrupt()
            return 0.
        if (not aligned and obs is not None and obs.rotation_clear
                and surface_path_clear(grid, [pose], self.radius)):
            return float(np.clip(1.8*error, -.42, .42))
        return 0.
