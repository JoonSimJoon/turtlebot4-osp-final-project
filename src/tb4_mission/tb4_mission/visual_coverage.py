"""Conservative wall coverage from synchronized images and Nav2 viewpoints."""

from collections import deque
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .frontier import FrontierGoal
from .marker_geometry import rotate_vector, transform_point
from .mission_logic import exploration_utility
from .surface_navigation import SurfaceNavigation, _angle, surface_path_clear


COVERAGE_COLORS = {
    'unseen': (0, 0, 0),
    'partial': (237, 126, 16),
    'observed': (25, 155, 74),
}


@dataclass(frozen=True)
class RecessView:
    lead: float
    angle: float
    patches: frozenset

    def estimated_seconds(self, speed, rate):
        return self.lead/speed + 2.*self.angle/rate + 6.


def straight_poses(x, y, yaw, distance):
    """Sample an entire straight segment for swept-footprint checks."""
    steps = max(1, math.ceil(distance/.07))
    dx, dy = math.cos(yaw), math.sin(yaw)
    return [(x+dx*distance*i/steps, y+dy*distance*i/steps, yaw) for i in range(steps+1)]


def return_arc_poses(x, y, yaw, angle, radius):
    """Leftward forward arc from the inspection heading back to wall travel."""
    steps = max(1, math.ceil(abs(angle)*radius/.05))
    return [(x+radius*(math.sin(a)-math.sin(yaw)), y+radius*(math.cos(yaw)-math.cos(a)), a)
            for a in np.linspace(yaw, yaw+angle, steps+1)]


class VisualCoverage(SurfaceNavigation):
    ranking_min_incidence = .5

    def __init__(self, *, defer_reprojection=False):
        super().__init__()
        self.views = deque(maxlen=600)
        self.reference = None
        self.defer_reprojection = defer_reprojection
        self.reprojection = None
        self.frames = 0
        self.reprojections = 0
        self.inventory_grid = None
        self.inventory = set()
        self.camera_angles = tuple(i*self.ray_step for i in range(-3, 4))
        self.edge_angles = ()
        self.seen = set()
        self.camera_signature = None
        self.camera_mount = (0., 0., 0.)
        self.search_heading = None
        self.wall_started = False

    def set_camera_info(self, info):
        """Derive horizontal coverage rays from the calibrated image, with edge margin."""
        signature = (info.width, info.height, tuple(info.k), tuple(info.d), info.distortion_model)
        if signature == self.camera_signature:
            return
        if info.width < 2 or info.height < 2 or min(info.k[0], info.k[4]) <= 0:
            return
        if not all(math.isfinite(value) for value in (*info.k, *info.d)):
            return
        if info.distortion_model not in ('', 'plumb_bob', 'rational_polynomial', 'equidistant'):
            return
        import cv2

        k = np.asarray(info.k).reshape(3, 3)
        d = np.asarray(info.d)
        # Keep the inner band for reliable observations and track the edges separately.
        row = (info.height-1)/2
        pixels = np.array([[[fraction*(info.width-1), row]] for fraction in (0., .08, .92, 1.)])
        try:
            if info.distortion_model == 'equidistant':
                normalized = cv2.fisheye.undistortPoints(pixels, k, d)
            else:
                normalized = cv2.undistortPoints(pixels, k, d)
        except cv2.error:
            return
        angles = tuple(-math.atan(float(point[0][0])) for point in normalized)
        low, high = sorted(angles[1:3])
        if not all(map(math.isfinite, angles)) or high <= low:
            return
        outer_low, outer_high = min(angles), max(angles)
        self.camera_angles = self._sample_angles(low, high)
        left = self._sample_angles(outer_low, low)[:-1] if outer_low < low else ()
        right = self._sample_angles(high, outer_high)[1:] if high < outer_high else ()
        self.edge_angles = left + right
        self.camera_signature = signature

    @staticmethod
    def _sample_angles(low, high):
        samples = max(1, math.ceil((high-low)/math.radians(3)))
        return tuple(low+i*(high-low)/samples for i in range(samples+1))

    def _visible_patches(self, grid, x, y, yaw, *, candidates=None):
        hits = {}
        for offset in self.camera_angles:
            hit = self._ray_face(grid, x, y, yaw+offset, min_incidence=self.ranking_min_incidence)
            if hit is not None and (candidates is None or hit.patch in candidates):
                weight = hit.weight*math.cos(offset)
                hits[hit.patch] = max(hits.get(hit.patch, 0.), weight)
        return hits

    def observe(self, grid, x, y, yaw):
        self._classify_view(grid, x, y, yaw, self.seen, self.observed)

    def _classify_view(self, grid, x, y, yaw, seen, observed):
        limit = math.hypot(grid.width, grid.height)*grid.resolution
        inner_rays = len(self.camera_angles)
        for index, offset in enumerate(self.camera_angles + self.edge_angles):
            face = self._first_face(grid, x, y, yaw+offset, limit)
            if face is None:
                continue
            cx, cy, distance, incidence, nx, ny = face
            patch = self._patch_key(grid, cx, cy, nx, ny)
            seen.add(patch)
            if index < inner_rays and .6 <= distance <= self.max_range and incidence >= self.ranking_min_incidence:
                observed.add(patch)

    def patch_states(self, grid):
        faces = self.surface_patches(grid)
        return {
            'unseen': faces - self.seen - self.observed,
            'partial': (faces & self.seen) - self.observed,
            'observed': faces & self.observed,
        }

    def patch_segment(self, grid, patch):
        """Place a line along the face, slightly toward the free cell."""
        col, row, nx, ny = patch
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        dx, dy = c*nx-s*ny, s*nx+c*ny
        offset, half = .06, .47*self.patch_size
        x, y = col*self.patch_size + offset*dx, row*self.patch_size + offset*dy
        return ((x+half*dy, y-half*dx), (x-half*dy, y+half*dx))

    def layers(self, grid, states):
        for state, color in COVERAGE_COLORS.items():
            yield state, color, [self.patch_segment(grid, patch) for patch in sorted(states[state])]

    def _predicted_patches(self, grid, goal, unseen):
        return self._robot_view(grid, goal.x, goal.y, goal.yaw, candidates=unseen)

    def _robot_view(self, grid, x, y, yaw, *, candidates=None):
        camera_x, camera_y, camera_yaw = self.camera_mount
        c, s = math.cos(yaw), math.sin(yaw)
        return self._visible_patches(grid, x+c*camera_x-s*camera_y, y+s*camera_x+c*camera_y,
                                     yaw+camera_yaw, candidates=candidates)

    def side_view_angle(self, grid, pose, *, minimum_deg=45):
        """Choose a short rightward turn that brings new faces into reliable range."""
        if self.camera_signature is None:
            return None
        x, y, yaw = pose
        visible_ahead = self._robot_view(grid, x, y, yaw)
        best_angle, best_rate = None, 0.
        # A larger sweep also observes intermediate headings on the way out.
        for degrees in (45, 65, 85, 105):
            angle = math.radians(degrees)
            hits = self._robot_view(grid, x, y, yaw-angle)
            new = hits.keys()-self.observed-visible_ahead.keys()
            if len(new) >= 3:
                gain = sum(hits[patch] for patch in new)/(1.+2.*angle)
                if gain > best_rate:
                    best_angle, best_rate = angle, gain
        if best_angle is not None and best_angle < math.radians(minimum_deg):
            # Clearance for in-place rotation is checked at every control tick.
            best_angle = math.radians(minimum_deg)
        return best_angle

    def aim_at_recess(self, grid, x, y, heading, preferred, patches, rate, time_budget):
        """Reacquire the planned face from the actual mouth position after SLAM updates."""
        best, best_score = None, (0, 0., -math.inf)
        angles = {preferred, *(math.radians(deg) for deg in range(90, 166, 5))}
        for angle in sorted(angles):
            if RecessView(0., angle, patches).estimated_seconds(1., rate) > time_budget:
                continue
            hits = self._robot_view(grid, x, y, heading-angle, candidates=patches)
            score = len(hits), sum(hits.values()), -abs(angle-preferred)
            if hits and score > best_score:
                best, best_score = RecessView(0., angle, frozenset(hits)), score
        return best

    def right_corner_view(self, grid, x, y, yaw, *, robot_radius, speed, rate, time_budget):
        """Choose the first known-clear mouth position that sees the recessed face."""
        if self.camera_signature is None or time_budget < (math.pi+math.pi/6)/rate+6.:
            return None
        forward_x, forward_y = math.cos(yaw), math.sin(yaw)
        right_x, right_y = forward_y, -forward_x
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        candidates = []
        for lead in (0., .15, .30, .45, .60, .75, .90):
            approach = straight_poses(x, y, yaw, lead)
            if not surface_path_clear(grid, approach, robot_radius):
                break
            ax, ay, _ = approach[-1]
            best, best_score = None, (0, 0.)
            for degrees in (105, 120, 135, 150, 165):
                angle = math.radians(degrees)
                view = RecessView(lead, angle, frozenset())
                seconds = view.estimated_seconds(speed, rate)
                if seconds > time_budget:
                    break
                look = yaw-angle
                hits = self._robot_view(grid, ax, ay, look)
                gain = {}
                for patch, weight in hits.items():
                    if patch in self.observed:
                        continue
                    col, row, nx, ny = patch
                    dx, dy = col*self.patch_size-ax, row*self.patch_size-ay
                    if dx*right_x+dy*right_y < robot_radius or dx*forward_x+dy*forward_y > .15:
                        continue
                    if (c*nx-s*ny)*forward_x+(s*nx+c*ny)*forward_y < .50:
                        continue
                    gain[patch] = weight
                score = len(gain), sum(gain.values())/seconds
                if len(gain) >= 2 and score > best_score:
                    best = replace(view, patches=frozenset(gain))
                    best_score = score
            if best is not None:
                candidates.append(best)
        # An early glimpse of one end should not preempt a view of the whole face.
        required = .8*max((len(view.patches) for view in candidates), default=0)
        return next((view for view in candidates if len(view.patches) >= required), None)

    def select(self, grid, ordered_goals, x, y, yaw, *, baseline, linear, angular,
               failures, failure_radius):
        """Bias discovery goals toward new surfaces using the same calibrated view."""
        unseen = self.surface_patches(grid)-self.observed
        best, gain = ordered_goals[0], 0
        best_score = baseline(best)
        if not unseen:
            return best, gain
        for goal in ordered_goals[:self.max_goals]:
            travel = math.atan2(goal.y-y, goal.x-x)
            map_gain = goal.score*(.5+goal.path_distance)
            for index in range(12):
                heading = _angle(goal.yaw+index*math.tau/12)
                candidate = replace(goal, yaw=heading)
                hits = self._predicted_patches(grid, candidate, unseen)
                if not hits:
                    continue
                view_gain = min(.55*sum(hits.values())*self.patch_size, .8*map_gain)
                turn = abs(_angle(travel-yaw))+abs(_angle(heading-travel))
                score = exploration_utility(map_gain+view_gain, goal.path_distance, turn, goal.x, goal.y,
                                            linear=linear, angular=angular,
                                            failures=failures, failure_radius=failure_radius)
                if score > best_score:
                    best, gain, best_score = candidate, len(hits), score
        return best, gain

    @staticmethod
    def _map_pose(view, translation, rotation):
        point, forward = view
        x, y, _ = transform_point(point, translation, rotation)
        dx, dy, _ = rotate_vector(forward, rotation)
        return x, y, math.atan2(dy, dx)

    def record_frame(self, grid, point, forward, translation, rotation):
        """Retain odom keyframes so meaningful SLAM corrections can move coverage."""
        if math.hypot(*forward[:2]) < .1:
            return
        self.frames += 1
        view = point, forward
        first = self.views[0] if self.views else view
        current_reference = self._map_pose(first, translation, rotation)
        if self.reference is not None and self.reprojection is None:
            previous_reference = self._map_pose(first, *self.reference)
            if (math.dist(current_reference[:2], previous_reference[:2]) > .15 or
                    abs(_angle(current_reference[2]-previous_reference[2])) > math.radians(5)):
                self.reprojection = deque(self.views), set(), set()
                self.reference = translation, rotation
                self.reprojections += 1
        elif self.reference is None:
            self.reference = translation, rotation

        if (not self.views or math.dist(point[:2], self.views[-1][0][:2]) >= .10 or
                math.dist(forward, self.views[-1][1]) >= .075):
            self.views.append(view)
        if self.reprojection is not None:
            _, seen, observed = self.reprojection
            self._classify_view(grid, *self._map_pose(view, *self.reference), seen, observed)
            self.advance_reprojection(grid, .02 if self.defer_reprojection else math.inf)
        self.observe(grid, *self._map_pose(view, translation, rotation))

    def advance_reprojection(self, grid, budget=math.inf):
        """Keep bulk replay out of the wall follower's motion-control deadline."""
        if self.reprojection is None:
            return
        views, seen, observed = self.reprojection
        deadline = time.monotonic()+budget
        while views and time.monotonic() < deadline:
            self._classify_view(grid, *self._map_pose(views.popleft(), *self.reference), seen, observed)
        if not views:
            self.seen, self.observed = seen, observed
            self.reprojection = None

    def surface_patches(self, grid):
        """Return exposed occupied faces quantized in the same frame as ray hits."""
        if grid is self.inventory_grid:
            return self.inventory
        data = np.asarray(grid.data, dtype=np.int16).reshape(grid.height, grid.width)
        occupied = data >= 65
        free = (data >= 0) & (data <= 25)
        patches = set()
        for nx, ny in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rows, cols = np.nonzero(occupied & np.roll(free, (-ny, -nx), axis=(0, 1)))
            c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
            for row, col in zip(rows.tolist(), cols.tolist()):
                if not grid.inside(col+nx, row+ny):
                    continue
                x = (col+.5+nx/2)*grid.resolution
                y = (row+.5+ny/2)*grid.resolution
                wx, wy = grid.origin_x+c*x-s*y, grid.origin_y+s*x+c*y
                patches.add((round(wx/self.patch_size), round(wy/self.patch_size), nx, ny))
        self.inventory_grid, self.inventory = grid, patches
        return patches

    def find_viewpoint(self, context, x, y, yaw, *, exclusions, robot_radius,
                       linear, angular, failures, failure_radius,
                       acquisition_range=None, tried_views=()):
        """Pick the next camera pose with a clear view of a previously unseen wall."""
        if not context.reachable:
            return None, 0
        grid = context.grid
        unseen = self.surface_patches(grid)-self.observed
        c, s = math.cos(grid.origin_yaw), math.sin(grid.origin_yaw)
        camera_yaw = self.camera_mount[2]
        candidates = {}
        for col, row, nx, ny in sorted(unseen):
            wx, wy = col*self.patch_size, row*self.patch_size
            wall_range = math.hypot(wx-x, wy-y)
            if acquisition_range is not None and wall_range > acquisition_range:
                continue
            dx, dy = c*nx-s*ny, s*nx+c*ny
            # Include off-normal views for furniture and wall corners.
            for standoff, side in ((1.15, 0.), (.85, 0.), (1.45, 0.),
                                   (1.0, -.50), (1.0, .50), (.65, 0.)):
                cx, cy = grid.world_to_cell(wx+standoff*dx-side*dy, wy+standoff*dy+side*dx)
                if not grid.inside(cx, cy):
                    continue
                distance = context.reachable.get(cy*grid.width+cx)
                if distance is None:
                    continue
                gx, gy = grid.cell_to_world(cx, cy)
                if math.hypot(gx-x, gy-y) < .35 or any(
                        math.hypot(gx-bx, gy-by) <= radius for bx, by, radius in exclusions):
                    continue
                heading = _angle(math.atan2(wy-gy, wx-gx)-camera_yaw)
                if any(math.hypot(gx-bx, gy-by) <= .22 and abs(_angle(heading-byaw)) <= math.radians(15)
                       for bx, by, byaw in tried_views):
                    continue
                travel = math.atan2(gy-y, gx-x)
                turn = abs(_angle(travel-yaw))+abs(_angle(heading-travel))
                dist_m = distance*grid.resolution
                value = exploration_utility(1., dist_m, turn, gx, gy,
                                            linear=linear, angular=angular,
                                            failures=failures, failure_radius=failure_radius)
                key = round(gx/.30), round(gy/.30), round(heading/.25)
                priority = (wall_range, -value) if acquisition_range is not None else (-value,)
                if key not in candidates or priority < candidates[key][0]:
                    candidates[key] = priority, FrontierGoal(gx, gy, heading, dist_m, 0, value)
        best, max_gain, best_value = None, 0, 0.
        best_range = math.inf
        for index, (priority, goal) in enumerate(sorted(candidates.values(), key=lambda item: item[0])):
            if best is not None and (index >= 48 or
                    (acquisition_range is not None and priority[0] > best_range+.25)):
                break
            if not surface_path_clear(grid, [(goal.x, goal.y, goal.yaw)], robot_radius):
                continue
            hits = self._predicted_patches(grid, goal, unseen)
            if hits and acquisition_range is not None and best is None:
                best_range = min(math.hypot(px*self.patch_size-x, py*self.patch_size-y)
                                 for px, py, _, _ in hits)
                if best_range > acquisition_range:
                    continue
            value = goal.score*sum(hits.values())
            if value > best_value:
                best, max_gain, best_value = goal, len(hits), value
        return best, max_gain

    def forward_viewpoint(self, context, x, y, yaw, *, exclusions, robot_radius):
        """Step forward only over a certified corridor while acquiring the first wall."""
        if (not context.reachable or not context.diagnostics['frontier_cells'] or
                self.search_heading is None or abs(_angle(self.search_heading-yaw)) > math.radians(25)):
            return None
        grid = context.grid
        step = min(.08, grid.resolution)
        ux, uy = math.cos(self.search_heading), math.sin(self.search_heading)
        best = None
        for i in range(1, math.floor(1.8/step)+1):
            distance = i*step
            gx, gy = x+distance*ux, y+distance*uy
            cx, cy = grid.world_to_cell(gx, gy)
            if (not grid.inside(cx, cy) or cy*grid.width+cx not in context.reachable or
                    not surface_path_clear(grid, [(gx, gy, self.search_heading)], robot_radius)):
                break
            if distance >= .40 and not any(math.hypot(gx-bx, gy-by) <= radius
                                           for bx, by, radius in exclusions):
                best = FrontierGoal(gx, gy, self.search_heading, distance, 0, 0.)
        return best
