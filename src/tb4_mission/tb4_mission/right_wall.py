"""Drive straight to a wall, then track its line using the latest LiDAR scan."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .marker_geometry import rotate_vector


def wrap_angle(angle):
    return math.remainder(angle, math.tau)


@dataclass(frozen=True)
class WallSettings:
    approach_speed_m_s: float = .18
    follow_speed_m_s: float = .14
    approach_distance_m: float = .85
    corner_distance_m: float = .72
    target_distance_m: float = .80
    max_turn_rad_s: float = .30
    leg_gap_m: float = .55
    search_max_deg: float = 110.
    alignment_timeout_sec: float = 30.

    def __post_init__(self):
        if not all(math.isfinite(value) and value > 0. for value in vars(self).values()):
            raise ValueError('Right-wall settings must be finite and positive')
        if self.search_max_deg >= 180.:
            raise ValueError('Right-wall search angle must be less than 180 degrees')


@dataclass(frozen=True)
class WallLine:
    heading: float
    distance: float


@dataclass(frozen=True)
class WallObservation:
    front_distance: float
    front_wall: WallLine | None
    right_wall: WallLine | None
    outside_corner: WallCorner | None = None
    virtual_links: int = 0
    virtual_blocked: bool = False


@dataclass(frozen=True)
class WallCorner:
    vertex: tuple[float, float]
    outgoing_heading: float


@dataclass(frozen=True)
class WallSegment:
    start: np.ndarray
    end: np.ndarray
    line: WallLine
    virtual: bool = False

    def distance_to(self, point):
        direction = self.end-self.start
        progress = (point-self.start) @ direction / (direction @ direction)
        nearest = self.start + np.clip(progress, 0., 1.)*direction
        return float(np.linalg.norm(point-nearest))

    def front_distance(self, half_width):
        """Nearest forward intersection of this segment with the robot's lane."""
        x, y = self.start
        dx, dy = self.end-self.start
        if abs(dy) < 1e-9:
            if abs(y) > half_width:
                return math.inf
            lo, hi = 0., 1.
        else:
            lo, hi = sorted(((-half_width-y)/dy, (half_width-y)/dy))
            lo, hi = max(0., lo), min(1., hi)
            if lo > hi:
                return math.inf
        a, b = x+lo*dx, x+hi*dx
        return float(max(0., min(a, b))) if max(a, b) > 0. else math.inf


def _segment(a, b, *, virtual=False):
    dx, dy = b-a
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    gap = (dx*a[1]-dy*a[0])/length
    if gap > 0.:
        a, b, dx, dy = b, a, -dx, -dy
    return WallSegment(a, b, WallLine(math.atan2(dy, dx), abs(gap)), virtual)


def _scan_runs(points, indices, beam_count, increment):
    """Split at depth discontinuities before fitting connected wall faces."""
    if not len(points):
        return []
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    angle_gaps = np.diff(indices)*abs(increment)
    runs = np.split(points, np.flatnonzero((gaps > .13) | (angle_gaps > .12))+1)
    circular = beam_count*abs(increment) >= math.tau-.08
    seam_gap = (beam_count-indices[-1]+indices[0])*abs(increment)
    if len(runs) > 1 and circular and seam_gap <= .12 and np.linalg.norm(points[0]-points[-1]) <= .13:
        runs = [np.concatenate((runs[-1], runs[0])), *runs[1:-1]]
    return runs


def _wall_segments(runs):
    segments = []
    for run in runs:
        if len(run) < 6:
            continue
        outline = cv2.approxPolyDP(run.astype(np.float32), .035, False).reshape(-1, 2)
        for a, b in zip(outline, outline[1:]):
            if np.linalg.norm(b-a) >= .20:
                segments.append(_segment(a, b))
    return segments


def _bridge_legs(runs, walls, max_gap):
    """Bridge neighboring compact returns across gaps too narrow for this route."""
    legs = [run for run in runs if len(run) >= 2 and np.linalg.norm(np.ptp(run, axis=0)) <= .24
            and np.min(np.linalg.norm(run, axis=1)) <= 2.5]
    if not legs:
        return []
    centers = np.array([np.median(points, axis=0) for points in legs])
    separation = np.linalg.norm(centers[:, None]-centers[None, :], axis=2)
    links = []
    for i, points in enumerate(legs):
        for j in range(i+1, len(legs)):
            if separation[i, j] > max_gap+.48:
                continue
            # A third leg closer to both ends keeps the chain from cutting across a row.
            if np.any(np.maximum(separation[i], separation[j]) < separation[i, j]-1e-6):
                continue
            gap = np.min(np.linalg.norm(points[:, None]-legs[j][None, :], axis=2))
            if gap <= max_gap:
                links.append(_segment(centers[i], centers[j]))
        best_endpoint, best_gap = None, max_gap
        for wall in walls:
            for end, other in ((wall.start, wall.end), (wall.end, wall.start)):
                extension = centers[i]-end
                outward = end-other
                if extension @ outward < .5*np.linalg.norm(extension)*np.linalg.norm(outward):
                    continue
                gap = np.min(np.linalg.norm(points-end, axis=1))
                if gap <= best_gap:
                    best_endpoint, best_gap = end, gap
        if best_endpoint is not None:
            links.append(_segment(centers[i], best_endpoint))
    return [link for link in links if link is not None]


def _rounded_links(links):
    """Extract the exposed boundary of the buffered virtual links in base_link."""
    if not links:
        return []
    resolution = .01
    padding = 6  # .06 m beyond the original links
    closing = 12  # Round narrow bends where multiple links meet.
    points = np.asarray([(link.start, link.end) for link in links])
    origin = points.reshape(-1, 2).min(axis=0) - (padding+closing+2)*resolution
    pixels = np.rint((points-origin)/resolution).astype(np.int32)
    width, height = pixels.reshape(-1, 2).max(axis=0) + padding+closing+3
    centerlines = np.zeros((height, width), dtype=np.uint8)
    for start, end in pixels:
        cv2.line(centerlines, tuple(start), tuple(end), 255, 1)

    def disk(radius):
        diameter = 2*radius+1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))

    thick = cv2.dilate(centerlines, disk(padding))
    closed = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, disk(closing))
    smooth = cv2.GaussianBlur(closed, (7, 7), 1.5) >= 128
    # Preserve the original barrier through rasterization and smoothing.
    contour_mask = (smooth | (centerlines != 0)).astype(np.uint8)
    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rounded = []
    for contour in contours:
        outline = cv2.approxPolyDP(contour, .8, True).reshape(-1, 2)*resolution+origin
        for a, b in zip(outline, np.roll(outline, -1, axis=0)):
            dx, dy = b-a
            # Outer contours run clockwise in these coordinates. Keep edges
            # the robot approaches from outside the filled obstacle.
            if dy*a[0]-dx*a[1] > 1e-6:
                rounded.append(_segment(a, b, virtual=True))
    return rounded


def _side_geometry(segments, target_distance):
    """Track a nearby side face and accept right turns only at connected ends."""
    side_faces = [s for s in segments if abs(s.line.heading) <= math.radians(45) and
                  s.start[0] <= .45 and s.end[0] >= -.45 and .10 < s.line.distance <= 1.55]
    if not side_faces:
        return None, None
    side = min(side_faces, key=lambda s: abs(s.line.distance-target_distance) +
               max(float(s.start[0]), float(-s.end[0]), 0.) +
               (.15*abs(s.line.heading) if s.virtual else 0.))
    if side.virtual or not -.38 <= side.end[0] <= .12 or side.end[1] >= -.20:
        return side.line, None
    for outgoing in segments:
        bend = wrap_angle(outgoing.line.heading-side.line.heading)
        if (not outgoing.virtual and math.radians(-125) <= bend <= math.radians(-35) and
                np.linalg.norm(outgoing.start-side.end) <= .13):
            corner = (side.end+outgoing.start)/2
            return side.line, WallCorner((float(corner[0]), float(corner[1])), outgoing.line.heading)
    return side.line, None


def _wall_line(points, anchor):
    """Fit a local line with enough support to distinguish a wall from a leg."""
    nearby = points[np.linalg.norm(points-anchor, axis=1) <= .42]
    if len(nearby) < 6:
        return None
    center = nearby.mean(axis=0)
    offsets = nearby-center
    _, axes = np.linalg.eigh(offsets.T @ offsets)
    tangent = axes[:, 1]
    normal = np.array([-tangent[1], tangent[0]])
    if np.ptp(offsets @ tangent) < .32 or np.sqrt(np.mean((offsets @ normal)**2)) > .035:
        return None
    gap = float(center @ normal)
    if gap > 0.:
        tangent = -tangent
    return WallLine(math.atan2(tangent[1], tangent[0]), abs(gap))


def observe_walls(scan, translation, rotation, robot_radius, target_distance, leg_gap=.55):
    """Project the scan into base_link and estimate the front and right wall lines."""
    if (not math.isfinite(scan.angle_min) or not math.isfinite(scan.angle_increment) or
            scan.angle_increment == 0.):
        return None
    ranges = np.asarray(scan.ranges)
    angles = scan.angle_min + np.arange(len(ranges))*scan.angle_increment
    x_axis = rotate_vector((1., 0., 0.), rotation)[:2]
    y_axis = rotate_vector((0., 1., 0.), rotation)[:2]
    rays = np.cos(angles)[:, None]*x_axis + np.sin(angles)[:, None]*y_axis
    finite = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
    forward = (rays[:, 0] > 0.) & (np.abs(rays[:, 1]) < .26)
    if np.count_nonzero(forward & (finite | np.isposinf(ranges))) < 3:
        return None
    points = ranges[finite, None]*rays[finite] + np.asarray(translation[:2])
    runs = _scan_runs(points, np.flatnonzero(finite), len(ranges), scan.angle_increment)
    segments = _wall_segments(runs)
    links = _bridge_legs(runs, segments, leg_gap)
    rounded = _rounded_links(links)
    x, y = points.T
    front = points[(x > 0.) & (np.abs(y) <= robot_radius+.06)]
    right = points[(y < -.10) & (y > -1.55) & (np.abs(x) <= .45)]
    front_wall = None
    anchor = None
    right_wall, outside_corner = _side_geometry(segments+rounded, target_distance)
    front_distance = math.inf
    if len(front):
        anchor = front[np.argmin(front[:, 0])]
        front_distance = float(anchor[0])
        front_wall = _wall_line(points, anchor)
        if front_wall is None and segments:
            nearest = min(segments, key=lambda s: s.distance_to(anchor))
            if nearest.distance_to(anchor) <= .05:
                front_wall = nearest.line
    for link in rounded:
        distance = link.front_distance(robot_radius+.06)
        if distance < front_distance:
            front_distance, front_wall = distance, link.line
        elif (front_wall is None and anchor is not None and distance <= front_distance+.08 and
              link.distance_to(anchor) <= .08):
            front_wall = link.line
    if right_wall is None and len(right):
        reference = np.array([0., -target_distance])
        for index in np.argsort(np.linalg.norm(right-reference, axis=1))[:8]:
            candidate = _wall_line(points, right[index])
            if candidate is not None and abs(candidate.heading) <= math.radians(45):
                right_wall = candidate
                break
    virtual_blocked = any(link.distance_to((0., 0.)) <= robot_radius+.04 for link in links+rounded)
    return WallObservation(front_distance, front_wall, right_wall, outside_corner, len(links), virtual_blocked)


class RightWallFollower:
    def __init__(self, settings):
        self.settings = settings
        self.state = 'straight'
        self.turn_heading = None
        self.blocked_since = None
        self.failure = None
        self.corner_center = None
        self.corner_started = None
        self.search_origin = None
        self.search_started = None
        self.wall_seen_since = None

    def _wait(self, now, reason):
        if self.blocked_since is None:
            self.blocked_since = now
        elif now-self.blocked_since >= 5.:
            self.state, self.failure = 'blocked', reason
        return 0., 0.

    def _round_corner(self, observation, position, yaw, now):
        cfg = self.settings
        if now-self.corner_started >= 18.:
            self.state, self.failure = 'blocked', 'corner_exit_not_visible'
            return 0., 0.
        if observation.front_distance <= self._corner_clearance():
            return self._wait(now, 'corner_path_obstructed')
        heading_error = wrap_angle(self.turn_heading-yaw)
        wall = observation.right_wall
        if (wall is not None and abs(heading_error) <= math.radians(12) and
                abs(wrap_angle(wall.heading-heading_error)) <= math.radians(15)):
            self.state = 'following'
            self.blocked_since = None
            return self._follow_line(wall)
        if wall is None and heading_error >= 0.:
            return self._start_search(yaw, now)
        if heading_error > math.radians(5):
            return self._wait(now, 'corner_exit_not_visible')
        self.blocked_since = None
        dx, dy = self.corner_center[0]-position[0], self.corner_center[1]-position[1]
        radius = math.hypot(dx, dy)
        tangent = wrap_angle(math.atan2(dy, dx)+math.pi/2-yaw)
        if abs(tangent) >= math.radians(60):
            self.state, self.failure = 'blocked', 'corner_heading_out_of_range'
            return 0., 0.
        speed = min(cfg.follow_speed_m_s*.8, .85*cfg.max_turn_rad_s*cfg.target_distance_m)
        angular = -speed/cfg.target_distance_m - .75*(radius-cfg.target_distance_m) + 1.5*tangent
        return speed, max(-cfg.max_turn_rad_s, min(cfg.max_turn_rad_s, angular))

    def _corner_clearance(self):
        return max(.42, .65*self.settings.corner_distance_m)

    def _start_corner(self, corner, position, yaw, now):
        x, y = corner.vertex
        c, s = math.cos(yaw), math.sin(yaw)
        self.corner_center = (position[0]+c*x-s*y, position[1]+s*x+c*y)
        self.turn_heading = wrap_angle(yaw+corner.outgoing_heading)
        self.corner_started, self.blocked_since = now, None
        self.state = 'rounding_corner'

    def _align_to_front_wall(self, observation, yaw, now):
        wall = observation.front_wall
        if wall is None or not math.radians(20) <= abs(wall.heading) <= math.radians(115):
            return self._wait(now, 'obstacle_without_clear_wall')
        self.state = 'aligning' if self.state == 'straight' else 'aligning_corner'
        self.blocked_since = now
        self.turn_heading = wrap_angle(yaw+wall.heading)
        return 0., 0.

    def _follow_line(self, wall):
        cfg = self.settings
        angular = 1.5*wall.heading - .75*(wall.distance-cfg.target_distance_m)
        limit = cfg.max_turn_rad_s
        return cfg.follow_speed_m_s, max(-limit, min(limit, angular))

    def _start_search(self, yaw, now):
        self.state = 'searching_right_wall'
        self.search_origin, self.search_started = yaw, now
        self.wall_seen_since = self.blocked_since = None
        return 0., -min(.24, self.settings.max_turn_rad_s)

    def _search_right_wall(self, observation, yaw, now):
        self.blocked_since = None
        if observation.right_wall is not None:
            if self.wall_seen_since is None:
                self.wall_seen_since = now
            elif now-self.wall_seen_since >= .35:
                self.state, self.blocked_since = 'following', None
                return 0., 0.
        else:
            self.wall_seen_since = None
        remaining = math.radians(self.settings.search_max_deg) - max(0., wrap_angle(self.search_origin-yaw))
        if now-self.search_started >= 15. or (self.wall_seen_since is None and remaining <= math.radians(2.)):
            self.state, self.failure = 'blocked', 'search_exhausted'
            return 0., 0.
        if self.wall_seen_since is not None:
            return 0., 0.
        return 0., -min(.24, self.settings.max_turn_rad_s, max(.08, 1.2*remaining))

    def command(self, observation, yaw, now, *, position=(0., 0.)):
        cfg = self.settings
        if self.state == 'blocked':
            return 0., 0.
        if observation.virtual_blocked:
            return self._wait(now, 'virtual_wall_too_close')
        if self.state == 'searching_right_wall':
            return self._search_right_wall(observation, yaw, now)
        if self.state == 'rounding_corner':
            return self._round_corner(observation, position, yaw, now)
        if self.state in ('aligning', 'aligning_corner'):
            if now-self.blocked_since >= cfg.alignment_timeout_sec:
                self.state, self.failure = 'blocked', 'alignment_timeout'
                return 0., 0.
            error = wrap_angle(self.turn_heading-yaw)
            if abs(error) > math.radians(7):
                return 0., max(-cfg.max_turn_rad_s, min(cfg.max_turn_rad_s, 1.3*error))
            if observation.right_wall is None:
                if self.state == 'aligning_corner':
                    return self._start_search(yaw, now)
                return 0., 0.
            self.state, self.blocked_since = 'following', None
        if self.state == 'straight':
            if observation.front_distance <= cfg.approach_distance_m:
                return self._align_to_front_wall(observation, yaw, now)
            self.blocked_since = None
            return cfg.approach_speed_m_s, 0.
        if observation.front_distance <= cfg.corner_distance_m:
            return self._align_to_front_wall(observation, yaw, now)
        corner = observation.outside_corner
        if corner is not None:
            self._start_corner(corner, position, yaw, now)
            return self._round_corner(observation, position, yaw, now)
        wall = observation.right_wall
        if wall is None:
            return self._start_search(yaw, now)
        self.blocked_since = None
        return self._follow_line(wall)
