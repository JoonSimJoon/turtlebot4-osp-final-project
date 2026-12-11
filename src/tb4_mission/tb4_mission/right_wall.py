"""Drive straight to a wall, then track its line using the latest LiDAR scan."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .marker_geometry import rotate_vector
from .protrusion_pass import ProtrusionPass


def wrap_angle(angle):
    return math.remainder(angle, math.tau)


@dataclass(frozen=True)
class WallSettings:
    approach_speed_m_s: float = .20
    follow_speed_m_s: float = .14
    straight_follow_speed_m_s: float = .20
    approach_distance_m: float = .85
    corner_distance_m: float = .72
    front_arc_start_distance_m: float = .76
    corner_standoff_m: float = .48
    outside_min_distance_m: float = .38
    outside_max_distance_m: float = .46
    min_distance_m: float = .60
    max_distance_m: float = .72
    target_distance_m: float = .66
    max_turn_rad_s: float = .30
    leg_gap_m: float = .55
    search_max_deg: float = 110.
    alignment_timeout_sec: float = 30.
    corner_view_budget_sec: float = 60.

    def __post_init__(self):
        if not all(math.isfinite(value) and value > 0. for value in vars(self).values()):
            raise ValueError('Right-wall settings must be finite and positive')
        if self.min_distance_m >= self.max_distance_m:
            raise ValueError('Minimum wall distance must be smaller than maximum wall distance')
        if not self.outside_min_distance_m < self.outside_max_distance_m <= self.min_distance_m:
            raise ValueError('Outside corner band must be ordered and within straight wall spacing')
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
    rotation_clear: bool = True
    protruding_side: bool = False
    virtual_side: bool = False
    physical_faces: tuple[WallSegment, ...] = ()


@dataclass
class CornerCameraView:
    """Look right from a standstill and restore the odometry heading."""
    heading: float
    angle: float
    rate: float
    started: float
    phase: str = 'settling'
    capture_stamp: float = math.inf
    last_frame: float = -math.inf
    frames: int = 0
    phase_started: float = 0.

    required_frames = 3

    @property
    def target_heading(self):
        return self.heading-self.angle

    def record_frame(self, stamp, yaw):
        if (self.phase == 'observing' and stamp >= self.capture_stamp and stamp > self.last_frame
                and abs(wrap_angle(self.target_heading-yaw)) <= math.radians(8.)):
            self.last_frame = stamp
            self.frames += 1

    def command(self, yaw, now, ros_time, *, stopped, clearance):
        if self.phase == 'settling' and stopped and clearance:
            self.phase = 'turning'
        if self.phase in ('settling', 'turning') and now-self.started >= self.angle/self.rate+3.:
            self.phase, self.phase_started = 'returning', now
        if self.phase == 'settling':
            return 0.
        if self.phase == 'turning':
            error = wrap_angle(self.target_heading-yaw)
            if abs(error) <= math.radians(4.):
                if stopped:
                    self.phase, self.phase_started = 'observing', now
                    self.capture_stamp = ros_time
                return 0.
        elif self.phase == 'observing':
            if now-self.phase_started < 1.2 and (self.frames < self.required_frames or now-self.phase_started < .6):
                return 0.
            self.phase, self.phase_started = 'returning', now
            return 0.
        elif self.phase == 'returning':
            error = wrap_angle(self.heading-yaw)
            if stopped and abs(error) <= math.radians(4.):
                self.phase = 'complete'
                return 0.
            if now-self.phase_started >= self.angle/self.rate+3.:
                self.phase = 'blocked'
                return 0.
            if abs(error) <= math.radians(4.):
                return 0.
        else:
            return 0.
        return max(-self.rate, min(self.rate, 1.5*error)) if clearance else 0.


@dataclass
class RecessInspection:
    """Look back from the mouth of the recess, then drive an arc to rejoin the wall."""
    origin: tuple
    heading: float
    lead: float
    angle: float
    rate: float
    speed: float
    started: float
    patches: frozenset = frozenset()
    phase: str = 'lead_in'
    adjusted_entry: bool = False
    camera: CornerCameraView | None = None
    camera_seconds: float = 0.
    rejoin_started: float = 0.
    blocked_since: float | None = None
    paused_seconds: float = 0.
    failure: str | None = None

    def resume(self, now, pause_started, ros_time):
        self.paused_seconds += now-pause_started
        if self.camera is not None and self.camera.phase == 'observing':
            self.camera.capture_stamp = ros_time
            self.camera.frames = 0
            self.camera.phase_started = now-self.paused_seconds

    def elapsed(self, now):
        return now-self.started-self.paused_seconds

    @property
    def return_radius(self):
        return min(.10, self.speed)/self.rate

    def record_frame(self, stamp, yaw):
        if self.phase == 'photographing':
            self.camera.record_frame(stamp, yaw)

    def remaining_drive(self, position):
        if self.phase != 'lead_in':
            return 0.
        dx, dy = position[0]-self.origin[0], position[1]-self.origin[1]
        return self.lead-dx*math.cos(self.heading)-dy*math.sin(self.heading)

    def _rejoin(self, now, failure=None):
        self.phase, self.rejoin_started = 'rejoining', now
        self.failure = failure

    def _turn(self, error):
        return max(-self.rate, min(self.rate, 1.5*error))

    def command(self, position, yaw, now, ros_time, *, linear_stopped, stopped, rotation_clear, drive_clear):
        now -= self.paused_seconds
        tolerance = math.radians(4.)
        if self.phase == 'lead_in':
            if now-self.started > self.lead/self.speed+6.:
                self._rejoin(now, 'lead_timeout')
                return 0., 0.
            if self.remaining_drive(position) <= .035:
                if stopped:
                    self.phase = 'photographing'
                    self.camera = CornerCameraView(self.heading, self.angle, self.rate, now)
                return 0., 0.
            x, y = self.origin
            heading, length = self.heading, self.lead
            error = wrap_angle(math.atan2(y+length*math.sin(heading)-position[1],
                                          x+length*math.cos(heading)-position[0])-yaw)
            if abs(error) > tolerance:
                return 0., self._turn(error) if linear_stopped and rotation_clear else 0.
            if not drive_clear:
                if self.blocked_since is None:
                    self.blocked_since = now
                elif now-self.blocked_since >= 2.:
                    self._rejoin(now, 'entry_obstructed')
                return 0., 0.
            self.blocked_since = None
            speed = min(self.speed, max(.045, self.remaining_drive(position)))
            return speed, self._turn(error)
        if self.phase == 'photographing':
            turn = self.camera.command(yaw, now, ros_time, stopped=stopped, clearance=rotation_clear)
            if self.camera.phase == 'returning':
                self.camera_seconds = now-self.camera.started
                failure = 'insufficient_camera_frames' if self.camera.frames < self.camera.required_frames else None
                self._rejoin(now, failure)
                return 0., 0.
            return 0., turn
        if self.phase == 'rejoining':
            error = wrap_angle(self.heading-yaw)
            if abs(error) <= tolerance and stopped:
                self.phase = 'complete'
            elif now-self.rejoin_started >= self.angle/self.rate+4.:
                self.phase = 'blocked'
                self.failure = 'travel_heading_not_restored'
            elif abs(error) > tolerance and rotation_clear:
                turn = self._turn(error)
                speed = self.return_radius*turn if self.camera is not None and drive_clear and turn > 0. else 0.
                return speed, turn
        return 0., 0.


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


def _protruding_face(side, segments):
    """Look for a parallel wall set back beyond either end of a physical face."""
    if side.virtual:
        return False
    c, s = math.cos(side.line.heading), math.sin(side.line.heading)
    for other in segments:
        if other.virtual or abs(wrap_angle(other.line.heading-side.line.heading)) > math.radians(15):
            continue
        for end, near, far, sign in ((side.end, other.start, other.end, 1.),
                                     (side.start, other.end, other.start, -1.)):
            dx, dy = near-end
            setback = s*dx-c*dy
            beyond_end = sign * np.dot(far-end, (c, s))
            if .18 <= setback <= 1.5 and abs(c*dx+s*dy) <= .35 and beyond_end >= .25:
                return True
    return False


def _side_geometry(segments, target_distance):
    """Track a nearby side face and accept right turns only at connected ends."""
    side_faces = [s for s in segments if abs(s.line.heading) <= math.radians(45) and
                  s.start[0] <= .45 and s.end[0] >= -.45 and .10 < s.line.distance <= 1.55]
    if not side_faces:
        return None, None
    side = min(side_faces, key=lambda s: abs(s.line.distance-target_distance) +
               max(float(s.start[0]), float(-s.end[0]), 0.) +
               (.15*abs(s.line.heading) if s.virtual else 0.))
    if side.virtual or not -.45 <= side.end[0] <= .32 or side.end[1] >= -.20:
        return side, None
    for outgoing in segments:
        bend = wrap_angle(outgoing.line.heading-side.line.heading)
        if outgoing.virtual or not math.radians(-125) <= bend <= math.radians(-35):
            continue
        # Short returns right at the tip can be dropped during line fitting.
        # Intersect the two measured faces only within a few grid cells of both ends.
        delta = outgoing.start-side.end
        if np.linalg.norm(delta) > .23:
            continue
        h = outgoing.line.heading
        along = (delta[0]*math.sin(h)-delta[1]*math.cos(h))/math.sin(bend)
        vertex = side.end+along*np.array([math.cos(side.line.heading), math.sin(side.line.heading)])
        if (abs(along) <= .21 and np.linalg.norm(vertex-outgoing.start) <= .21
                and -.38 <= vertex[0] <= .12):
            return side, WallCorner(tuple(vertex), h)
    return side, None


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
    side, outside_corner = _side_geometry(segments+rounded, target_distance)
    right_wall = side.line if side is not None else None
    protruding_side = side is not None and _protruding_face(side, segments)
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
    rotation_clear = not virtual_blocked and not np.any(x*x+y*y <= (robot_radius+.06)**2)
    return WallObservation(front_distance, front_wall, right_wall, outside_corner, len(links), virtual_blocked,
                           rotation_clear, protruding_side, side is not None and side.virtual, tuple(segments))


class RightWallFollower:
    def __init__(self, settings):
        self.settings = settings
        self.state = 'straight'
        self.turn_heading = None
        self.blocked_since = None
        self.failure = None
        self.corner_center = None
        self.corner_started = None
        self.close_face = None
        self.protrusion_pass = None
        self.last_pass_tip = None
        self.pass_completed = False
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
        outgoing_visible = (wall is not None and
                            abs(wrap_angle(wall.heading-heading_error)) <= math.radians(15))
        # When space permits, finish looking slightly into the new face.
        # At the inner edge of the band, transfer to line control immediately.
        look_into_face = (outgoing_visible and wall.distance > cfg.outside_min_distance_m+.06
                          and observation.front_distance > cfg.corner_distance_m+.06)
        release_angle = math.radians(8 if look_into_face else -12)
        if outgoing_visible and heading_error >= release_angle:
            self.state = 'following'
            self.blocked_since = None
            return self._follow_line(wall, observation.front_distance, position, yaw,
                                     protruding=not observation.virtual_side)
        if wall is None and heading_error >= 0.:
            return self._start_search(yaw, now)
        if not outgoing_visible and heading_error > math.radians(5):
            return self._wait(now, 'corner_exit_not_visible')
        self.blocked_since = None
        dx, dy = self.corner_center[0]-position[0], self.corner_center[1]-position[1]
        radius = math.hypot(dx, dy)
        tangent = wrap_angle(math.atan2(dy, dx)+math.pi/2-yaw)
        if abs(tangent) >= math.radians(60):
            self.state, self.failure = 'blocked', 'corner_heading_out_of_range'
            return 0., 0.
        target = (cfg.outside_min_distance_m+cfg.outside_max_distance_m)/2
        speed = min(cfg.follow_speed_m_s*.8, .80*cfg.max_turn_rad_s*target)
        if look_into_face and heading_error >= -math.radians(25):
            # Continue advancing slowly while bringing the short outgoing face
            # into the forward camera before a subsequent inside turn hides it.
            return min(speed, .06), -cfg.max_turn_rad_s
        angular = -speed/target - 1.5*(radius-target) + 1.5*tangent
        return speed, max(-cfg.max_turn_rad_s, min(cfg.max_turn_rad_s, angular))

    def _corner_clearance(self):
        return max(.42, .65*self.settings.corner_distance_m)

    def _start_corner(self, corner, position, yaw, now):
        x, y = corner.vertex
        c, s = math.cos(yaw), math.sin(yaw)
        self.corner_center = (position[0]+c*x-s*y, position[1]+s*x+c*y)
        self.turn_heading = wrap_angle(yaw+corner.outgoing_heading)
        self.corner_started, self.blocked_since = now, None
        self.close_face = None
        self.state = 'rounding_corner'

    @staticmethod
    def _front_wall_can_turn(wall):
        return wall is not None and math.radians(20) <= abs(wall.heading) <= math.radians(115)

    def _align_to_front_wall(self, observation, yaw, now):
        wall = observation.front_wall
        if not self._front_wall_can_turn(wall):
            return self._wait(now, 'obstacle_without_clear_wall')
        self.close_face = None
        self.state = 'aligning' if self.state == 'straight' else 'aligning_corner'
        self.blocked_since = now
        self.turn_heading = wrap_angle(yaw+wall.heading)
        if self.state == 'aligning_corner':
            return self._alignment_command(observation, wall.heading)
        return 0., 0.

    def _alignment_command(self, observation, heading_error):
        cfg = self.settings
        turn = max(-cfg.max_turn_rad_s, min(cfg.max_turn_rad_s, 1.3*heading_error))
        speed = 0.
        if self.state == 'aligning_corner':
            # Keep the arc radius within the space available before the wall.
            radius = max(0., observation.front_distance-cfg.corner_standoff_m)
            speed = min(.10, .4*abs(turn), abs(turn)*radius)
        return speed, turn

    def _follow_line(self, wall, front_distance, position, yaw, *, protruding=False):
        cfg = self.settings
        lower, upper = cfg.min_distance_m, cfg.max_distance_m
        heading = yaw+wall.heading
        nx, ny = -math.sin(heading), math.cos(heading)
        if self.close_face is not None:
            x, y, previous_heading = self.close_face
            predicted_gap = nx*(position[0]-x)+ny*(position[1]-y)
            if (abs(wrap_angle(heading-previous_heading)) > math.radians(20)
                    or abs(predicted_gap-wall.distance) > .14):
                self.close_face = None
        if protruding or self.close_face is not None:
            # Track the physical face in odometry even when its ends leave the scan.
            self.close_face = (position[0]-nx*wall.distance, position[1]-ny*wall.distance, heading)
            lower, upper = cfg.outside_min_distance_m, cfg.outside_max_distance_m
        gap_error = wall.distance-max(lower, min(upper, wall.distance))
        correction = math.atan2(gap_error, .55)
        correction = max(-math.radians(24.), min(math.radians(24.), correction))
        turn = 1.5*(wall.heading-correction)
        turn = max(-cfg.max_turn_rad_s, min(cfg.max_turn_rad_s, turn))
        demand = max(abs(turn)/cfg.max_turn_rad_s, abs(gap_error)/.24,
                     (cfg.front_arc_start_distance_m+.30-front_distance)/.30)
        cruise = max(cfg.follow_speed_m_s, cfg.straight_follow_speed_m_s)
        speed = cruise-(cruise-cfg.follow_speed_m_s)*min(1., demand)
        return speed, turn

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

    def command(self, observation, yaw, now, *, position=(0., 0.), grid=None, map_pose=None, robot_radius=.22,
                camera_half_fov=math.radians(28.)):
        cfg = self.settings
        if self.state == 'blocked':
            return 0., 0.
        if observation.virtual_blocked:
            return self._wait(now, 'virtual_wall_too_close')
        if not observation.rotation_clear:
            return self._wait(now, 'wall_footprint_obstructed')
        self.pass_completed = False
        if self.last_pass_tip is not None and map_pose is not None and math.dist(map_pose[:2], self.last_pass_tip) > 2.5:
            self.last_pass_tip = None
        if self.state == 'following' and grid is not None and map_pose is not None:
            self.protrusion_pass = ProtrusionPass.approach(observation, map_pose, grid, robot_radius, now, camera_half_fov)
            if (self.protrusion_pass is not None and self.last_pass_tip is not None
                    and math.dist(self.protrusion_pass.tip, self.last_pass_tip) < .55):
                self.protrusion_pass = None
            if self.protrusion_pass is not None:
                self.last_pass_tip = tuple(self.protrusion_pass.tip)
                self.close_face = self.blocked_since = None
                self.state = 'approaching_protrusion'
        if self.protrusion_pass is not None:
            manoeuvre = self.protrusion_pass
            command = manoeuvre.step(observation, map_pose, grid, robot_radius, cfg, now)
            if command is not None:
                self.blocked_since = None
                self.state = 'viewing_protrusion' if manoeuvre.viewing else 'approaching_protrusion'
                return command
            self.protrusion_pass = None
            self.state = 'following'
            self.pass_completed = manoeuvre.complete
            if (manoeuvre.complete and observation.right_wall is not None and not observation.virtual_side
                    and observation.front_distance > cfg.front_arc_start_distance_m):
                return self._follow_line(observation.right_wall, observation.front_distance, position, yaw,
                                         protruding=True)
            return 0., 0.
        if self.state == 'searching_right_wall':
            return self._search_right_wall(observation, yaw, now)
        if self.state == 'rounding_corner':
            return self._round_corner(observation, position, yaw, now)
        if self.state in ('aligning', 'aligning_corner'):
            if now-self.blocked_since >= cfg.alignment_timeout_sec:
                self.state, self.failure = 'blocked', 'alignment_timeout'
                return 0., 0.
            error = wrap_angle(self.turn_heading-yaw)
            if (self.state == 'aligning_corner' and abs(error) <= math.radians(20)
                    and observation.outside_corner is not None and observation.front_distance > cfg.corner_distance_m):
                self._start_corner(observation.outside_corner, position, yaw, now)
                return self._round_corner(observation, position, yaw, now)
            if abs(error) > math.radians(7):
                return self._alignment_command(observation, error)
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
        if (observation.front_distance <= cfg.corner_distance_m
                or (observation.front_distance <= cfg.front_arc_start_distance_m
                    and self._front_wall_can_turn(observation.front_wall))):
            return self._align_to_front_wall(observation, yaw, now)
        corner = observation.outside_corner
        if corner is not None:
            self._start_corner(corner, position, yaw, now)
            return self._round_corner(observation, position, yaw, now)
        wall = observation.right_wall
        if wall is None:
            return self._start_search(yaw, now)
        self.blocked_since = None
        if observation.virtual_side:
            self.close_face = None
        return self._follow_line(wall, observation.front_distance, position, yaw,
                                 protruding=observation.protruding_side)
