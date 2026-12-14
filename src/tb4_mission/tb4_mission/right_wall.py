"""Drive straight to a wall, then track its line using the latest LiDAR scan."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .corner_diagonal import CornerDiagonal
from .leg_curve import LEG_PADDING_M, chair_leg_curves, row_front, supported_span
from .marker_geometry import rotate_vector
from .protrusion_exit import ProtrusionExit
from .protrusion_pass import ProtrusionPass
from .wall_perimeter import PerimeterBand


def wrap_angle(angle):
    return math.remainder(angle, math.tau)


@dataclass(frozen=True)
class WallSettings:
    approach_speed_m_s: float = .23
    follow_speed_m_s: float = .18
    straight_follow_speed_m_s: float = .23
    approach_distance_m: float = 1.05
    corner_distance_m: float = .92
    front_arc_start_distance_m: float = .96
    corner_standoff_m: float = .68
    protrusion_standoff_m: float = .78
    outside_min_distance_m: float = .58
    outside_max_distance_m: float = .66
    min_distance_m: float = .80
    max_distance_m: float = .92
    target_distance_m: float = .86
    max_turn_rad_s: float = .34
    inspection_turn_rad_s: float = .46
    tip_turn_rad_s: float = .60
    pass_right_margin_m: float = .02
    pass_max_shift_m: float = .10
    leg_gap_m: float = .55
    search_max_deg: float = 110.
    alignment_timeout_sec: float = 30.
    corner_view_budget_sec: float = 60.
    detection_range_m: float = 1.55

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
class ScanCorner:
    beam: int
    shape: str
    angle_deg: float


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
    passing_front_distance: float | None = None
    passing_clear: bool | None = None
    turn_front_distance: float | None = None
    passing_points: np.ndarray | None = field(default=None, repr=False, compare=False)
    scan_corners: tuple[ScanCorner, ...] = ()
    scan_stamp: int | None = None
    leg_boundary: tuple[WallSegment, ...] = ()  # Measured aisle-facing chair boundary.
    virtual_front: bool = False
    scan_map_pose: tuple | None = None
    leg_links: tuple[WallSegment, ...] = ()  # Physical gaps closed between measured feet.
    physical_outlines: tuple = field(default=(), repr=False, compare=False)
    mapped_rows: tuple = field(default=(), repr=False, compare=False)
    uneven_side: bool = False
    tracked_side: bool = False


def follows_survey_axis(heading, start_heading):
    """Survey both directions parallel to the selected wall axis."""
    return abs(math.cos(heading-start_heading)) >= math.cos(math.radians(25.))


def side_sweep(observation, state):
    """Choose rightward sweep and spacing from the current base-frame scan.

    A close foreground post can hide a whole marker from one station. Use
    overlapping views on both sides of it and include the receding wall.
    """
    if (state not in ('following', 'passing_straight') or not observation.rotation_clear
            or observation.virtual_blocked or observation.front_distance < .65):
        return None
    points = observation.passing_points
    if points is None or not len(points):
        return None
    x, y = points.T
    side = -y[(abs(x) < .65) & (y < -.15) & (y > -2.)]
    if len(side) < 3:
        return None
    gap = float(np.median(side))
    clutter = state == 'passing_straight' or np.min(side) < gap-.20
    # The camera sits 8 cm forward of the pivot. Shorten station spacing
    # when close to a wall, where adjacent paper-sized targets span more pixels.
    spacing = float(np.clip(1.25*(gap-.08), .70, 1.15))
    return (math.radians(125 if clutter else 115), min(.75, spacing) if clutter else spacing)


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

    count_during_turn: bool = False
    turn_gain: float = 1.5
    required_frames = 3

    @property
    def target_heading(self):
        return self.heading-self.angle

    def record_frame(self, stamp, yaw):
        accepting = self.phase == 'observing' or (self.count_during_turn and self.phase == 'turning')
        if (accepting and stamp >= self.capture_stamp and stamp > self.last_frame
                and abs(wrap_angle(self.target_heading-yaw)) <= math.radians(8.)):
            self.last_frame = stamp
            self.frames += 1

    def command(self, yaw, now, ros_time, *, stopped, clearance):
        if self.phase == 'settling' and stopped and clearance:
            self.phase = 'turning'
            if self.count_during_turn:
                self.capture_stamp = ros_time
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
            dwell = 0. if self.count_during_turn else .6
            if now-self.phase_started < 1.2 and (self.frames < self.required_frames or now-self.phase_started < dwell):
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
        return max(-self.rate, min(self.rate, self.turn_gain*error)) if clearance else 0.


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
        # Preserve the nominal 1/3 m return arc while scaling its traversal speed.
        return min(1./3., self.speed/self.rate)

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

    def nearest_point(self, point):
        direction = self.end-self.start
        progress = (point-self.start) @ direction / (direction @ direction)
        return self.start + np.clip(progress, 0., 1.)*direction

    def distance_to(self, point):
        return float(np.linalg.norm(point-self.nearest_point(point)))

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


class LegGuideMemory:
    """Keep a measured side span through brief gaps between scans."""

    def __init__(self):
        self.span = None
        self.stamp = None
        self.row_stamp = None
        self.rows = ()
        self.recent_feet = deque(maxlen=12)

    def tracked_edge(self, feet, pose, stamp, perimeter, max_gap, needed):
        """Keep compact perimeter returns in the map frame for two seconds."""
        history = self.recent_feet
        if not stamp or (history and stamp < history[-1][0]):
            history.clear()
            return None
        while history and stamp-history[0][0] > 2_000_000_000:
            history.popleft()
        if history and history[-1][0] == stamp:
            return None
        c, s = math.cos(pose[2]), math.sin(pose[2])
        axes = np.array([[c, -s], [s, c]])
        feet = feet[(abs(feet[:, 0]) <= .80) & (feet[:, 1] < -.20)]
        group = None
        if needed and history and len(feet) >= 2:
            older = (np.vstack([points for _, points in history])-pose[:2]) @ axes
            group = supported_span(feet, older, max_gap)
        if len(feet):
            history.append((stamp, feet @ axes.T + pose[:2]))
        if group is None or not all(_mapped_compact_return([p], perimeter.grid, pose) for p in group):
            return None
        edge = _segment(*row_front(group), virtual=True)
        if (edge is not None and edge.start[0] <= 0. <= edge.end[0]
                and abs(edge.line.heading) <= math.radians(30) and perimeter.supported_edges([edge], pose)):
            return edge
        return None

    def supported_rows(self, rows, pose, stamp, perimeter, hits):
        """Bridge a temporary SLAM merge, only while both sensors still agree."""
        if stamp is None or (self.row_stamp is not None and stamp < self.row_stamp):
            self.row_stamp, self.rows = None, ()
            return rows
        c, s = math.cos(pose[2]), math.sin(pose[2])
        axes = np.array([[c, -s], [s, c]])
        if rows:
            self.rows = tuple(feet@axes.T + pose[:2] for _, feet in rows)
            self.row_stamp = stamp
            return rows
        if self.row_stamp is None or stamp-self.row_stamp > 6_000_000_000:
            self.rows = ()
            return ()
        supported = []
        for feet in self.rows:
            local = (feet-pose[:2])@axes
            if (np.max(local[:, 1]) >= -.20 or not _row_visible(local, hits)
                    or not all(_mapped_compact_return([point], perimeter.grid, pose) for point in local)):
                continue
            edge = _segment(*row_front(local), virtual=True)
            if (edge is not None and abs(edge.line.heading) <= math.radians(30)
                    and perimeter.supported_edges([edge], pose)):
                supported.append((edge, local))
        return tuple(supported)

    def side(self, fresh, pose, stamp, perimeter):
        if stamp is None or perimeter is None or (self.stamp is not None and stamp < self.stamp):
            self.span = self.stamp = None
            return fresh
        if pose is None:
            # A late transform cannot erase the last good span, extend its
            # lifetime or make it usable without a pose for this scan.
            return fresh
        c, s = math.cos(pose[2]), math.sin(pose[2])
        axes = np.array([[c, -s], [s, c]])
        if self.span is not None and stamp-self.stamp <= 500_000_000:
            a, b = (self.span-pose[:2]) @ axes
            edge = _segment(a, b, virtual=True)
            if (edge is not None and edge.start[0] <= 0. <= edge.end[0] and max(a[1], b[1]) < -.10
                    and abs(edge.line.heading) <= math.radians(45)):
                # A deeper return seen through a gap cannot replace the front of
                # this row while its measured span still covers the robot's side.
                gap = edge.line.distance/math.cos(edge.line.heading)
                if ((fresh is None or fresh.line.distance/math.cos(fresh.line.heading) > gap+.05)
                        and perimeter.supported_edges([edge], pose)):
                    return edge
        self.span = None
        if fresh is not None and fresh.virtual:
            self.span = np.array([fresh.start, fresh.end]) @ axes.T + pose[:2]
        self.stamp = stamp
        return fresh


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


def _fitted_outlines(runs):
    for run in runs:
        if len(run) < 6:
            continue
        yield cv2.approxPolyDP(run.astype(np.float32), .035, False).reshape(-1, 2)


def _wall_segments(outlines):
    segments = []
    for outline in outlines:
        for a, b in zip(outline, outline[1:]):
            if np.linalg.norm(b-a) >= .20:
                segments.append(_segment(a, b))
    return segments


def _scan_corners(outlines, origin, points, beam_indices, max_distance):
    """Use adjacent measured faces in the same continuous scan return."""
    for outline in outlines:
        for a, vertex, b in zip(outline, outline[1:], outline[2:]):
            toward_laser = origin-vertex
            if np.linalg.norm(toward_laser) > max_distance:
                continue
            u, v = a-vertex, b-vertex
            lu, lv = np.linalg.norm(u), np.linalg.norm(v)
            if min(lu, lv) < .20:
                continue
            cosine = float((u@v)/(lu*lv))
            if abs(cosine) > math.sin(math.radians(15)):
                continue
            # For an exposed box corner both faces recede from the scanner.
            # At a room's inside corner the scanner lies between the two arms.
            projections = (toward_laser@u/lu, toward_laser@v/lv)
            shape = 'ambiguous'
            if max(projections) < 0.:
                shape = 'convex'
            elif min(projections) > 0.:
                shape = 'concave'
            nearest = np.argmin(np.sum((points-vertex)**2, axis=1))
            yield ScanCorner(int(beam_indices[nearest]), shape, math.degrees(math.acos(cosine)))


LEG_MAX_WIDTH_M = .24
MAPPED_LEG_MAX_WIDTH_M = .36


def bridge_chair_legs(legs, walls, max_gap):
    """Bridge neighboring compact returns across gaps too narrow for this route."""
    if not legs:
        return []
    centers = np.array([np.median(points, axis=0) for points in legs])
    separation = np.linalg.norm(centers[:, None]-centers[None, :], axis=2)
    links = []
    for i, points in enumerate(legs):
        for j in range(i+1, len(legs)):
            if separation[i, j] > max_gap+2*LEG_MAX_WIDTH_M:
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


def _mapped_compact_return(run, grid, pose):
    """Verify actual returns at the ends of a short cluster in the live map."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    pad = min(2, int(.08/grid.resolution))
    for dx, dy in (run if len(run) == 1 else (run[0], run[-1])):
        x, y = grid.world_to_cell(pose[0]+c*dx-s*dy, pose[1]+s*dx+c*dy)
        if not grid.inside(x, y) or not any(
                grid.data[row*grid.width+col] >= 65
                for row in range(max(0, y-pad), min(grid.height, y+pad+1))
                for col in range(max(0, x-pad), min(grid.width, x+pad+1))):
            return False
    return True


def leg_guide_segments(links, perimeter, pose):
    guides = []
    for a, b in chair_leg_curves(links):
        # A long straight guide can cross a bend in the perimeter band. Keep
        # only its supported stretches, leaving the central floor open.
        count = 1+max(1, math.ceil(2*math.dist(a, b)/perimeter.grid.resolution))
        stations = np.linspace(a, b, count)
        supported = perimeter.contains(stations, pose)
        transitions = np.flatnonzero(np.diff(np.r_[False, supported, False]))
        for start, stop in transitions.reshape(-1, 2):
            if stop-start >= 2:
                guides.append(_segment(stations[start], stations[stop-1], virtual=True))
    return guides


def _row_visible(group, hits):
    seen = np.any(np.sum((group[:, None]-hits)**2, axis=2) <= .16**2, axis=1)
    return seen.sum() >= 2 and np.ptp(group[seen, 0]) >= .25


def _side_chains(feet, max_gap):
    """Grow separate tracks for the aisle side and the feet behind it."""
    tracks = []
    for point in feet[np.lexsort((-feet[:, 1], feet[:, 0]))]:
        best, cost = None, math.inf
        for track in tracks:
            dx, dy = point-track[-1]
            if dx < .05 or dx*dx+dy*dy > max_gap**2 or abs(dy) > .24:
                continue
            # Prefer a continuation of this row to the next foot in x.
            width, rise = track[-1]-track[0]
            slope = rise/width if width >= .30 else 0.
            residual = abs(dy-dx*slope)
            if residual > .14+.16*dx:
                continue
            score = residual+.12*dx
            if score < cost:
                best, cost = track, score
        if best is None:
            tracks.append([point])
        else:
            best.append(point)
    for track in tracks:
        if len(track) >= 3:
            yield np.asarray(track)


def mapped_side_rows(perimeter, pose, hits, max_gap, detection_range_m=2.5):
    """Fit a finite aisle edge from SLAM feet corroborated by the current scan."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    local = (perimeter.feet-pose[:2]) @ np.array([[c, -s], [s, c]])
    x, y = local.T
    feet = local[(abs(x) <= 2.5) & (y < -.20) & (y > -min(2.5, detection_range_m+LEG_PADDING_M))]
    for group in _side_chains(feet, max_gap):
        if np.ptp(group[:, 0]) < .45:
            continue
        if not _row_visible(group, hits):
            continue
        edge = _segment(*row_front(group), virtual=True)
        if edge is None or abs(edge.line.heading) > math.radians(30):
            continue
        normal = np.array([-math.sin(edge.line.heading), math.cos(edge.line.heading)])
        if np.ptp(group@normal) <= .24 and perimeter.supported_edges([edge], pose):
            yield edge, group


def uneven_side_edge(points, perimeter, pose, clearance, detection_range):
    """Fit only a nearly continuous, uneven perimeter when individual faces fail."""
    x, y = points.T
    lateral = (abs(x) < .60) & (y < -.10) & (y >= -detection_range)
    if lateral.sum() < 10:
        return None
    # Take the closest return in each 10 cm bin: a dense background wall
    # must not outvote a nearer obstacle. Do not bridge missing central bins.
    bins = np.floor((x[lateral]+.60)*10).astype(int)
    depth = np.full(12, -np.inf)
    np.maximum.at(depth, bins.clip(0, 11), y[lateral])
    seen = np.flatnonzero(np.isfinite(depth))
    if len(seen) < 10 or not np.isfinite(depth[5:7]).all() or np.diff(seen).max() > 2:
        return None
    along = (seen-5.5)*.10
    lateral = depth[seen]
    dx = along-along.mean()
    slope = (dx @ lateral)/(dx @ dx)
    offset = lateral.mean()-slope*along.mean()
    errors = lateral-(slope*along+offset)
    if (abs(slope) > math.tan(math.radians(25)) or abs(errors).max() > .10
            or np.mean(errors**2) > .05**2 or -offset <= clearance):
        return None
    ends = along[[0, -1]]
    edge = _segment(*np.column_stack((ends, slope*ends+offset)), virtual=True)
    if edge.line.distance > clearance and perimeter.supported_edges([edge], pose):
        return edge
    return None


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


def _side_geometry(segments, target_distance, detection_range_m):
    """Track a nearby side face and accept right turns only at connected ends."""
    side_faces = [s for s in segments if abs(s.line.heading) <= math.radians(45) and
                  s.start[0] <= .45 and s.end[0] >= -.45 and .10 < s.line.distance <= detection_range_m]
    if not side_faces:
        return None, None
    side = min(side_faces, key=lambda s: abs(s.line.distance-target_distance) +
               max(float(s.start[0]), float(-s.end[0]), 0.) +
               (.15*abs(s.line.heading) if s.virtual else 0.))
    if not side.virtual:
        # A nearer connected row directly alongside the base hides the wall
        # behind it, even when that farther wall is at the nominal standoff.
        hidden_at = side.line.distance/math.cos(side.line.heading)
        in_front = [s for s in side_faces if s.virtual and s.start[0] <= 0. <= s.end[0]
                    and s.line.distance/math.cos(s.line.heading) < hidden_at]
        if in_front:
            side = min(in_front, key=lambda s: s.line.distance/math.cos(s.line.heading))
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


def _wall_line(runs, anchor):
    """Fit a physical face using only the continuous return containing the hit."""
    for run in runs:
        if len(run) >= 6:
            distance_sq = np.sum((run-anchor)**2, axis=1)
            if np.any(distance_sq == 0.):
                nearby = run[distance_sq <= .42**2]
                break
    else:
        return None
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


def observe_walls(scan, translation, rotation, robot_radius, target_distance, leg_gap=.55, *, pass_right_margin=None,
                  record_corners=False, corner_range_m=2.5, detection_range_m=WallSettings.detection_range_m,
                  follow_obstacle_rows=False, grid=None, scan_map_pose=None, perimeter=None, guide_memory=None):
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
    beam_indices = np.flatnonzero(finite)
    runs = _scan_runs(points, beam_indices, len(ranges), scan.angle_increment)
    outlines = list(_fitted_outlines(runs))
    segments = _wall_segments(outlines)
    corners = tuple(_scan_corners(outlines, np.asarray(translation[:2]), points, beam_indices,
                                  corner_range_m)) if record_corners else ()
    legs = []
    for run in runs:
        width = np.linalg.norm(np.ptp(run, axis=0))
        if width > (MAPPED_LEG_MAX_WIDTH_M if follow_obstacle_rows else LEG_MAX_WIDTH_M) or np.min(np.linalg.norm(run, axis=1)) > 2.5:
            continue
        if len(run) >= 2 and width <= LEG_MAX_WIDTH_M:
            legs.append(run)
        elif (follow_obstacle_rows and grid is not None and scan_map_pose is not None
              and _mapped_compact_return(run, grid, scan_map_pose)):
            legs.append(run)
    links, guides = [], []
    wall_feet = np.empty((0, 2))
    if legs and scan_map_pose is not None and grid is not None:
        if perimeter is None:
            perimeter = PerimeterBand(grid)
        centers = np.array([np.median(run, axis=0) for run in legs])
        supported = perimeter.contains(centers, scan_map_pose)
        wall_feet = centers[supported]
        wall_legs = [leg for leg, keep in zip(legs, supported) if keep]
        links = bridge_chair_legs(wall_legs, segments, leg_gap)
        links = perimeter.supported_edges(links, scan_map_pose)
        guides = leg_guide_segments(links, perimeter, scan_map_pose)
    x, y = points.T
    front = points[(x > 0.) & (np.abs(y) <= robot_radius+.06)]
    right = points[(y < -.10) & (y >= -detection_range_m) & (np.abs(x) <= .45)]
    front_wall = None
    anchor = None
    side, outside_corner = _side_geometry(segments+guides, target_distance, detection_range_m)
    right_wall = side.line if side is not None else None
    protruding_side = side is not None and _protruding_face(side, segments)
    front_distance = math.inf
    if len(front):
        anchor = front[np.argmin(front[:, 0])]
        front_distance = float(anchor[0])
        front_wall = _wall_line(runs, anchor)
        if front_wall is None and segments:
            nearest = min(segments, key=lambda s: s.distance_to(anchor))
            if nearest.distance_to(anchor) <= .05:
                front_wall = nearest.line
    passing_front = passing_clear = turn_front = None
    if pass_right_margin is not None:
        # Only the right edge of a translating robot can pass closer. Keep
        # the full forward stop distance and all virtual chair-leg boundaries.
        width = robot_radius+min(pass_right_margin, .06)
        passing_front = float(np.min(x[(x > 0.) & (y >= -width) & (y <= robot_radius+.06)], initial=math.inf))
        # Keep the middle and left side of the forward stop zone for a
        # leftward pass. Right-side returns are checked along the actual arc.
        turn_front = float(np.min(x[(x > 0.) & (y >= -robot_radius/2) & (y <= robot_radius+.06)], initial=math.inf))
        passing_clear = not np.any((x*x+y*y <= (robot_radius+.06)**2) & (y >= -width))
    virtual_front = False
    for edge in guides:
        distance = edge.front_distance(robot_radius+.06)
        if passing_front is not None:
            passing_front = min(passing_front, distance)
            turn_front = min(turn_front, distance)
        if distance < front_distance:
            front_distance, front_wall, virtual_front = distance, edge.line, True
    if right_wall is None and len(right):
        reference = np.array([0., -target_distance])
        for index in np.argsort(np.linalg.norm(right-reference, axis=1))[:8]:
            candidate = _wall_line(runs, right[index])
            if (candidate is not None and .10 < candidate.distance <= detection_range_m
                    and abs(candidate.heading) <= math.radians(45)):
                right_wall = candidate
                break
    links_close = any(link.distance_to((0., 0.)) <= robot_radius+.04 for link in links)
    virtual_blocked = links_close or any(edge.distance_to((0., 0.)) <= robot_radius+.04 for edge in guides)
    rotation_clear = not links_close and not np.any(x*x+y*y <= (robot_radius+.06)**2)
    stamp = scan.header.stamp if hasattr(scan, 'header') else None
    stamp_ns = stamp.sec*10**9+stamp.nanosec if stamp is not None else None
    mapped_rows = ()
    if follow_obstacle_rows and grid is not None and scan_map_pose is not None:
        if perimeter is None:
            perimeter = PerimeterBand(grid)
        mapped_rows = tuple(mapped_side_rows(perimeter, scan_map_pose, points, leg_gap, detection_range_m))
        if guide_memory is not None:
            mapped_rows = guide_memory.supported_rows(mapped_rows, scan_map_pose, stamp_ns, perimeter, points)
        # A map estimate is only a lateral steering reference. Do not replace
        # physical corner evidence, obstacle checks or the occupancy grid.
        for edge, _ in mapped_rows:
            if outside_corner is not None or not edge.start[0] <= 0. <= edge.end[0]:
                continue
            gap = edge.line.distance/math.cos(edge.line.heading)
            if (robot_radius+.06 < gap <= detection_range_m and
                    (right_wall is None or gap < right_wall.distance/math.cos(right_wall.heading))):
                side, right_wall, protruding_side = edge, edge.line, False
    if guide_memory is not None:
        remembered = guide_memory.side(side, scan_map_pose, stamp_ns, perimeter)
        if (remembered is not None and remembered is not side and remembered.line.distance <= detection_range_m
                and (side is not None or right_wall is None or
                     remembered.line.distance/math.cos(remembered.line.heading) <
                     right_wall.distance/math.cos(right_wall.heading))):
            side, right_wall = remembered, remembered.line
            outside_corner, protruding_side = None, False
    # Neither fallback feeds the front, clearance or box evidence. The tracked
    # span must still be supported on both sides of the base in this scan.
    tracked_side = False
    if (follow_obstacle_rows and guide_memory is not None
            and perimeter is not None and scan_map_pose is not None):
        edge = guide_memory.tracked_edge(wall_feet, scan_map_pose, stamp_ns, perimeter, leg_gap,
                                         right_wall is None and outside_corner is None)
        if edge is not None:
            gap = edge.line.distance/math.cos(edge.line.heading)
            nearer = (abs(x) <= .45) & (y < -.10) & (y > x*math.tan(edge.line.heading)-gap)
            if robot_radius+.06 < edge.line.distance and gap <= detection_range_m and not np.any(nearer):
                side, right_wall, tracked_side = edge, edge.line, True
    uneven_side = False
    if (follow_obstacle_rows and right_wall is None and outside_corner is None
            and perimeter is not None and scan_map_pose is not None):
        edge = uneven_side_edge(points, perimeter, scan_map_pose, robot_radius+.06, detection_range_m)
        if edge is not None:
            side, right_wall, uneven_side = edge, edge.line, True
    return WallObservation(front_distance, front_wall, right_wall, outside_corner, len(links), virtual_blocked,
                           rotation_clear, protruding_side, side is not None and side.virtual, tuple(segments),
                           passing_front, passing_clear, turn_front, points if pass_right_margin is not None else None,
                           corners, stamp_ns, tuple(guides),
                           virtual_front, tuple(scan_map_pose) if scan_map_pose is not None else None, tuple(links),
                           tuple(outlines), mapped_rows, uneven_side, tracked_side)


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
        self.protrusion_exit = None
        self.diagonal = None
        self.last_diagonal_vertex = None
        self.diagonal_right_exit = False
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
            speed = min(.11, .4*abs(turn), abs(turn)*radius)
        return speed, turn

    def _tracked_view_gap(self, wall, position, heading):
        if self.close_face is None or wall is None:
            return None
        x, y, previous_heading, view_gap = self.close_face
        predicted_gap = -math.sin(heading)*(position[0]-x)+math.cos(heading)*(position[1]-y)
        if (abs(wrap_angle(heading-previous_heading)) > math.radians(20)
                or abs(predicted_gap-wall.distance) > .14):
            self.close_face = None
            return None
        return view_gap

    def _follow_line(self, wall, front_distance, position, yaw, *, protruding=False):
        cfg = self.settings
        lower, upper = cfg.min_distance_m, cfg.max_distance_m
        heading = yaw+wall.heading
        nx, ny = -math.sin(heading), math.cos(heading)
        view_gap = self._tracked_view_gap(wall, position, heading)
        if protruding or self.close_face is not None:
            # Track the physical face in odometry even when its ends leave the scan.
            self.close_face = (position[0]-nx*wall.distance, position[1]-ny*wall.distance, heading, view_gap)
            lower, upper = cfg.outside_min_distance_m, cfg.outside_max_distance_m
            if view_gap is not None:
                lower, upper = max(lower, view_gap-.04), max(upper, view_gap+.04)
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
        return 0., -min(.28, self.settings.max_turn_rad_s)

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
        return 0., -min(.28, self.settings.max_turn_rad_s, max(.08, 1.2*remaining))

    def command(self, observation, yaw, now, *, position=(0., 0.), grid=None, map_pose=None, robot_radius=.22,
                stopped=False, ros_time=None, camera_mount=(0., 0., 0.)):
        cfg = self.settings
        if self.state == 'blocked':
            return 0., 0.
        if observation.virtual_blocked:
            return self._wait(now, 'virtual_wall_too_close')
        if not observation.rotation_clear:
            return self._wait(now, 'wall_footprint_obstructed')
        self.pass_completed = False
        self.diagonal_right_exit = False
        if self.last_diagonal_vertex is not None and math.dist(position, self.last_diagonal_vertex) > 2.5:
            self.last_diagonal_vertex = None
        if self.last_pass_tip is not None and map_pose is not None and math.dist(map_pose[:2], self.last_pass_tip) > 2.5:
            self.last_pass_tip = None
        if self.state == 'following' and grid is not None and map_pose is not None:
            self.protrusion_pass = ProtrusionPass.approach(
                observation, map_pose, grid, robot_radius, now, cfg.protrusion_standoff_m)
            if (self.protrusion_pass is not None and self.last_pass_tip is not None
                    and math.dist(self.protrusion_pass.tip, self.last_pass_tip) < .55):
                self.protrusion_pass = None
            if self.protrusion_pass is not None:
                self.last_pass_tip = tuple(self.protrusion_pass.tip)
                self.close_face = self.blocked_since = None
                self.state = 'approaching_protrusion'
        if self.state == 'following' and grid is not None and map_pose is not None:
            wall = observation.right_wall
            approach_gap = self._tracked_view_gap(wall, position, yaw+wall.heading) if wall is not None else None
            self.protrusion_exit = ProtrusionExit.plan(observation, position, yaw, map_pose, grid, robot_radius,
                                                       now, tracked=approach_gap is not None)
            if self.protrusion_exit is not None:
                self.close_face = self.blocked_since = None
            else:
                self.diagonal = CornerDiagonal.plan(observation, position, yaw, map_pose, grid, robot_radius,
                                                    cfg, now, self.last_diagonal_vertex, approach_gap)
                if self.diagonal is not None:
                    self.last_diagonal_vertex = self.diagonal.vertex
                    self.state = 'following_diagonal'
                    self.close_face = self.blocked_since = None
        if self.protrusion_exit is not None:
            route = self.protrusion_exit
            self.blocked_since = None
            command = route.command(observation, position, yaw, map_pose, grid, robot_radius, cfg, now,
                                    stopped, now if ros_time is None else ros_time, camera_mount)
            self.state = route.phase
            if route.failure:
                self.state, self.failure = 'blocked', route.failure
            elif route.complete:
                self.protrusion_exit = None
                self.state = 'following'
                if observation.front_distance > cfg.front_arc_start_distance_m:
                    return self._follow_line(observation.right_wall, observation.front_distance, position, yaw)
            return command
        if self.diagonal is not None:
            self.blocked_since = None
            command = self.diagonal.command(observation, position, yaw, map_pose, grid, robot_radius, cfg, now)
            if command is not None:
                return command
            self.diagonal_right_exit = self.diagonal.complete and self.diagonal.clockwise
            self.diagonal = None
            self.state = 'following'
            return 0., 0.
        if self.protrusion_pass is not None:
            manoeuvre = self.protrusion_pass
            command = manoeuvre.step(observation, map_pose, grid, robot_radius, cfg, now)
            if command is not None:
                self.blocked_since = None
                self.state = 'passing_protrusion' if manoeuvre.exit_heading is not None else 'approaching_protrusion'
                return command
            self.protrusion_pass = None
            self.state = 'following'
            self.pass_completed = manoeuvre.complete
            if manoeuvre.complete:
                # Anchor the measured viewing face in odometry even if it briefly
                # leaves the scan during handoff. Other faces use their usual band.
                heading = yaw+wrap_angle(manoeuvre.exit_heading-map_pose[2])
                normal = np.array((-math.sin(manoeuvre.exit_heading), math.cos(manoeuvre.exit_heading)))
                gap = manoeuvre.exit_gap+np.dot(np.asarray(map_pose[:2])-manoeuvre.path[-1], normal)
                self.close_face = (position[0]+math.sin(heading)*gap, position[1]-math.cos(heading)*gap,
                                   heading, manoeuvre.exit_gap)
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
            spare = observation.front_distance-cfg.approach_distance_m
            return min(cfg.approach_speed_m_s, cfg.follow_speed_m_s+.3*spare), 0.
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
