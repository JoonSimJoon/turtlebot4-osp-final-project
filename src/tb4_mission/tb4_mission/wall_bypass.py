"""Keep a measured wall as the reference while passing a nearer scan outline."""
from dataclasses import dataclass
from collections import deque
import math

import cv2
import numpy as np

from .box_route import BoxRouteGrid
from .corner_diagonal import rotation
from .right_wall import MAPPED_LEG_MAX_WIDTH_M
from .surface_navigation import SURFACE_MARGIN_M


def linked_row_return(obs, pos, yaw, origin, axes, low, high, leg_gap):
    """Test the actual bypass target in the incoming wall frame."""
    base = rotation(yaw)
    if max(high-low) > MAPPED_LEG_MAX_WIDTH_M:
        length, depth = high-low
        if length > 1.50 or depth > .24:
            return False
        # A merged scan can be long along the wall. Require several separate
        # returns spread across the candidate, not just one nearby chair foot.
        def aligned(guide, feet):
            direction = (base@(guide.end-guide.start))@axes
            if abs(direction[0]) < .35 or abs(direction[1]) > .47*abs(direction[0]):
                return False
            local = (feet@base.T + pos-origin)@axes
            inside = np.all((local >= low-.10) & (local <= high+.10), axis=1)
            hits = local[inside]
            if len(hits) < 3 or np.ptp(hits[:, 1]) > .24:
                return False
            stations = np.sort(hits[:, 0])
            return (np.ptp(stations) >= max(.30, .55*length)
                    and np.max(np.diff(stations)) <= leg_gap)

        if any(aligned(edge, feet) for edge, feet in obs.mapped_rows):
            return True
        for guide in obs.leg_boundary:
            feet = {tuple(p) for link in obs.leg_links for p in (link.start, link.end)
                    if guide.distance_to(p) <= .31}
            if len(feet) >= 3 and aligned(guide, np.asarray(sorted(feet))):
                return True
        return False
    if not obs.leg_boundary or not obs.leg_links:
        return False
    for edge in obs.leg_links:
        for foot in (edge.start, edge.end):
            local = (pos+base@foot-origin)@axes
            if (np.all(local >= low-.05) and np.all(local <= high+.05)
                    and any(guide.distance_to(foot) <= leg_gap for guide in obs.leg_boundary)):
                return True
    return False


def foreground_bounds(obs, pos, yaw, origin, axes, endpoint, radius):
    """Bounds of a finite foreground return in the incoming wall's odometry frame."""
    along, gap = (pos-origin)@axes
    support = [(min(0., along), (endpoint-origin)@axes[:, 0])]
    bounds = []
    for outline in obs.physical_outlines:
        points = (outline@rotation(yaw).T + pos-origin)@axes
        low, high = points.min(axis=0), points.max(axis=0)
        # A measured piece of the incoming wall extending underneath a
        # nearer face is evidence even before the back of that object is seen.
        for a, b in zip(points, points[1:]):
            if max(abs(a[1]), abs(b[1])) <= .12 and abs(a[0]-b[0]) >= .35:
                support.append(tuple(sorted((a[0], b[0]))))
        if (low[1] > .17 and low[1] <= gap+radius and
                .13 <= max(high-low) <= 1.65 and
                low[0] <= along+1.45 and high[0] >= along-.10):
            bounds.append((low, high))
    for low, high in sorted(bounds, key=lambda b: b[0][0]):
        if any(last >= low[0]+.08 and first <= high[0]-.02 for first,last in support):
            return low, high
        # The far side may still be unknown. A sudden nearer physical side
        # beside the robot can occlude the reference even without proving a box.
        side = obs.right_wall
        if (side and not obs.virtual_side and abs(side.heading) < .30 and
                gap-side.distance > .20 and low[0]-.12 <= along <= high[0]+.12 and
                (endpoint-origin)@axes[:, 0] >= along-.40):
            return low, high
    return None


class WallLapTrace:
    """The room is on the left on an outer right-hand lap, an island on the right."""
    def __init__(self):
        self.points = []
        self.turn = 0.
        self.heading = None

    def add(self, xy, yaw):
        if self.heading is not None:
            self.turn += math.remainder(yaw-self.heading, math.tau)
        self.heading = yaw
        if not self.points or math.dist(self.points[-1], xy) >= .08:
            self.points.append(tuple(xy))

    def signed_area(self):
        if len(self.points) < 3:
            return 0.
        polygon = np.asarray(self.points, dtype=np.float32)
        return cv2.contourArea(polygon, oriented=True)

    def encloses(self, point):
        return cv2.pointPolygonTest(np.asarray(self.points, dtype=np.float32), tuple(point), True) >= -.05

    def boundary(self):
        area = self.signed_area()
        if area < -.20 and self.turn < -1.5*math.pi:
            return 'island'
        if area > .20 and self.turn > 1.5*math.pi:
            return 'outer'
        # Searching for a broken row can add whole rotations in place. The
        # explorer still checks return position and heading in both frames.
        # Accept an inconsistent yaw sum only for a substantial, closed loop
        # winding once around an interior point well away from the trace.
        if abs(area) < 1. or math.dist(self.points[0], self.points[-1]) > .45:
            return None
        polygon = np.asarray(self.points, dtype=np.float32)
        extent = np.ptp(polygon, axis=0)
        if abs(area) < .45 * np.prod(extent):
            return None
        centre = polygon.min(axis=0) + .5 * extent
        if cv2.pointPolygonTest(polygon, tuple(map(float, centre)), True) < .45:
            return None
        dx, dy = (polygon - centre).T
        bearings = np.arctan2(dy, dx)
        steps = np.roll(bearings, -1) - bearings
        winding = round(float(np.arctan2(np.sin(steps), np.cos(steps)).sum()) / math.tau)
        if winding == 1 and area > 0:
            return 'outer'
        if winding == -1 and area < 0:
            return 'island'
        return None


class LocalWallPath:
    """Plan on the live grid and check the next commanded motion on every scan."""
    def __init__(self):
        self.points = None
        self.goal = None
        self.retry_at = -math.inf
        self.viewpoint = None
        self.visited = deque(maxlen=24)

    def _plan(self, obs, pos, yaw, map_pose, grid, radius, goals):
        axes = rotation(map_pose[2])
        hits = obs.passing_points@axes.T+map_pose[:2]
        edges = (*obs.leg_links, *obs.leg_boundary)
        samples = [np.linspace(edge.start, edge.end, math.ceil(math.dist(edge.start, edge.end)/.05)+1)
                   for edge in edges]
        virtual = np.vstack(samples)@axes.T+map_pose[:2] if samples else ()
        route_grid = BoxRouteGrid(grid, [], hits, radius, virtual)
        odom_to_map = rotation(map_pose[2]-yaw)
        for waypoint in goals:
            distance = math.dist(waypoint, pos)
            if distance < .15:
                continue
            end = np.asarray(map_pose[:2])+odom_to_map@(waypoint-pos)
            routes = route_grid.plan(map_pose, [(*end, map_pose[2])])
            if routes:
                xy = np.asarray(routes[0].poses)[:, :2]
                if np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() <= distance+2.5:
                    return (xy-map_pose[:2])@odom_to_map+pos
        return None

    def drive(self, follower, obs, pos, yaw, map_pose, grid, radius, target, now, alternatives=(), forward=None):
        if grid is None or map_pose is None or not obs.rotation_clear or obs.virtual_blocked or obs.passing_points is None:
            return 0., 0.
        target = np.asarray(target)
        local = rotation(-yaw)@(target-pos)
        length = np.linalg.norm(local)
        if length < .07:
            return 0., 0.

        def clear(delta):
            samples = np.linspace(np.zeros(2), delta, math.ceil(np.linalg.norm(delta)/.05)+2)
            return follower._escape_clear(obs, grid, map_pose, samples, radius)

        if clear(local):
            self.points = self.viewpoint = None
        else:
            if self.viewpoint is not None and math.dist(self.viewpoint, pos) < .10:
                self.visited.append(self.viewpoint)
                self.viewpoint = None
            if self.goal is None or math.dist(target, self.goal) > .15:
                self.points = None
            if self.points is None and self.viewpoint is None:
                if now < self.retry_at:
                    return 0., 0.
                self.retry_at = now+1.
                self.goal = target.copy()
                self.points = self._plan(obs, pos, yaw, map_pose, grid, radius, (target, *alternatives))
                if self.points is None:
                    # Only the far goal may be unknown. Move to a visible
                    # viewpoint instead of waiting for a stationary scan to
                    # reveal what is behind an opaque object.
                    direction = (target-pos)/length if forward is None else forward
                    options = []
                    for angle in np.radians(np.arange(-150, 151, 15)):
                        delta = .55*rotation(angle)@direction
                        world = pos+delta
                        if any(math.dist(world, seen) < .26 for seen in self.visited):
                            continue
                        score = math.dist(world, target)-.45*(direction@delta)
                        options.append((score, world))
                    for _, world in sorted(options, key=lambda item: item[0]):
                        if clear(rotation(-yaw)@(world-pos)):
                            self.viewpoint = world
                            self.visited.append(pos.copy())
                            break
                    else:
                        return 0., 0.
            if self.viewpoint is not None:
                local = rotation(-yaw)@(self.viewpoint-pos)
                if not clear(local):
                    self.viewpoint = None
                    return 0., 0.
            else:
                remaining = (self.points-pos)@rotation(yaw)
                nearest = np.argmin(np.linalg.norm(remaining, axis=1))
                self.points = self.points[nearest:]
                suffix = remaining[nearest:]
                arc_length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(suffix, axis=0), axis=1))]
                candidates = suffix[:np.searchsorted(arc_length, .42, side='right')]
                local = next((p for p in candidates[::-1] if np.linalg.norm(p) >= .06 and clear(p)), None)
                if local is None:
                    self.points = None
                    return 0., 0.
        error = math.atan2(local[1], local[0])
        turn = float(np.clip(1.6*error, -follower.settings.max_turn_rad_s, follower.settings.max_turn_rad_s))
        if abs(error) > math.radians(18):
            return 0., turn
        speed = min(follower.settings.follow_speed_m_s, np.linalg.norm(local))
        t = np.linspace(0., min(1., np.linalg.norm(local)/speed), 9)
        half = t*turn/2
        chord = speed*t*np.sinc(half/math.pi)
        arc = np.column_stack((chord*np.cos(half), chord*np.sin(half)))
        # _escape_clear projects returns onto a straight chord. Also cover the
        # bend of the commanded arc, including the space between samples.
        ranges = np.linalg.norm(obs.passing_points, axis=1)
        separated = obs.passing_points[ranges > radius+SURFACE_MARGIN_M]
        padding = radius+SURFACE_MARGIN_M+speed*(t[1]-t[0])/2
        if (np.any(np.linalg.norm(separated[:, None, :]-arc, axis=2) <= padding)
                or not follower._escape_clear(obs, grid, map_pose, arc, radius)):
            self.points = None
            return 0., turn
        return speed, turn


@dataclass
class WallBypass:
    low: np.ndarray
    high: np.ndarray
    lane: float
    side: int = 0
    support_pose: np.ndarray | None = None
    support_stamp: int | None = None
    corner: np.ndarray | None = None
    probe_index: int = 0
    probe_at: float = 0.
    wall_stamp: int | None = None
    rejoin_along: float | None = None
    wall_offset: float = 0.
    step_sample: tuple | None = None

    progress_along: float | None = None
    progress_at: float | None = None

    def stalled(self, along, now):
        """Count progress down the original wall, not turns or probe mileage."""
        if self.progress_at is None or now < self.progress_at or along >= self.progress_along+.20:
            self.progress_along, self.progress_at = along, now
        # Allow a full cycle of the four six-second observation poses.
        return now-self.progress_at >= 24.

    def update(self, bounds):
        if bounds is not None:
            low, high = bounds
            merged_low, merged_high = np.minimum(self.low, low), np.maximum(self.high, high)
            if (np.all(low <= self.high+.18) and np.all(high >= self.low-.18)
                    and max(merged_high-merged_low) <= 1.85):
                self.low, self.high = merged_low, merged_high

    def target(self, pos, axes, origin, radius):
        along, gap = (pos-origin)@axes
        clearance = radius+SURFACE_MARGIN_M+.07
        inner, outer = self.low[1]-clearance, self.high[1]+clearance
        if not self.side and inner < self.lane < outer:
            self.side = -1 if inner > clearance and self.lane-inner < outer-self.lane else 1
        passing_lane = self.lane if not self.side else (inner if self.side < 0 else outer)
        passed = along >= self.high[0]+clearance
        if self.rejoin_along is not None:
            # A reliable downstream wall and a reachable lane point allow a
            # complete local detour. A* can take either side of the object.
            target = origin+axes@np.array([self.rejoin_along, self.lane+self.wall_offset])
            return target, passed and abs(gap-self.lane-self.wall_offset) <= .09
        # Keep our offset until the back corner is safely behind the footprint.
        # If the original wall is hidden, advance only to a bounded viewpoint.
        return origin+axes@np.array([self.high[0]+clearance+.65, passing_lane]), False
