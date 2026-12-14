"""Acquire a perimeter wall from local scan lines before starting a right-hand lap."""
import math

import numpy as np


def _support(points, line):
    """Count distinct 10 cm intervals along a line, allowing for occlusion by posts."""
    c, s = math.cos(line.heading), math.sin(line.heading)
    along, normal = (points @ np.array([[c, s], [s, -c]])).T
    seen = along[(abs(normal-line.distance) <= .10) & (abs(along) < 4.)]
    return len(np.unique(np.floor(seen/.10))) >= 16


def approach_angle(obs, radius):
    """Find a clear approach near the normal to a long physical wall, in base_link."""
    pts = obs.passing_points
    if pts is None:
        return None
    best = None
    for face in obs.physical_faces:
        line = face.line
        if face.virtual or math.dist(face.start, face.end) < .8 or not _support(pts, line):
            continue
        normal = math.remainder(line.heading-math.pi/2, math.tau)
        # Keep an existing straight approach, including starts near a corner.
        if abs(normal) <= math.radians(50) and abs(obs.front_distance*math.cos(normal)-line.distance) < .40:
            return 0.
        for offset in (0, -5, 5, -10, 10, -15, 15):
            delta = math.radians(offset)
            angle = math.remainder(normal+delta, math.tau)
            c, s = math.cos(angle), math.sin(angle)
            forward, lateral = (pts @ np.array([[c, -s], [s, c]])).T
            hit = forward[(forward > 0.) & (abs(lateral) < radius+.12)].min(initial=np.inf)
            if abs(hit-line.distance/math.cos(delta)) > .30:
                continue
            candidate = (line.distance + .4*abs(angle) + 2.*abs(delta), angle)
            if best is None or candidate < best:
                best = candidate
    return None if best is None else best[1]


def supported_side(obs, perimeter):
    """A measured right wall must also lie on the outside of the live SLAM map."""
    line = obs.right_wall
    if (line is None or obs.virtual_side or abs(line.heading) > math.radians(25)
            or obs.passing_points is None or obs.scan_map_pose is None or perimeter is None):
        return False
    if not _support(obs.passing_points, line):
        return False
    foot = line.distance*np.array([math.sin(line.heading), -math.cos(line.heading)])
    return bool(perimeter.contains([foot], obs.scan_map_pose)[0])


class PerimeterEntry:
    def __init__(self):
        self.checked = None
        self.target = None
        self.started = None
        self.done = False
        self.extents = np.zeros((2, 2))
        self.next_axis_check = 0.
        self.cross_axis = False

    def survey_heading(self, grid, travel, map_heading, odom_heading):
        """Check whether the *first* wall is a short end of a longer room.

        Project only currently observed free space onto the wall frame. A
        partial map can look almost square, so retry with more travel until
        there is strong evidence for the perpendicular axis. Never change
        the closure poses or assume a world compass direction.
        """
        if not self.cross_axis and travel >= self.next_axis_check:
            self.next_axis_check = travel+1.5
            cells = np.asarray(grid.data).reshape(grid.height, grid.width)
            y, x = np.nonzero((cells >= 0) & (cells <= 25))
            if len(x) >= 100:
                angle = map_heading-grid.origin_yaw
                c, s = math.cos(angle), math.sin(angle)
                xy = np.column_stack((x, y)) @ np.array([[c, -s], [s, c]])
                # Ignore isolated SLAM outliers at the edges of the scan.
                along, across = np.ptp(np.percentile(xy, (1,99), axis=0), axis=0)*grid.resolution
                self.cross_axis = bool(along >= 4. and across > 1.32*along and across-along > 2.)
        return odom_heading + (math.pi/2 if self.cross_axis else 0.)

    def steer(self, obs, xy, yaw, now, radius, settings):
        """Only rotate here. Leave translation and all obstacle checks to the follower."""
        if self.done:
            return None
        if self.target is None:
            if self.checked is not None and math.dist(self.checked, xy) < .65:
                return None
            self.checked = xy
            angle = approach_angle(obs, radius)
            if angle is None:
                return None
            self.target, self.started = yaw+angle, now
        error = math.remainder(self.target-yaw, math.tau)
        if (abs(error) < math.radians(1.) or not obs.rotation_clear or obs.virtual_blocked
                or now-self.started >= settings.alignment_timeout_sec):
            self.done = True
            return None
        limit = settings.max_turn_rad_s
        return max(-limit, min(limit, 1.5*error))

    def traversed(self, start, xy):
        """Reject short loops confined to one line or a single interior obstacle."""
        c, s = math.cos(start[2]), math.sin(start[2])
        offset = (np.asarray(xy)-start[:2]) @ np.array([[c, -s], [s, c]])
        self.extents[0] = np.minimum(self.extents[0], offset)
        self.extents[1] = np.maximum(self.extents[1], offset)
        return bool(np.all(self.extents[1]-self.extents[0] >= 3.))


def prefer_later_handoff(grid, obs, pose, xy, yaw, start, radius, linear):
    """Continue normal wall tracking if stopping here would strand the tour.

    Only defer while approaching the return point inside the closure window.
    A tight point never authorizes a less conservative box route.
    """
    forward = math.cos(yaw), math.sin(yaw)
    remaining = (np.asarray(start[:2])-xy) @ forward
    if linear <= 0. or remaining <= .08 or obs.scan_map_pose is None:
        return False
    from .box_route import BoxRouteGrid
    from .box_inspection import projected_scan
    live, routes = projected_scan(obs.scan_map_pose, obs.passing_points, obs.leg_boundary)
    route = BoxRouteGrid(grid, (), live, radius, routes[len(live):], departure_recovery=True)
    return route.start_cell(pose[:2]) is None
