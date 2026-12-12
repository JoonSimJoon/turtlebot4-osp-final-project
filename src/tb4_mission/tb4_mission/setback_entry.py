"""Join a measured recessed wall from the current odometry pose."""

from dataclasses import dataclass
import math

import numpy as np

from .corner_diagonal import rotation
from .protrusion_exit import _clear


def _parallel_runs(segments):
    """Join neighboring measured pieces in incoming-wall coordinates."""
    runs = []
    for start, end, h in sorted(segments, key=lambda seg: seg[0][0]):
        if abs(h) > .20 or end[0] <= start[0]:
            continue
        for i, (a, b, heading) in enumerate(runs):
            # Overlapping or adjacent fits must belong to the same wall.
            if start[0] > b[0]+.18 or abs(h-heading) > .12:
                continue
            slope = math.tan(heading)
            if any(abs(point[1]-a[1]-slope*(point[0]-a[0])) > .10 for point in (start, end)):
                continue
            if end[0] > b[0]:
                runs[i] = a, end, math.atan2(end[1]-a[1], end[0]-a[0])
            break
        else:
            runs.append((start, end, h))
    return runs


def guarded_drive(obs, map_pose, grid, radius, yaw_error, cfg, speed):
    """Check the commanded differential-drive arc against this scan and the live map."""
    if (grid is None or map_pose is None or obs.virtual_blocked or not obs.rotation_clear
            or obs.front_distance <= max(.42, radius+.18)):
        return 0., 0.
    turn = float(np.clip(1.4*yaw_error, -cfg.max_turn_rad_s, cfg.max_turn_rad_s))
    time = np.linspace(0., max(1., .24/speed), 9)
    angles = time*turn/2
    chords = speed*time*np.sinc(angles/math.pi)
    arc = np.column_stack((chords*np.cos(angles), chords*np.sin(angles)))
    if obs.passing_points is not None:
        offsets = obs.passing_points[:, None, :]-arc
        if np.any(np.sum(offsets**2, axis=2) <= (radius+.09)**2):
            return 0., 0.
    if not _clear(grid, map_pose[:2]+arc@rotation(map_pose[2]).T, radius):
        return 0., 0.
    return speed, turn


@dataclass
class SetbackEntry:
    corner: np.ndarray
    wall_point: np.ndarray
    wall_end: np.ndarray
    started: float
    phase = 'setback_join_long_wall'
    failure: str | None = None
    complete: bool = False

    @classmethod
    def detect(cls, obs, pos, yaw, origin, wall_yaw, segments, history, last_corner, now, cfg,
               grid, map_pose, *, anchored_corner=None):
        if obs.virtual_side or abs(math.remainder(yaw-wall_yaw, math.tau)) > .35:
            return None, 'virtual side or incoming heading mismatch'
        axes = rotation(wall_yaw)
        direct = obs.outside_corner
        parallels = _parallel_runs(segments)
        if anchored_corner is not None:
            # The physical bend was observed on entry to the probe; it may
            # already be behind the robot when the far wall becomes visible.
            corner = anchored_corner
            a = (corner-origin)@axes
        else:
            along_robot = ((pos-origin)@axes)[0]
            ends = [end for start, end, h in parallels if abs(h) < .20 and abs(end[1]) <= .14
                    and end[0]-start[0] >= .58 and -.55 <= end[0]-along_robot <= 1.20]
            if not ends:
                return None, 'old wall end not confirmed'
            if direct:
                bend = math.remainder(yaw+direct.outgoing_heading-wall_yaw, math.tau)
                if abs(bend+math.pi/2) > math.radians(20):
                    return None, 'old wall end not confirmed'
                corner = pos+rotation(yaw)@direct.vertex
                a = (corner-origin)@axes
                if not any(math.dist(end, a) < .20 for end in ends):
                    return None, 'old wall end not confirmed'
            else:
                a = min(ends, key=lambda end: abs(end[0]-along_robot))
                risers = [start for start, end, h in segments if abs(h+math.pi/2) < .30
                          and abs(start[1]) < .14 and math.dist(start, a) <= .38 and start[1]-end[1] > .18]
                if risers:
                    a = min(risers, key=lambda start: math.dist(start, a))
                corner = origin+axes@a
        if last_corner is not None and math.dist(last_corner, corner) < .65:
            return None, 'old wall end not confirmed'
        previous = [(point-corner)@axes for point, angle in history
                    if abs(math.remainder(angle-wall_yaw, math.tau)) < .20]
        if anchored_corner is None and not any(p[0] < -.45 and abs(p[1]) < .14 for p in previous):
            return None, 'old wall end not confirmed'
        along, gap = (pos-corner)@axes
        if gap <= 0. or grid is None or map_pose is None:
            return None, 'old wall end not confirmed'
        # Confirm that a disappearing segment really ends, even when the
        # connector is hidden. Do not cross an unmapped or continuous baseline.
        probe = corner+.35*axes[:, 0]
        mapped_probe = map_pose[:2]+rotation(map_pose[2]-yaw)@(probe-pos)
        if not _clear(grid, [mapped_probe], .06):
            return None, 'space beyond old wall end obstructed or unknown'
        candidates = []
        for start, end, heading in parallels:
            depth = a[1]-start[1]
            shadow = max(0., -along)*depth/gap
            if (abs(heading) > .17 or depth < .30 or gap+depth > cfg.detection_range_m+.05
                    or end[0]-start[0] < .50 or end[0]-a[0] < 1.
                    or end[0]-a[0]-along < .45
                    or not -.40 <= start[0]-a[0] <= max(shadow, along)+.55):
                continue
            if any(p[0] < -.30 and abs(p[1]+depth) < .15 for p in previous):
                continue
            if any(abs(h) < .17 and near[0] < a[0]-.40 and abs(near[1]-start[1]) < .12
                   for near, _, h in segments):
                continue
            candidates.append((depth, start, end))
        if candidates:
            _, start, end = min(candidates, key=lambda item: item[0])
            return cls(corner, origin+axes@start, origin+axes@end, now), 'parallel wall measured'
        return None, 'no supported recessed parallel wall'

    def command(self, obs, position, yaw, map_pose, grid, radius, cfg, now, stopped, ros_time, mount):
        pos = np.asarray(position)
        tangent = self.wall_end-self.wall_point
        tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        heading = math.atan2(tangent[1], tangent[0])
        gap = (pos-self.wall_point)@normal
        error = math.remainder(heading-yaw, math.tau)
        # Extend the measured support only with a fresh segment on the same line.
        for face in obs.physical_faces:
            start, end = pos+np.array([face.start, face.end])@rotation(yaw).T
            if (abs(math.remainder(yaw+face.line.heading-heading, math.tau)) < .17
                    and abs((start-self.wall_point)@normal) < .12
                    and abs((end-self.wall_point)@normal) < .12
                    and (start-self.wall_end)@tangent < .18 and (end-self.wall_end)@tangent > 0.):
                self.wall_end = self.wall_end+((end-self.wall_end)@tangent)*tangent
        wall = obs.right_wall
        if (wall is not None and not obs.virtual_side and abs(error) < math.radians(12)
                and abs(wall.heading-error) < .15 and abs(wall.distance-gap) < .12
                and cfg.min_distance_m <= wall.distance <= cfg.max_distance_m):
            self.complete = True
            return guarded_drive(obs, map_pose, grid, radius, error, cfg, min(.16, cfg.follow_speed_m_s))
        if now-self.started > 35. or (self.wall_end-pos)@tangent < .26:
            self.failure = 'setback_wall_support_lost'
            return 0., 0.
        # Increase the permissible steering as the old corner clears the body.
        # The angle naturally returns to zero on reaching the new offset lane.
        advance = max(0., (pos-self.corner)@tangent)
        limit = min(math.radians(30), advance)
        correction = float(np.clip(math.atan2(cfg.target_distance_m-gap, .65), -limit, limit))
        return guarded_drive(obs, map_pose, grid, radius, error+correction, cfg, min(.16, cfg.follow_speed_m_s))
