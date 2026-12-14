"""Follow a long wall past a measured rectangular projection, checking its trailing tip."""

from collections import deque
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from .corner_diagonal import rotation
from .protrusion_exit import ProtrusionExit, _clear
from .right_wall import RightWallFollower, WallLine, wrap_angle
from .setback_entry import SetbackEntry, guarded_drive
from .surface_navigation import SURFACE_MARGIN_M, surface_path_clear
from .wall_bypass import LocalWallPath, WallBypass, foreground_bounds, linked_row_return


def _passing_path_clear(grid, points, radius, heading, cfg):
    poses = ((x, y, heading) for x, y in points)
    return surface_path_clear(grid, poses, radius, right_margin=cfg.pass_right_margin_m)


def _mapped_wall_join(grid, points):
    """One occupied component must support both arms locally around the corner."""
    cells = np.array([grid.world_to_cell(*p) for p in points], dtype=np.int32)
    band = max(1, math.ceil(.10/grid.resolution))
    lo = np.maximum(0, cells.min(axis=0)-band)
    hi = np.minimum((grid.width, grid.height), cells.max(axis=0)+band+1)
    if np.any(cells < lo) or np.any(cells >= hi):
        return False
    # Slice only the corner's bounding box from the live OccupancyGrid.
    patch = np.array([grid.data[y*grid.width+lo[0]:y*grid.width+hi[0]]
                      for y in range(lo[1], hi[1])])
    cells -= lo
    corridor = np.zeros(patch.shape, np.uint8)
    cv2.polylines(corridor, [cells], False, 1, 2*band+1)
    _, labels = cv2.connectedComponents(((patch >= 65) & (corridor != 0)).astype(np.uint8))
    regions = [set(labels[max(0, y-band):y+band+1, max(0, x-band):x+band+1].ravel())
               for x, y in cells]
    return bool(set.intersection(*regions) - {0})


@dataclass
class StraightTipInspection(ProtrusionExit):
    restore_direction: int = 0
    restore_braking: bool = False
    restore_stopped_since: float | None = None

    def _inspection_turn(self, error, cfg):
        return float(np.clip(2.4*error, -cfg.tip_turn_rad_s, cfg.tip_turn_rad_s))

    def _motion_clear(self, grid, points, radius, map_heading, cfg):
        if self.phase == 'to_tip':
            return _passing_path_clear(grid, points, radius, map_heading, cfg)
        return super()._motion_clear(grid, points, radius, map_heading, cfg)

    def command(self, obs, position, yaw, map_pose, grid, radius, cfg, now, stopped, ros_time, mount):
        if self.phase == 'restore_wall_heading':
            if now-self.started > 35. or math.dist(position, self.stop) > .09:
                self.failure = 'straight_wall_restore_failed'
                return 0., 0.
            if grid is None or map_pose is None or not _clear(grid, [map_pose[:2]], radius):
                self.failure = 'straight_wall_restore_obstructed'
                return 0., 0.
            error = wrap_angle(math.atan2(self.forward[1], self.forward[0])-yaw)
            aligned = abs(error) <= math.radians(3.)
            direction = 1 if error > 0. else -1
            # Between 5 Hz updates the base can coast across the whole tolerance band.
            if aligned or (self.restore_direction and direction != self.restore_direction):
                self.restore_braking = True
            if self.restore_braking:
                if not stopped:
                    self.restore_stopped_since = None
                    return 0., 0.
                if self.restore_stopped_since is None:
                    self.restore_stopped_since = now
                if now-self.restore_stopped_since < .2:
                    return 0., 0.
                if aligned:
                    self.complete = True
                    return 0., 0.
                self.restore_braking = False
                self.restore_stopped_since = None
            self.restore_direction = direction
            # Taper from full speed about 40 degrees out at the default 0.60 rad/s.
            speed = min(cfg.tip_turn_rad_s, max(.08, .85*abs(error)))
            return 0., direction*speed
        velocity = super().command(obs, position, yaw, map_pose, grid, radius, cfg, now, stopped, ros_time, mount)
        if self.phase == 'find_long_wall':
            self.phase = 'restore_wall_heading'
        return velocity


class StraightWallFollower(RightWallFollower):
    def __init__(self, settings):
        super().__init__(settings)
        self.wall_history = deque(maxlen=40)
        self.last_checked_corner = None
        self.probe_corner = None
        self.probe_started = 0.
        self.probe_wall = None
        self.probe_stamp = None
        self.probe_reason = None
        self.probe_origin = None
        self.wall_endpoint = None
        self.wall_origin = None
        self.wall_heading = 0.
        self.leading_tip = None
        self.pass_side = None
        self.recheck_detail = None
        self.align_in_place = False
        self.escape_target = None
        self.escape_reason = None
        self.front_corner_sample = None
        self.reclassified_tips = ()
        self.last_face_time = None
        self.lane_offset = settings.target_distance_m
        self.pass_shift = 0.
        self.bypass = None
        self.local_path = LocalWallPath()
        self.island_center = None
        self.island_trace = None
        self.outer_target = None
        self.row_matches = 0
        self.row_edge_checks = 0
        self.aisle_trace = deque(maxlen=18)
        self.row_recoveries = 0
        self.last_row_side = None
        self.row_missing_since = None
        self.row_gap_stamp = None
        self.row_dropouts = self.row_resumes = self.row_creep_ticks = 0
        self.bypass_replans = 0

    def leave_island(self, trace):
        self.bypass = None
        self.start_route_search('clockwise_obstacle_lap')
        self.wall_history.clear()
        self.diagonal = self.turn_heading = None
        self.island_trace = trace
        self.island_center = np.mean(trace.points, axis=0)
        self.outer_target = None
        self.local_path = LocalWallPath()
        self.state = 'seeking_outer_wall'

    def _seek_outer(self, obs, pos, yaw, now, grid, map_pose, radius):
        if (grid is None or map_pose is None or obs.passing_points is None or
                not obs.rotation_clear or obs.virtual_blocked):
            return 0., 0.
        base = rotation(yaw)
        # Approach a different, extended physical surface. Ignore short faces
        # of the obstacle just circled even when it is still the nearest return.
        choices = []
        for face in obs.physical_faces:
            if math.dist(face.start, face.end) < 1.70:
                continue
            point = face.nearest_point(np.zeros(2))
            normal = rotation(face.line.heading)[:, 1]
            anchor = pos+base@point
            if self.island_trace.encloses(anchor):
                continue
            target = anchor+self.settings.target_distance_m*(base@normal)
            choices.append((math.dist(pos, target), target, face.line.heading))
        alternatives = []
        if choices:
            distance, target, heading = min(choices, key=lambda c: c[0])
            alternatives = [other for _, other, _ in choices if math.dist(target, other) > .20]
            if distance <= .13:
                if abs(heading) <= .12 and obs.right_wall is not None and abs(obs.right_wall.distance-self.settings.target_distance_m) < .20:
                    self.state = 'following'
                    self.island_center = self.outer_target = None
                    self.island_trace = None
                    return 0., 0.
                return 0., float(np.clip(heading, -self.settings.max_turn_rad_s, self.settings.max_turn_rad_s))
            self.outer_target = target
        elif self.outer_target is None or math.dist(pos, self.outer_target) < .12:
            outward = pos-self.island_center
            heading = math.atan2(outward[1], outward[0])
            for offset in (0., .65, -.65, 1.2, -1.2):
                delta = .55*rotation(heading+offset)[:, 0]
                if self._escape_clear(obs, grid, map_pose, np.linspace((0.,0.), base.T@delta, 14), radius):
                    self.outer_target = pos+delta
                    break
            else:
                return 0., 0.
        return self.local_path.drive(self, obs, pos, yaw, map_pose, grid, radius, self.outer_target, now, alternatives)

    def _connected_step(self, route, segments, pos, yaw, map_pose, grid, stamp):
        """Can two views of the downstream face be joined to our wall in live SLAM?"""
        axes = rotation(self.wall_heading)
        wall_to_map = rotation(map_pose[2]-yaw)@axes
        origin = np.asarray(map_pose[:2])+rotation(map_pose[2]-yaw)@(self.wall_origin-pos)
        for a,b,angle in segments:
            if (abs(angle) > .18 or b[0]-a[0] < .6 or abs(a[1]-b[1]) > .18 or not -1.6 < a[1] < -.20
                    or b[0] < route.high[0] or a[0] > route.high[0]+2.):
                continue
            # Occlusion may truncate either scan segment. Find the short
            # cross-wall using occupied cells, never spanning unknown cells.
            offset = (a[1]+b[1])*.5
            for s in np.arange(max(route.low[0]-.30, a[0]-1.6),
                               min(route.high[0]+1.5, b[0]-.15), max(.06, grid.resolution)):
                bends = np.array([(s-.30, 0.), (s, 0.), (s, offset), (s+.35, offset)])
                if not _mapped_wall_join(grid, origin+bends@wall_to_map.T):
                    continue
                point = np.array([s, offset])
                sample = route.step_sample
                if sample is None or math.dist(point, sample[0]) > .20:
                    route.step_sample = point, pos.copy(), stamp
                elif stamp != sample[2] and math.dist(pos, sample[1]) >= .08:
                    return offset
                return None
        return None

    def _bypass_command(self, obs, pos, yaw, now, grid, map_pose, radius, bounds):
        route = self.bypass
        axes = rotation(self.wall_heading)
        route.update(bounds)
        segments = self._segments(obs, pos, yaw)
        along = (pos-self.wall_origin)@axes[:, 0]
        if route.stalled(along, now):
            self.bypass_replans += 1
            self.bypass = None
            self.local_path = LocalWallPath()
            return self.start_route_search('bypass_no_progress')
        stamp = obs.scan_stamp if obs.scan_stamp is not None else now
        if (route.wall_offset == 0. and route.rejoin_along is None and along >= route.low[0]-.50
                and grid is not None and map_pose is not None):
            offset = self._connected_step(route, segments, pos, yaw, map_pose, grid, stamp)
            if offset is not None:
                route.wall_offset = offset
        supports = [(a[0], b[0]) for a,b,angle in segments if abs(angle) < .20 and b[0]-a[0] >= .35
                    and max(abs(a[1]-route.wall_offset), abs(b[1]-route.wall_offset)) < .14]
        safe_end = route.high[0]+radius+SURFACE_MARGIN_M+.20
        if route.rejoin_along is None or route.rejoin_along < safe_end:
            # Keep one measured downstream destination while the sensor turns
            # past the box. A momentarily hidden wall must not reverse the detour.
            route.rejoin_along = min((max(safe_end+.25, a+.06) for a,b in supports
                                      if b >= max(safe_end+.25, a+.06) and a < safe_end+2.), default=None)
        target, rejoined = route.target(pos, axes, self.wall_origin, radius)
        side_support = any(a-.15 <= along <= b+.15 for a,b in supports)
        if (rejoined and side_support and route.wall_stamp is not None and stamp != route.wall_stamp
                and obs.rotation_clear and not obs.virtual_blocked
                and grid is not None and map_pose is not None and surface_path_clear(grid, [map_pose], radius)):
            error = wrap_angle(self.wall_heading-yaw)
            if abs(error) > .18:
                return 0., float(np.clip(error, -self.settings.max_turn_rad_s, self.settings.max_turn_rad_s))
            self.bypass = None
            self.wall_origin = self.wall_origin+route.wall_offset*axes[:, 1]
            self.wall_endpoint = self.wall_origin+max(b for a,b in supports)*axes[:, 0]
            self.state = 'following'
            return 0., 0.
        route.wall_stamp = stamp if side_support else None
        # A real cross-wall can end the reference lane. Require a measured
        # connection to that line and agreement from two different viewpoints.
        for a,b,angle in segments:
            if (abs(angle-math.pi/2) > .30 or abs(a[1]) > .18 or b[1] < route.lane+radius
                    or not -.05 < a[0]-along < 1.5):
                continue
            if grid is None or map_pose is None:
                continue
            local_corner = rotation(-yaw)@(self.wall_origin+axes@a-pos)
            wall_axes = rotation(self.wall_heading-yaw)
            joint = [local_corner-.32*wall_axes[:, 0], local_corner, local_corner+.32*wall_axes[:, 1]]
            if not _mapped_wall_join(grid, np.asarray(map_pose[:2])+joint@rotation(map_pose[2]).T):
                continue
            if route.corner is None or math.dist(a, route.corner) >= .20:
                route.support_pose = pos.copy()
                route.support_stamp = obs.scan_stamp
                route.corner = a.copy()
            elif (math.dist(pos, route.support_pose) >= .08
                  and obs.scan_stamp != route.support_stamp and obs.front_distance <= self.settings.corner_distance_m
                  and obs.rotation_clear and not obs.virtual_blocked and grid is not None and map_pose is not None
                  and surface_path_clear(grid, [map_pose], radius)):
                self.bypass = self.wall_origin = self.wall_endpoint = None
                return self._align_to_front_wall(replace(obs, front_wall=WallLine(
                    wrap_angle(self.wall_heading+angle-yaw), obs.front_distance)), yaw, now)
        if not side_support and along >= safe_end and (route.rejoin_along is None or
                                                       route.probe_index or math.dist(target,pos) < .12):
            # Sample nearby viewpoints in already known space. Keep the
            # original frame during these probes, including a blocked replan.
            if route.probe_index or math.dist(target, pos) < .10:
                if route.probe_index == 0 or now >= route.probe_at:
                    route.probe_index += 1
                    route.probe_at = now+6.
                forward, left = ((.55, .45), (.95, .20), (.35, .70), (.25, .0))[(route.probe_index-1)%4]
                target = self.wall_origin+axes@np.array([route.high[0]+radius+forward,
                                                         max(route.lane, route.high[1]+radius+.16)+left])
                if math.dist(target, pos) < .12 and obs.rotation_clear and not obs.virtual_blocked:
                    return 0., float(np.clip(wrap_angle(self.wall_heading-yaw), -.30, .30))
        # When a chair foot or an unknown cell blocks one intermediate
        # viewpoint, try known aisle-side viewpoints past the near corner.
        outer = route.high[1]+radius+SURFACE_MARGIN_M+.15
        alternatives = [self.wall_origin+axes@np.array([s, outer+extra])
                        for s in (route.high[0]+.65, route.high[0]+1.0) if s > along+.18
                        for extra in (0., .45)]
        return self.local_path.drive(self, obs, pos, yaw, map_pose, grid, radius, target, now, alternatives, axes[:, 0])

    def _follow_line(self, wall, front_distance, position, yaw, *, protruding=False):
        # Even at handoff, spacing is relative to the original wall.
        self.close_face = None
        return super()._follow_line(wall, front_distance, position, yaw)

    def _align_to_front_wall(self, observation, yaw, now):
        # A virtual link at the outer edge of the footprint may just be the
        # first foot of a parallel row. Clear the edge in place and remeasure
        # instead of latching the entire oblique link as a new wall heading.
        if (self.state == 'following' and observation.virtual_front
                and observation.rotation_clear and not observation.virtual_blocked):
            for edge in observation.leg_boundary:
                if edge.line is observation.front_wall and max(edge.start[1], edge.end[1]) < -.05:
                    self.row_edge_checks += 1
                    if self.blocked_since is None:
                        self.blocked_since = now
                    # This is a short recheck, not a fallback spin.
                    if now-self.blocked_since >= 2.:
                        return self.start_route_search('row_edge_not_clearing')
                    return 0., min(.24, self.settings.max_turn_rad_s)
        return super()._align_to_front_wall(observation, yaw, now)

    def _alignment_command(self, observation, heading_error):
        speed, turn = super()._alignment_command(observation, heading_error)
        return (0. if self.align_in_place else speed), turn

    def _segments(self, obs, position, yaw):
        # Use odometry for persistent geometry. Heights are measured outwards
        # from the long wall into the lane (the robot is at about +1 m).
        base = rotation(yaw)
        axes = rotation(self.wall_heading)
        segments = []
        for face in obs.physical_faces:
            start = (position+base@face.start-self.wall_origin)@axes
            end = (position+base@face.end-self.wall_origin)@axes
            segments.append((start, end, wrap_angle(yaw+face.line.heading-self.wall_heading)))
        return segments

    def _entry(self, segments, along):
        for foot, tip, angle in segments:
            if (abs(angle-math.pi/2) > math.radians(20) or abs(foot[1]) > .15
                    or tip[1] < .18 or not -.25 <= tip[0]-along <= 1.6):
                continue
            for start, end, heading in segments:
                if (abs(heading) < math.radians(15) and math.dist(start, tip) < .16
                        and end[0]-start[0] >= .20):
                    return tip
        # A narrow leading face can disappear between beams. Its two parallel
        # neighbors must then provide both sides of the same forward step.
        for a, b, angle in segments:
            if (abs(angle) > math.radians(12) or abs(b[1]) > .10 or b[0]-a[0] < .50
                    or not -.20 <= b[0]-along <= 1.6):
                continue
            for start, end, heading in segments:
                if (abs(heading) <= math.radians(12) and start[1] >= .18 and end[0]-start[0] >= .25
                        and abs(start[0]-b[0]) <= .08):
                    return start
        return None

    def _start_pass(self, tip, pos, now):
        tip_odom = self.wall_origin+rotation(self.wall_heading)@tip
        if any(math.dist(tip_odom, p) <= .45 for p in self.reclassified_tips):
            return
        self.leading_tip = tip
        self.pass_side = None
        self.recheck_detail = None
        self.front_corner_sample = None
        gap = (pos-self.wall_origin)@rotation(self.wall_heading)[:, 1]
        self.lane_offset = float(np.clip(gap, self.settings.min_distance_m, self.settings.max_distance_m))
        self.pass_shift = 0.
        self.state = 'passing_straight'
        self.last_face_time = now

    def _front_corner(self, obs, radius):
        """Join the side we are passing to a measured face crossing our lane."""
        if (obs.front_distance > self.settings.corner_distance_m or obs.virtual_side
                or obs.right_wall is None):
            return None
        for front in obs.physical_faces:
            if (not math.radians(55) <= front.line.heading <= math.radians(115)
                    or front.end[1] < radius or front.start[1] >= 0.
                    or abs(front.front_distance(radius+.06)-obs.front_distance) > .12):
                continue
            for side in obs.physical_faces:
                if (side.start[0] > .20 or side.end[1] >= 0.
                        or abs(side.line.heading-obs.right_wall.heading) > math.radians(15)
                        or abs(side.line.distance-obs.right_wall.distance) > .15
                        or abs(front.line.heading-side.line.heading-math.pi/2) > math.radians(25)
                        or np.linalg.norm(side.end-side.start) < .40):
                    continue
                if math.dist(side.end, front.start) <= .23:
                    return (side.end+front.start)*.5, front.line
        return None

    def _crossing_faces(self, obs, faces):
        if obs.front_distance <= self.settings.corner_distance_m:
            for face in faces:
                if (math.radians(55) <= face.line.heading <= math.radians(115)
                        and face.end[1]-face.start[1] >= .20
                        and abs(face.front_distance(.06)-obs.front_distance) <= .15):
                    yield face

    def _blocked_boundary(self, obs, pos, yaw, now, map_pose, grid):
        """Return a local turning reference for a map-supported physical corner."""
        self.recheck_detail = 'no measured front boundary crossing the lane'
        for face in self._crossing_faces(obs, obs.physical_faces):
            heading = face.line.heading
            point = face.start+(face.end-face.start)*np.clip(
                -face.start[1]/(face.end[1]-face.start[1]), 0., 1.)
            if self.pass_side is None or now-self.pass_side[0] > 7.:
                self.recheck_detail = 'no recent measured right wall'
                continue
            _, anchor_odom, tangent_yaw = self.pass_side
            anchor = rotation(-yaw)@(anchor_odom-pos)
            tangent = rotation(tangent_yaw-yaw)[:, 0]
            normal = np.array([-math.sin(heading), math.cos(heading)])
            if abs(normal@tangent) < math.cos(math.radians(30)):
                self.recheck_detail = 'front and remembered right wall not perpendicular'
                continue
            along = (point-anchor)@normal/(tangent@normal)
            vertex = anchor+along*tangent
            if not -.10 <= along <= 1.6 or not -self.settings.detection_range_m <= vertex[1] < -.10:
                self.recheck_detail = 'intersection outside nearby right wall'
                continue
            support = np.array([vertex-max(.35, along)*tangent, vertex, point])
            if _mapped_wall_join(grid, map_pose[:2]+support@rotation(map_pose[2]).T):
                self.recheck_detail = 'right and front walls connected in live map'
                return vertex, face.line
            self.recheck_detail = 'occupied map cells do not connect both faces'
        return None

    def _confirm_pass_corner(self, corner, obs, pos, yaw, now, map_pose, grid, radius):
        vertex, front = corner
        vertex = pos+rotation(yaw)@vertex
        heading = yaw+front.heading
        stamp = obs.scan_stamp
        if stamp is None:
            self.front_corner_sample = None
            return self._wait(now, 'straight_wall_corner_unconfirmed')
        previous = self.front_corner_sample
        if (previous is None or previous[4] != self.recheck_detail or now-previous[0] > .8
                or math.dist(vertex, previous[2]) > .15
                or abs(wrap_angle(heading-previous[3])) > math.radians(12)):
            self.front_corner_sample = now, stamp, vertex, heading, self.recheck_detail
            return self._wait(now, 'straight_wall_corner_unconfirmed')
        if stamp <= previous[1]:
            return self._wait(now, 'straight_wall_corner_unconfirmed')
        if not obs.rotation_clear or not surface_path_clear(grid, [map_pose], radius):
            return self._wait(now, 'straight_wall_corner_turn_obstructed')

        entry = self.wall_origin+rotation(self.wall_heading)@self.leading_tip
        self.reclassified_tips = (entry, vertex)
        self.front_corner_sample = self.leading_tip = self.last_face_time = None
        self.wall_origin = self.wall_endpoint = None
        self.pass_shift = 0.
        self.align_in_place = self.state == 'checking_blocked_pass'
        return self._align_to_front_wall(replace(obs, front_wall=front), yaw, now)

    def _inspection(self, segments, along, pos, now):
        axes = rotation(self.wall_heading)
        for start, tip, heading in segments:
            if (abs(heading) > math.radians(15) or abs(tip[1]-self.leading_tip[1]) > .13
                    or tip[0]-self.leading_tip[0] < .18 or abs(tip[0]-along) > 1.):
                continue
            # Verify the trailing end with the physical face turning back toward
            # the long wall. A truncated or occluded scan segment alone is not C.
            if not any(abs(bend+math.pi/2) <= math.radians(20) and math.dist(a, tip) <= .17
                       and a[1]-b[1] >= .15 for a, b, bend in segments):
                continue
            gap = self.lane_offset+self.pass_shift-tip[1]
            if gap <= 0. or tip[0]+gap < along-.025:
                continue
            corner = self.wall_origin+axes@tip
            stop = corner+gap*(axes[:, 0]+axes[:, 1])
            path = np.linspace(pos, stop, max(2, math.ceil(math.dist(pos, stop)/.04)+1))
            return StraightTipInspection(corner, axes[:, 0], stop, path, now)
        return None

    def _start_setback_probe(self, corner, heading, pos, now):
        if any(p is not None and math.dist(p, corner) < .45 for p in (self.probe_corner, self.last_checked_corner)):
            return
        self.probe_corner = self.wall_origin = corner
        self.wall_heading = heading
        self.probe_origin = pos.copy()
        self.probe_wall = self.probe_stamp = None
        self.probe_reason = 'parallel wall not yet measured'
        self.probe_started = now
        self.blocked_since = None
        self.state = 'seeking_setback_wall'

    def _probe_setback(self, obs, pos, yaw, now, grid, map_pose, radius):
        cfg = self.settings
        segments = self._segments(obs, pos, yaw)
        wall, self.probe_reason = SetbackEntry.detect(
            obs, pos, yaw, self.wall_origin, self.wall_heading, segments, self.wall_history,
            self.last_checked_corner, now, cfg, grid, map_pose, anchored_corner=self.probe_corner)
        stamp = obs.scan_stamp if obs.scan_stamp is not None else now
        if wall is not None and self.probe_wall is not None and stamp != self.probe_stamp:
            tangent = self.probe_wall.wall_end-self.probe_wall.wall_point
            tangent /= np.linalg.norm(tangent)
            normal = np.array([-tangent[1], tangent[0]])
            if (now-self.probe_wall.started <= 1.2
                    and (wall.wall_point-self.probe_wall.wall_end)@tangent <= .18
                    and (self.probe_wall.wall_point-wall.wall_end)@tangent <= .18
                    and all(abs((p-self.probe_wall.wall_point)@normal) <= .14
                            for p in (wall.wall_point, wall.wall_end))):
                self.protrusion_exit = wall
                self.blocked_since = None
                return None
        if wall is not None and stamp != self.probe_stamp:
            self.probe_wall, self.probe_stamp = wall, stamp
            self.probe_reason = 'awaiting another scan of the parallel wall'
        if obs.front_distance <= cfg.corner_distance_m and obs.rotation_clear and not obs.virtual_blocked:
            self.probe_reason = 'front wall reached'
            self.state = 'following'
            return None
        error = wrap_angle(self.wall_heading-yaw)
        speed = min(.12, cfg.follow_speed_m_s)
        velocity = guarded_drive(obs, map_pose, grid, radius, error, cfg, speed)
        if not velocity[0]:
            self.probe_reason = 'forward footprint obstructed or unknown'
            return self._wait(now, 'setback_probe_lane_obstructed')
        self.blocked_since = None
        if now-self.probe_started >= 6. or math.dist(pos, self.probe_origin) >= .65:
            self.state = 'following'
            return None
        return velocity

    def start_route_search(self, reason):
        if self.bypass is not None or self.state == 'seeking_outer_wall':
            self.local_path = LocalWallPath()
            return 0., 0.
        self.state, self.escape_reason = 'searching_clear_route', reason
        self.escape_target = self.failure = self.blocked_since = None
        if self.leading_tip is not None and self.wall_origin is not None:
            self.reclassified_tips = (self.wall_origin+rotation(self.wall_heading)@self.leading_tip,)
        self.leading_tip = self.protrusion_exit = self.wall_origin = self.wall_endpoint = None
        self.probe_corner = self.close_face = self.front_corner_sample = None
        self.pass_shift = 0.
        return 0., 0.

    def _escape_clear(self, obs, grid, map_pose, local_path, radius):
        if obs.passing_points is None:
            return False
        # Project each real return onto the entire straight escape segment.
        # Only a return already beside the robot may start inside the usual margin.
        required = radius + SURFACE_MARGIN_M
        departure_margin = self.settings.pass_right_margin_m
        step = local_path[-1] - local_path[0]
        offsets = local_path[0] - obs.passing_points
        outward = offsets @ step
        t = np.clip(-outward / max(step @ step, 1.e-12), 0., 1.)
        nearest = np.linalg.norm(offsets + t[:, None]*step, axis=1)
        receding = ((outward > 0.) &
                    (np.linalg.norm(offsets, axis=1) > radius + departure_margin) &
                    (np.linalg.norm(offsets + step, axis=1) > required))
        if np.any((nearest <= required) & ~receding):
            return False
        for edge in (*obs.leg_links, *obs.leg_boundary):
            # A new fit can put the padded guide inside the footprint even
            # with ample real clearance. Permit only an outward departure from
            # that guide. Measured links and raw returns still bound the sweep.
            if edge.virtual and obs.leg_links:
                offset = local_path[0]-edge.nearest_point(local_path[0])
                if (np.linalg.norm(offset) <= required and offset@step > 0.
                        and edge.distance_to(local_path[-1]) > required):
                    continue
            delta = edge.end-edge.start
            t = np.clip(((local_path-edge.start)@delta)/(delta@delta), 0., 1.)
            if np.any(np.linalg.norm(local_path-edge.start-t[:, None]*delta, axis=1) <= required):
                return False
        points = map_pose[:2]+local_path@rotation(map_pose[2]).T
        return surface_path_clear(grid, ((x, y, map_pose[2]) for x, y in points), radius,
                                  departure_margin=departure_margin)

    def _aisle_escape(self, obs, pos, yaw, grid, map_pose, samples, radius):
        """Prefer a clear continuation along the aisle we actually entered."""
        if (self.escape_reason not in ('obstacle_without_clear_wall', 'search_exhausted',
                                       'row_edge_not_clearing', 'virtual_wall_too_close')
                or len(self.aisle_trace) < 7):
            return None
        # Ignore the heading after a search spin. Use signed displacement
        # between normal tracking poses, excluding previous recovery moves.
        last = self.aisle_trace[-1]
        delta = last-self.aisle_trace[0]
        if np.linalg.norm(delta) < .8 or np.linalg.norm(pos-last) > 1.1:
            return None
        heading = math.atan2(delta[1], delta[0])-yaw
        axes = rotation(heading)
        # Require measured links along the right of the original course.
        feet = {tuple(p@axes) for edge in obs.leg_links for p in (edge.start, edge.end)}
        stations = [x for x, y in feet if -.8 <= x <= 1.8 and -2.1 <= y < -.25]
        if len(stations) < 3 or max(stations)-min(stations) < .35:
            return None
        # Look beyond the first half metre so a nearby foot cannot strand
        # the robot at the very next step. Only command a short segment.
        for degrees in (0, -15, 15, -30, 30, -45, 45):
            direction = rotation(heading+math.radians(degrees))[:, 0]
            if self._escape_clear(obs, grid, map_pose, samples*direction, radius):
                self.row_recoveries += 1
                return pos+rotation(yaw)@(.50*direction)
        return None

    def _route_search(self, obs, pos, yaw, grid, map_pose, radius, stopped, now):
        if grid is None or map_pose is None or not obs.rotation_clear:
            self.escape_target = None
            return 0., 0.
        samples = np.linspace(0., 1., 12)[:, None]
        if self.escape_target is None:
            if not stopped:
                return 0., 0.
            self.escape_target = self._aisle_escape(obs, pos, yaw, grid, map_pose, samples, radius)
        if self.escape_target is None:
            angles = (0, 30, -30, 60, -60, 90, -90, 135, -135, 180)
            if self.escape_reason in ('no_translation_progress', 'bypass_no_progress'):
                angles = angles[1:]
            for degrees in angles:
                delta = .50*rotation(math.radians(degrees))[:, 0]
                if self._escape_clear(obs, grid, map_pose, samples*delta, radius):
                    self.escape_target = pos+rotation(yaw)@delta
                    break
            else:
                return 0., 0.
        local = rotation(-yaw)@(self.escape_target-pos)
        length = np.linalg.norm(local)
        if length < .06 and self._escape_clear(obs, grid, map_pose, np.zeros((1, 2)), radius):
            self.escape_target = None
            if (obs.right_wall is None and self.wall_history
                    and math.dist(self.wall_history[-1][0], pos) <= self.settings.detection_range_m):
                return self._start_search(yaw, now)
            self.state = 'following' if obs.right_wall is not None else 'straight'
            return 0., 0.
        if not self._escape_clear(obs, grid, map_pose, samples*local, radius):
            self.escape_target = None
            return 0., 0.
        error = math.atan2(local[1], local[0])
        if abs(error) > math.radians(5):
            return 0., float(np.clip(1.2*error, -self.settings.max_turn_rad_s, self.settings.max_turn_rad_s))
        if not self._escape_clear(obs, grid, map_pose, samples*np.array([length, 0.]), radius):
            self.escape_target = None
            return 0., 0.
        return min(.12, self.settings.follow_speed_m_s, length), 0.

    def command(self, observation, yaw, now, *, position=(0., 0.), grid=None, map_pose=None, robot_radius=.22,
                stopped=False, ros_time=None, camera_mount=(0., 0., 0.)):
        if self.state in ('following', 'passing_straight', 'seeking_setback_wall'):
            point = np.asarray(position, dtype=float)
            if self.aisle_trace and math.dist(point, self.aisle_trace[-1]) > 1.1:
                self.aisle_trace.clear()
            if not self.aisle_trace or math.dist(point, self.aisle_trace[-1]) >= .09:
                self.aisle_trace.append(point.copy())
        if self.state == 'seeking_outer_wall':
            return self._seek_outer(observation, np.asarray(position), yaw, now, grid, map_pose, robot_radius)
        if self.state == 'searching_clear_route':
            return self._route_search(observation, np.asarray(position), yaw, grid, map_pose, robot_radius, stopped, now)
        velocity = self._wall_command(observation, yaw, now, position=position, grid=grid, map_pose=map_pose,
                                      robot_radius=robot_radius, stopped=stopped, ros_time=ros_time,
                                      camera_mount=camera_mount)
        if self.state == 'blocked':
            return self.start_route_search(self.failure)
        return velocity

    def _row_gap_command(self, obs, yaw, now, grid, map_pose, radius):
        """Debounce a lost flank without overriding a turn or a clearance stop."""
        if (self.state != 'following' or obs.scan_stamp is None or obs.outside_corner is not None
                or obs.virtual_blocked or not obs.rotation_clear
                or obs.front_distance <= self.settings.front_arc_start_distance_m):
            self.last_row_side = self.row_missing_since = None
            return None
        if obs.right_wall is not None:
            if self.row_missing_since is not None:
                self.row_resumes += 1
            self.row_missing_since = None
            self.last_row_side = (now, obs.scan_stamp, yaw, obs.right_wall.distance,
                                  obs.virtual_side or bool(obs.leg_links))
            return None
        if self.last_row_side is None:
            return None
        seen, stamp, direction, gap, row = self.last_row_side
        if (not (row or obs.leg_links or obs.scan_map_pose is None)
                or not 0. <= now-seen <= 1. or obs.scan_stamp < stamp
                or abs(wrap_angle(yaw-direction)) > math.radians(12)):
            self.last_row_side = self.row_missing_since = None
            return None
        if self.row_missing_since is None:
            self.row_missing_since = now
            self.row_gap_stamp = stamp
            self.row_dropouts += 1
        elapsed = now-self.row_missing_since
        if elapsed >= .8:
            self.last_row_side = self.row_missing_since = None
            return None
        # Use only live evidence for translation. An unregistered scan, an
        # unsupported side or the second half of the grace period means stop.
        fresh = obs.scan_stamp > self.row_gap_stamp
        self.row_gap_stamp = max(self.row_gap_stamp, obs.scan_stamp)
        if (elapsed < .4 and fresh and obs.scan_map_pose is not None
                and grid is not None and map_pose is not None and obs.passing_points is not None):
            x, y = obs.passing_points.T
            alongside = x[(abs(x) <= .6) & (abs(y+gap) <= .25)]
            if (len(alongside) >= 2 and np.ptp(alongside) >= .20
                    and self._escape_clear(obs, grid, map_pose,
                                           np.linspace([0., 0.], [.24, 0.], 13), radius)):
                self.row_creep_ticks += 1
                return min(.07, self.settings.follow_speed_m_s), 0.
        return 0., 0.

    def _wall_command(self, observation, yaw, now, *, position=(0., 0.), grid=None, map_pose=None, robot_radius=.22,
                stopped=False, ros_time=None, camera_mount=(0., 0., 0.)):
        if self.state != 'aligning_corner':
            self.align_in_place = False
        pos = np.asarray(position)
        if self.reclassified_tips and math.dist(pos, self.reclassified_tips[-1]) > 2.5:
            self.reclassified_tips = ()
        at_obstacle_row = (observation.virtual_side or
                           (observation.virtual_front and
                            observation.front_distance <= self.settings.front_arc_start_distance_m))
        if (self.wall_origin is not None and self.wall_endpoint is not None and
                (self.bypass is not None or (self.state == 'following' and not at_obstacle_row
                 and self.leading_tip is None and self.protrusion_exit is None
                 and abs(wrap_angle(yaw-self.wall_heading)) < .35))):
            axes = rotation(self.wall_heading)
            bounds = foreground_bounds(observation, pos, yaw, self.wall_origin, axes, self.wall_endpoint, robot_radius)
            target = (self.bypass.low, self.bypass.high) if self.bypass is not None else bounds
            if target is not None and linked_row_return(
                    observation, pos, yaw, self.wall_origin, axes, *target, self.settings.leg_gap_m):
                # The foreground return belongs to the row. Its aisle face
                # now guides the robot past the feet instead of a box detour.
                self.row_matches += 1
                at_obstacle_row = True
                self.bypass = self.wall_origin = self.wall_endpoint = None
                self.state = 'following'
                bounds = None
            if bounds is not None and self.bypass is None:
                along, gap = (pos-self.wall_origin)@axes
                if self._entry(self._segments(observation, pos, yaw), along) is None:
                    self.bypass = WallBypass(*bounds, float(np.clip(gap, self.settings.min_distance_m,
                                                                   self.settings.max_distance_m)))
                    self.local_path = LocalWallPath()
                    self.state = 'bypassing_obstacle'
            if self.bypass is not None:
                return self._bypass_command(observation, pos, yaw, now, grid, map_pose, robot_radius, bounds)
        # Classify against the incoming baseline before a side fit can switch
        # to the recessed wall or ordinary corner recovery starts turning.
        if (not at_obstacle_row and self.wall_origin is not None and self.leading_tip is None and self.protrusion_exit is None
                and self.state in ('following', 'searching_right_wall', 'rounding_corner')
                and grid is not None and map_pose is not None):
            segments = self._segments(observation, pos, yaw)
            along = (pos-self.wall_origin)@rotation(self.wall_heading)[:, 0]
            tip = self._entry(segments, along) if self.state == 'following' else None
            if tip is None:
                candidate, _ = SetbackEntry.detect(
                    observation, pos, yaw, self.wall_origin, self.wall_heading, segments,
                    self.wall_history, self.last_checked_corner, now, self.settings, grid, map_pose)
                if candidate is not None:
                    self._start_setback_probe(candidate.corner, self.wall_heading, pos, now)
            else:
                # Latch a measured projection before refreshing the baseline.
                self._start_pass(tip, pos, now)
        if self.leading_tip is None and self.protrusion_exit is None and self.state == 'following':
            side = observation.right_wall
            if (side and not observation.virtual_side and abs(side.heading) <= math.radians(18)
                    and (self.wall_origin is None or side.distance <= self.settings.max_distance_m+.18)):
                heading = yaw+side.heading
                normal = rotation(heading)[:, 1]
                # Acquire from a physical segment that actually spans our side.
                support = next((face for face in observation.physical_faces if face.start[0] <= .12
                                and face.end[0] >= -.12 and np.linalg.norm(face.end-face.start) >= .6
                                and abs(wrap_angle(face.line.heading-side.heading)) < .10
                                and abs(face.line.distance-side.distance) < .08), None)
                if support is not None:
                    self.wall_endpoint = pos+rotation(yaw)@support.end
                    self.wall_origin = pos-side.distance*normal
                    self.wall_heading = heading
                    if not self.wall_history or math.dist(self.wall_origin, self.wall_history[-1][0]) >= .20:
                        self.wall_history.append((self.wall_origin, heading))
            if (self.wall_origin is not None and self.wall_endpoint is not None
                    and grid is not None and map_pose is not None and not at_obstacle_row
                    and observation.front_distance > self.settings.corner_distance_m
                    and (side is None or side.distance > self.settings.max_distance_m+.22)):
                along, gap = (pos-self.wall_endpoint)@rotation(self.wall_heading)
                if -.35 <= along <= .85 and abs(gap-self.settings.target_distance_m) < .25:
                    self._start_setback_probe(self.wall_endpoint, self.wall_heading, pos, now)
            if self.wall_origin is not None and self.state == 'following' and not at_obstacle_row:
                along = (pos-self.wall_origin)@rotation(self.wall_heading)[:, 0]
                segments = self._segments(observation, pos, yaw)
                tip = self._entry(segments, along)
                if tip is not None:
                    self._start_pass(tip, pos, now)
        if self.state == 'seeking_setback_wall':
            velocity = self._probe_setback(observation, pos, yaw, now, grid, map_pose, robot_radius)
            if velocity is not None:
                return velocity
        setback = isinstance(self.protrusion_exit, SetbackEntry)
        if self.leading_tip is None and not setback:
            # Ordinary wall acquisition, inside turns and right-wall recovery.
            # The legacy map-based diagonal and protrusion planners are opt-in elsewhere.
            if self.state not in ('following', 'searching_right_wall', 'rounding_corner'):
                self.wall_origin = self.wall_endpoint = None
            gap_command = self._row_gap_command(observation, yaw, now, grid, map_pose, robot_radius)
            if gap_command is not None:
                return gap_command
            previous = self.state
            velocity = super().command(observation, yaw, now, position=position)
            # Intercept the ordinary controller's decision before its first
            # cornering command reaches the wheels (including after alignment).
            if (self.state == 'rounding_corner' and previous != self.state
                    and grid is not None and map_pose is not None):
                side, bend = observation.right_wall, observation.outside_corner
                if side is not None and bend is not None and not observation.virtual_side:
                    corner = pos+rotation(yaw)@bend.vertex
                    self._start_setback_probe(corner, yaw+side.heading, pos, now)
                if self.state == 'seeking_setback_wall':
                    return 0., 0.
            return velocity

        drive_to_tip = self.protrusion_exit is None or self.protrusion_exit.phase == 'to_tip'
        front = observation.front_distance
        clear = observation.rotation_clear
        if not setback and drive_to_tip and observation.passing_front_distance is not None:
            front, clear = observation.passing_front_distance, observation.passing_clear
        if not clear or observation.virtual_blocked or grid is None or map_pose is None:
            self.front_corner_sample = None
            return self._wait(now, 'straight_wall_clearance_unavailable')
        axes = rotation(self.wall_heading)
        along, gap = (pos-self.wall_origin)@axes
        if self.protrusion_exit is None:
            if (observation.virtual_front and front <= self.settings.front_arc_start_distance_m
                    and self._front_wall_can_turn(observation.front_wall)):
                if not observation.rotation_clear or not surface_path_clear(grid, [map_pose], robot_radius):
                    return self._wait(now, 'straight_wall_corner_turn_obstructed')
                self.reclassified_tips = (self.wall_origin+axes@self.leading_tip,)
                self.front_corner_sample = self.leading_tip = self.last_face_time = None
                self.wall_origin = self.wall_endpoint = None
                self.pass_shift = 0.
                return self._align_to_front_wall(observation, yaw, now)
            segments = self._segments(observation, pos, yaw)
            if any(abs(angle) < math.radians(15) and abs(start[1]-self.leading_tip[1]) < .13
                   and end[0] >= along-.25 and start[0] <= along+1.75 for start, end, angle in segments):
                self.last_face_time = now
            side = observation.right_wall
            if side is not None and not observation.virtual_side:
                for start, end, angle in segments:
                    if (abs(angle) < math.radians(20) and start[0]-.12 <= along <= end[0]+.12
                            and end[0]-start[0] >= .35):
                        lateral = start[1]+(along-start[0])*math.tan(angle)
                        if abs((gap-lateral)*math.cos(angle)-side.distance) <= .15:
                            anchor = self.wall_origin+axes@np.array([along, lateral])
                            self.pass_side = now, anchor, self.wall_heading+angle
                            break
            self.protrusion_exit = self._inspection(segments, along, pos, now)
            if self.protrusion_exit is None:
                corner = self._front_corner(observation, robot_radius)
                if corner is not None and self.state != 'checking_blocked_pass':
                    self.recheck_detail = 'front and right walls joined in scan'
                    return self._confirm_pass_corner(corner, observation, pos, yaw, now, map_pose, grid, robot_radius)
                if self.state != 'checking_blocked_pass':
                    self.front_corner_sample = None
        route = self.protrusion_exit
        if route is not None:
            velocity = route.command(replace(observation, front_distance=front), pos, yaw, map_pose,
                                     grid, robot_radius, self.settings, now, stopped,
                                     now if ros_time is None else ros_time, camera_mount)
            self.state = route.phase
            if setback and not velocity[0] and not (route.complete or route.failure):
                return self._wait(now, 'setback_join_lane_obstructed')
            self.blocked_since = None
            if setback and route.failure == 'setback_wall_support_lost':
                self.last_checked_corner = route.corner.copy()
                self.protrusion_exit = self.wall_origin = self.wall_endpoint = None
                self.state = 'following'
                return 0., 0.
            if route.failure:
                self.state, self.failure = 'blocked', route.failure
            elif route.complete:
                self.last_checked_corner = route.corner.copy()
                if setback:
                    self.wall_origin = self.wall_endpoint = None
                self.protrusion_exit = self.leading_tip = None
                self.state = 'following'
            return velocity

        lost = now-self.last_face_time > 2.
        reason = 'straight_wall_tip_lost' if lost else 'straight_wall_lane_obstructed'
        if self.state == 'checking_blocked_pass':
            if not stopped:
                self.front_corner_sample = None
                self.recheck_detail = 'waiting for wheels to stop'
                return self._wait(now, reason)
            corner = self._front_corner(observation, robot_radius)
            self.recheck_detail = 'front and right walls joined in scan'
            if corner is None:
                corner = self._blocked_boundary(observation, pos, yaw, now, map_pose, grid)
            if corner is not None:
                return self._confirm_pass_corner(corner, observation, pos, yaw, now, map_pose, grid, robot_radius)
            self.front_corner_sample = None
            if next(self._crossing_faces(observation, observation.physical_faces), None) is not None:
                return self._wait(now, reason)
        if not lost:
            command = self._passing_command(observation, pos, yaw, gap, map_pose, grid, robot_radius, front)
            if command is not None:
                self.state = 'passing_straight'
                self.blocked_since = None
                return command
        if self.state != 'checking_blocked_pass':
            self.state = 'checking_blocked_pass'
            self.recheck_detail = reason
            self.front_corner_sample = None
        return self._wait(now, reason)

    def _passing_command(self, observation, pos, yaw, gap, map_pose, grid, radius, front):
        cfg = self.settings
        heading_error = wrap_angle(self.wall_heading-yaw)
        map_heading = map_pose[2]+heading_error
        # Try the current lane first. If a corner cell clips it, try small
        # outward shifts and keep the first usable lane through the C check.
        max_shift = cfg.pass_max_shift_m
        front_blocked = front <= radius+.24
        if front_blocked and (observation.turn_front_distance is None or
                              observation.turn_front_distance <= radius+.24 or observation.passing_points is None):
            return None
        distance = np.linspace(0., 1.5*max(cfg.straight_follow_speed_m_s, cfg.follow_speed_m_s), 14)
        for shift in (0., max_shift/3, 2*max_shift/3, max_shift):
            if self.state != 'checking_blocked_pass' and shift < self.pass_shift:
                continue
            if shift == 0.:
                wall = WallLine(heading_error, gap)
                speed, turn = self._follow_line(wall, observation.front_distance, pos, yaw)
            else:
                lookahead = .32
                lateral = self.lane_offset+shift-gap
                angle = heading_error+math.atan2(lateral, lookahead)
                curvature = 2*math.sin(angle)/math.hypot(lookahead, lateral)
                speed = min(cfg.follow_speed_m_s, .16)
                turn = float(np.clip(speed*curvature, -cfg.max_turn_rad_s, cfg.max_turn_rad_s))
            # Check at least as far ahead when moving more slowly on the bend.
            if front_blocked and (shift == 0. or turn <= 0.):
                continue
            delta = distance*turn/speed
            chords = distance*np.sinc(delta/(2*math.pi))
            if (shift or self.state == 'checking_blocked_pass') and observation.passing_points is not None:
                local_arc = np.column_stack((chords*np.cos(delta/2), chords*np.sin(delta/2)))
                if self.state == 'checking_blocked_pass' and any(
                        edge.distance_to(point) <= radius+cfg.pass_right_margin_m
                        for edge in observation.leg_boundary for point in local_arc):
                    continue
                offsets = observation.passing_points[:, None, :]-local_arc
                if np.any(np.sum(offsets*offsets, axis=2) <= (radius+cfg.pass_right_margin_m)**2):
                    continue
            angles = map_pose[2]+delta/2
            arc = map_pose[:2]+np.column_stack((chords*np.cos(angles), chords*np.sin(angles)))
            if _passing_path_clear(grid, arc, radius, map_heading, cfg):
                self.pass_shift = shift
                return speed, turn
        return None
