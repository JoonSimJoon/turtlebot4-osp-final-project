"""Inspect the trailing tip of a protrusion and merge directly onto its recessed wall."""

from dataclasses import dataclass
import math

import numpy as np

from .corner_diagonal import rotation
from .frontier import known_line_of_sight
from .surface_navigation import surface_path_clear


def _heading(vector):
    return math.atan2(vector[1], vector[0])


def _clear(grid, points, radius):
    return surface_path_clear(grid, ((x, y, 0.) for x, y in points), radius)


@dataclass
class ProtrusionExit:
    # Maneuver points stay in odometry; collision checks use the current map transform.
    corner: np.ndarray
    forward: np.ndarray
    stop: np.ndarray
    path: np.ndarray
    started: float
    phase: str = 'to_tip'
    index: int = 0
    capture_stamp: float = math.inf
    last_stamp: float = -math.inf
    frames: int = 0
    failure: str | None = None
    complete: bool = False

    after_observation = 'find_long_wall'
    timeout_sec = 35.

    def _long_wall(self, obs, position, yaw):
        """Find a measured wall going forward beyond C, set back to its right."""
        turn = rotation(yaw)
        left = np.array((-self.forward[1], self.forward[0]))
        candidates = []
        for face in obs.physical_faces:
            start, end = position+turn@face.start, position+turn@face.end
            delta = end-start
            length = np.linalg.norm(delta)
            if length < .55 or delta@self.forward < math.cos(math.radians(15))*length:
                continue
            inset = (self.corner-start)@left
            along = (start-self.corner)@self.forward
            if .22 <= inset <= 1.50 and -.20 <= along <= .85 and (end-self.corner)@self.forward > .65:
                candidates.append((abs(along), start, end))
        if candidates:
            return min(candidates, key=lambda item: item[0])[1:]
        return None

    @classmethod
    def plan(cls, obs, position, yaw, map_pose, grid, radius, now, *, tracked):
        wall = obs.right_wall
        if wall is None or obs.virtual_side or abs(wall.heading) > math.radians(25):
            return None
        position = np.asarray(position)
        base = rotation(yaw)
        for side in obs.physical_faces:
            if (abs(math.remainder(side.line.heading-wall.heading, math.tau)) > math.radians(8)
                    or abs(side.line.distance-wall.distance) > .12 or side.start[0] > .35
                    or not -.32 <= side.end[0] <= .75):
                continue
            axes = rotation(yaw+side.line.heading)
            f, left = axes[:,0], axes[:,1]
            corner = position+base@side.end
            # Require a connected clockwise corner or a parallel setback confirmed
            # by the scan. Do not identify C from a lone disappearing line.
            connected = obs.outside_corner is not None and math.dist(side.end, obs.outside_corner.vertex) < .18
            if not connected and not obs.protruding_side:
                continue
            delta = position-corner
            gap = delta@left
            if not .45 <= gap <= 1.05:
                continue
            angle = max(0., math.atan2(delta@f, gap))
            if angle >= math.pi/4:
                continue
            distance = np.linalg.norm(delta) if angle else gap
            angles = np.linspace(angle, math.pi/4, 22)
            arc = corner+distance*(np.sin(angles)[:, None]*f+np.cos(angles)[:, None]*left)
            lead = np.linspace(position, arc[0], max(2, math.ceil(math.dist(position, arc[0])/.04)+1))
            path = np.vstack((lead, arc[1:]))
            route = cls(corner, f.copy(), path[-1], path, now)
            if not (tracked and connected) and route._long_wall(obs, position, yaw) is None:
                continue
            mapped = map_pose[:2]+(path-position)@rotation(map_pose[2]-yaw).T
            # A continuation of the top face beyond the apparent tip invalidates C.
            probe = np.asarray(map_pose[:2])+rotation(map_pose[2]-yaw)@(corner+.35*f-position)
            if _clear(grid, [probe], radius) and _clear(grid, mapped, radius):
                return route
        return None

    def record_frame(self, stamp, camera_xy, optical_yaw):
        if (self.phase == 'observe_tip' and stamp >= self.capture_stamp and stamp > self.last_stamp
                and abs(math.remainder(_heading(self.corner-camera_xy)-optical_yaw, math.tau)) <= math.radians(8)):
            self.last_stamp = stamp
            self.frames += 1

    def _merge_path(self, wall, pos, gap):
        start, end = wall
        tangent = (end-start)/np.linalg.norm(end-start)
        left = np.array((-tangent[1], tangent[0]))
        lane = start+gap*left
        drop = (pos-lane)@left
        # Finish tangent to the measured long wall, within its visible extent.
        advance = min(max(.55, 1.4*abs(drop)), (end-pos)@tangent-.10)
        finish = pos+advance*tangent-drop*left
        if advance < .40 or (finish-lane)@tangent < 0. or abs(drop) > 1.8*advance:
            return None
        control = finish-min(.40, advance*.45)*tangent
        steps = max(2, math.ceil(2*max(math.dist(pos, control), math.dist(control, finish))/.04))
        t = np.linspace(0., 1., steps+1)[:, None]
        return (1-t)**2*pos+2*(1-t)*t*control+t*t*finish

    def _motion_clear(self, grid, points, radius, map_heading, cfg):
        return _clear(grid, points, radius)

    def _inspection_turn(self, error, cfg):
        return float(np.clip(1.5*error, -cfg.inspection_turn_rad_s, cfg.inspection_turn_rad_s))

    def command(self, obs, position, yaw, map_pose, grid, radius, cfg, now, stopped, ros_time, mount):
        pos = np.asarray(position)
        if grid is None or map_pose is None or now-self.started > self.timeout_sec:
            self.failure = 'protrusion_exit_map_unavailable' if grid is None or map_pose is None else self.phase+'_timeout'
            return 0., 0.
        xy = np.asarray(map_pose[:2])
        to_map = rotation(map_pose[2]-yaw)
        map_heading = _heading(self.forward)+map_pose[2]-yaw
        if not self._motion_clear(grid, [xy], radius, map_heading, cfg):
            self.failure = 'protrusion_exit_obstructed'
            return 0., 0.
        if self.phase == 'to_tip' and math.dist(pos, self.stop) <= .035:
            self.phase = 'settle_at_tip'
        if self.phase in ('settle_at_tip', 'aim_at_tip', 'observe_tip', 'find_long_wall', 'turn_left_to_merge'):
            if math.dist(pos, self.stop) > .09:
                self.failure = 'protrusion_exit_stop_position_lost'
                return 0., 0.
        if self.phase == 'settle_at_tip':
            if stopped:
                self.phase = 'aim_at_tip'
            return 0., 0.
        if self.phase in ('aim_at_tip', 'observe_tip'):
            camera_xy = pos+rotation(yaw)@mount[:2]
            ray = self.corner-camera_xy
            if np.linalg.norm(ray) <= .12:
                self.failure = 'protrusion_exit_camera_position_invalid'
                return 0., 0.
            sight_end = self.corner-ray/np.linalg.norm(ray)*max(.10, 2*grid.resolution)
            if not known_line_of_sight(grid, *(xy+to_map@(camera_xy-pos)), *(xy+to_map@(sight_end-pos))):
                self.phase, self.frames = 'aim_at_tip', 0
                return 0., 0.
            error = math.remainder(_heading(ray)-mount[2]-yaw, math.tau)
            if abs(error) > math.radians(4):
                self.phase, self.frames = 'aim_at_tip', 0
                return 0., self._inspection_turn(error, cfg)
            if self.phase == 'observe_tip' and not stopped:
                self.phase, self.frames = 'aim_at_tip', 0
            if self.phase == 'aim_at_tip' and stopped:
                self.phase, self.capture_stamp = 'observe_tip', ros_time
            if self.phase == 'observe_tip' and self.frames >= 3:
                self.phase = self.after_observation
            return 0., 0.
        if self.phase == 'find_long_wall':
            wall = self._long_wall(obs, pos, yaw)
            if wall is not None:
                path = self._merge_path(wall, pos, cfg.target_distance_m)
                if path is not None and _clear(grid, xy+(path-pos)@to_map.T, radius):
                    self.path, self.index, self.phase = path, 0, 'turn_left_to_merge'
            return 0., 0.
        self.index += int(np.argmin(np.linalg.norm(self.path[self.index:]-pos, axis=1)))
        remaining = self.path[self.index:]
        if (math.dist(pos, remaining[0]) > .18 or
                not self._motion_clear(grid, xy+(remaining-pos)@to_map.T, radius, map_heading, cfg)):
            self.failure = 'protrusion_exit_path_obstructed'
            return 0., 0.
        if self.phase == 'merge_long_wall' and math.dist(pos, self.path[-1]) < .05:
            # Require the actual right wall at handoff, not C-D or an unrelated face.
            wall = obs.right_wall
            if (wall is not None and not obs.virtual_side and abs(wall.distance-cfg.target_distance_m) < .12
                    and abs(wall.heading) < math.radians(15)):
                self.complete = True
            return 0., 0.
        distances = np.linalg.norm(remaining-pos, axis=1)
        ahead = np.flatnonzero(distances >= .15)
        goal = remaining[ahead[0]] if len(ahead) else remaining[-1]
        error = math.remainder(_heading(goal-pos)-yaw, math.tau)
        if self.phase == 'turn_left_to_merge':
            if abs(error) > math.radians(8):
                if error < 0.:
                    self.failure = 'protrusion_exit_left_turn_unavailable'
                    return 0., 0.
                return 0., min(cfg.max_turn_rad_s, 1.5*error)
            self.phase = 'merge_long_wall'
        if obs.front_distance <= max(.42, radius+.18):
            return 0., 0.
        curvature = 2*math.sin(error)/max(.08, math.dist(pos, goal))
        speed = min(cfg.follow_speed_m_s, .16, cfg.max_turn_rad_s/max(.01, abs(curvature)))
        turn = speed*curvature
        times = np.linspace(0., .8, 5)
        chord = speed*times*np.sinc(turn*times/(2*math.pi))
        angle = map_pose[2]+turn*times/2
        arc = xy+np.column_stack((chord*np.cos(angle), chord*np.sin(angle)))
        if self._motion_clear(grid, arc, radius, map_heading, cfg):
            return speed, turn
        self.failure = 'protrusion_exit_arc_obstructed'
        return 0., 0.
