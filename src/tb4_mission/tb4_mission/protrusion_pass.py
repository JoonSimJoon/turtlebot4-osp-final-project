"""Enter a protruding wall section along the offset of its leading B-to-A diagonal."""

from dataclasses import dataclass
import math

import numpy as np

from .surface_navigation import surface_path_clear


def _axis(angle):
    return np.array((math.cos(angle), math.sin(angle)))


def _line(start, end):
    return np.linspace(start, end, max(2, math.ceil(math.dist(start, end)/.05)+1))


def _clear(grid, points, radius):
    return surface_path_clear(grid, ((x, y, 0.) for x, y in points), radius)


@dataclass
class ProtrusionPass:
    wall_start: np.ndarray
    tip: np.ndarray
    forward: np.ndarray
    path: np.ndarray
    started: float
    index: int = 0
    complete: bool = False
    exit_heading: float | None = None
    exit_gap: float | None = None

    @classmethod
    def approach(cls, observation, pose, grid, radius, now, standoff):
        """A finite leading face attached to the tracked wall, with free space past its tip."""
        wall = observation.right_wall
        if wall is None or observation.virtual_side or abs(wall.heading) > math.radians(18):
            return None
        position = np.array(pose[:2])
        base_forward, base_left = _axis(pose[2]), _axis(pose[2]+math.pi/2)
        to_map = np.column_stack((base_forward, base_left))
        for side in observation.physical_faces:
            if (abs(math.remainder(side.line.heading-wall.heading, math.tau)) > math.radians(8)
                    or abs(side.line.distance-wall.distance) > .12):
                continue
            forward = _axis(side.line.heading)
            left = _axis(side.line.heading+math.pi/2)
            for face in observation.physical_faces:
                bend = math.remainder(face.line.heading-side.line.heading, math.tau)
                if not math.radians(68) <= bend <= math.radians(112):
                    continue
                # A measured transverse face must lead from this same wall to A.
                attached = math.dist(side.end, face.start) <= .18
                if not attached:
                    attached = any(math.dist(side.end, part.start) <= .18 and
                                   math.dist(part.end, face.start) <= .18 and
                                   abs(math.remainder(part.line.heading-face.line.heading, math.tau))
                                   <= math.radians(25) for part in observation.physical_faces)
                if not attached:
                    continue
                tip = face.end
                depth = (tip-side.start)@left
                if not .25 <= depth <= 1.50 or not .55 <= tip@forward <= 2.2:
                    continue
                if not _clear(grid, [position+to_map@(tip+.45*left)], radius):
                    continue
                route = cls._entry_lane(side, tip, forward, left, depth, position, to_map,
                                       grid, radius, standoff, now)
                if route is not None:
                    return route
        return None

    @classmethod
    def _entry_lane(cls, side, tip, forward, left, depth, position, to_map, grid, radius, standoff, now):
        # B lies on the observed incoming wall, upstream of its junction with the front face.
        foot = tip-depth*left
        available = (foot-side.start)@forward
        for angle in (30, 35, 40, 45):
            run = min(depth/math.tan(math.radians(angle)), available)
            if run < depth:
                return None
            start = foot-run*forward
            if (side.end-start)@forward < .12:
                continue
            tangent = (tip-start)/math.hypot(run, depth)
            normal = np.array((-tangent[1], tangent[0]))
            # Intersect the offset diagonal with the robot's incoming lane and
            # the parallel lane past A. All geometry here is in the robot frame.
            entry_distance = (standoff+start@normal)/(forward@normal)
            end = tip+standoff*left
            join = end+forward*((standoff-(end-tip)@normal)/(forward@normal))
            if entry_distance < -.025:
                continue
            entry = max(0., entry_distance)*forward
            if (join-entry)@tangent < .20:
                continue
            points = np.vstack((_line(np.zeros(2), entry), _line(entry, join)[1:],
                                _line(join, end)[1:]))
            path = position+points@to_map.T
            if _clear(grid, path, radius):
                return cls(position+to_map@start, position+to_map@tip, to_map@forward, path, now)
        return None

    def _parallel_path(self, observation, pose, grid, radius):
        """Follow the measured outgoing face from the lateral offset already reached."""
        pos = np.array(pose[:2])
        f, l = _axis(pose[2]), _axis(pose[2]+math.pi/2)
        for face in observation.physical_faces:
            start = pos + f*face.start[0] + l*face.start[1]
            end = pos + f*face.end[0] + l*face.end[1]
            delta = end-start
            length = np.linalg.norm(delta)
            if (length < .01 or math.dist(start, self.tip) > .24 or
                    delta @ self.forward < math.cos(math.radians(18))*length):
                continue
            tangent = delta/length
            normal = np.array((-tangent[1], tangent[0]))
            # Continue on the lane already reached. Moving the camera to a second
            # lateral offset here caused another outward turn after the first bend.
            gap = float((pos-start) @ normal)
            if gap <= radius:
                continue
            rejoin = start+min(.32, .55*length)*tangent+gap*normal
            if (rejoin-pos) @ tangent <= 0.:
                continue
            path = _line(pos, rejoin)
            if _clear(grid, path, radius):
                self.exit_gap = gap
                self.exit_heading = math.atan2(tangent[1], tangent[0])
                return path
        return None

    def step(self, observation, pose, grid, radius, cfg, now):
        """Return a velocity pair, or None to hand control back to the wall follower."""
        if pose is None or grid is None or now-self.started > 25.:
            return None
        pos = np.array(pose[:2])
        distance_to_end = np.linalg.norm(pos-self.path[-1])
        if observation.front_distance <= max(.42, radius+.18):
            return None
        if self.exit_heading is not None and distance_to_end < .075:
            self.complete = observation.rotation_clear and _clear(grid, [pos], radius)
            return None
        if self.exit_heading is None and distance_to_end < .055:
            path = self._parallel_path(observation, pose, grid, radius)
            if path is not None:
                self.path, self.index = path, 0
            elif distance_to_end < .04:
                return None
        self.index += int(np.argmin(np.linalg.norm(self.path[self.index:]-pos, axis=1)))
        if math.dist(pos, self.path[self.index]) > .22 or not _clear(grid, [pos], radius):
            return None
        remaining = self.path[self.index:]
        if not _clear(grid, remaining, radius):
            return None
        distances = np.linalg.norm(remaining-pos, axis=1)
        lookahead = .16
        ahead = np.flatnonzero(distances >= lookahead)
        goal = remaining[ahead[0]] if len(ahead) else remaining[-1]
        dx, dy = goal-pos
        error = math.remainder(math.atan2(dy, dx)-pose[2], math.tau)
        limit = cfg.max_turn_rad_s
        if abs(error) > math.radians(55):
            return 0., math.copysign(limit, error)
        curvature = 2*math.sin(error)/max(.08, math.hypot(dx, dy))
        speed = min(cfg.follow_speed_m_s, .16, limit/max(.01, abs(curvature)))
        turn = speed*curvature
        # Check the actual commanded arc as well as the reference curve on each update.
        times = np.linspace(0., .8, 5)
        middle = pose[2]+turn*times/2
        chord = speed*times*np.sinc(turn*times/(2*math.pi))
        arc = pos + np.column_stack((chord*np.cos(middle), chord*np.sin(middle)))
        return (speed, turn) if _clear(grid, arc, radius) else None
