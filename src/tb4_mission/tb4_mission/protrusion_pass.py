"""A short, two-stage camera pass planned from the current scan and SLAM grid."""

from dataclasses import dataclass
import math

import numpy as np

from .surface_navigation import surface_path_clear


def _axis(angle):
    return np.array((math.cos(angle), math.sin(angle)))


def _curve(a, b, c, d):
    # The derivative is bounded by three times the largest control-polygon edge.
    steps = math.ceil(3*max(math.dist(a, b), math.dist(b, c), math.dist(c, d))/.05)
    t = np.linspace(0., 1., max(2, steps+1))[:, None]
    return (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d


def _clear(grid, points, radius):
    return surface_path_clear(grid, ((x, y, 0.) for x, y in points), radius)


@dataclass
class ProtrusionPass:
    tip: np.ndarray
    forward: np.ndarray
    left: np.ndarray
    path: np.ndarray
    started: float
    half_fov: float = math.radians(28.)
    viewing: bool = False
    index: int = 0
    complete: bool = False

    @classmethod
    def approach(cls, observation, pose, grid, radius, now, half_fov):
        """A finite leading face attached to the tracked wall, with free space past its tip."""
        wall = observation.right_wall
        if wall is None or observation.virtual_side or abs(wall.heading) > math.radians(18):
            return None
        if not .82 <= observation.front_distance <= 1.40:
            return None
        position = np.array(pose[:2])
        heading = pose[2]+wall.heading
        forward, left = _axis(heading), _axis(heading+math.pi/2)
        base_forward, base_left = _axis(pose[2]), _axis(pose[2]+math.pi/2)
        for face in observation.physical_faces:
            bend = math.remainder(face.line.heading-wall.heading, math.tau)
            if not math.radians(68) <= bend <= math.radians(112):
                continue
            # Near end must lie on the incoming wall; the other end must reach our lane.
            lateral = _axis(wall.heading+math.pi/2)
            if (not -.24 <= face.end @ lateral <= .48
                    or abs(face.end[0]-observation.front_distance) > .25):
                continue
            attached = abs(face.start @ lateral+wall.distance) <= .18
            if not attached:
                # Real scans often split one transverse face around a shallow step.
                attached = any(abs(part.start @ lateral+wall.distance) <= .18 and
                               math.dist(part.end, face.start) <= .18 and
                               abs(math.remainder(part.line.heading-face.line.heading, math.tau)) <= math.radians(25)
                               for part in observation.physical_faces)
            if not attached:
                continue
            tip = position + face.end[0]*base_forward + face.end[1]*base_left
            # Checking beyond the tip rejects a clipped fragment of a continuous wall.
            if not _clear(grid, [tip+.45*left], radius):
                continue
            # The outgoing length is still occluded. Approach a compact scouting pose.
            stand = tip-.62*forward+.44*left
            path = _curve(position, position+.38*base_forward, stand-.35*forward, stand)
            if _clear(grid, path, radius):
                return cls(tip, forward, left, path, now, half_fov)
        return None

    def _view_path(self, observation, pose, standoff, grid, radius):
        """Use only the visible length of a connected outgoing face to aim the camera."""
        pos = np.array(pose[:2])
        f, l = _axis(pose[2]), _axis(pose[2]+math.pi/2)
        for face in observation.physical_faces:
            start = pos + f*face.start[0] + l*face.start[1]
            end = pos + f*face.end[0] + l*face.end[1]
            delta = end-start
            if (math.dist(start, self.tip) > .24 or
                    delta @ self.forward < math.cos(math.radians(18))*np.linalg.norm(delta)):
                continue
            tangent = delta/np.linalg.norm(delta)
            normal = np.array((-tangent[1], tangent[0]))
            for offset in (.44, .48, .52, .56, .60, .64, .68, .72):
                view = start-.31*tangent+offset*normal
                near_ray = (start-view)/np.linalg.norm(start-view)
                far_ray = (end-view)/np.linalg.norm(end-view)
                sight = near_ray+far_ray
                sight /= np.linalg.norm(sight)
                entry, leave = view-.07*sight, view+.07*sight
                # Both measured ends must fit throughout the straight exposure.
                rays = np.array([point-at for at in (entry, leave) for point in (start, end)])
                distances = np.linalg.norm(rays, axis=1)
                rays /= distances[:, None]
                if (distances.min() < .60 or distances.max() > 1.8 or np.min(-rays @ normal) < .50
                        or np.min(rays @ sight) < math.cos(self.half_fov-math.radians(3))):
                    continue
                exit_point = start+min(.32, .55*np.linalg.norm(delta))*tangent+standoff*normal
                path = np.vstack((_curve(pos, pos+.10*f, entry-.08*sight, entry),
                                  np.linspace(entry, leave, 7)[1:],
                                  _curve(leave, leave+.12*sight, exit_point-.19*tangent, exit_point)[1:]))
                if _clear(grid, path, radius):
                    return path
        return None

    def step(self, observation, pose, grid, radius, cfg, now):
        """Return a velocity pair, or None to hand control back to the wall follower."""
        if pose is None or grid is None or now-self.started > 25. or observation.front_distance <= max(.42, radius+.18):
            return None
        pos = np.array(pose[:2])
        distance_to_end = np.linalg.norm(pos-self.path[-1])
        if self.viewing and distance_to_end < .075:
            self.complete = True
            return None
        if not self.viewing and distance_to_end < .12:
            path = self._view_path(observation, pose, (cfg.outside_min_distance_m+cfg.outside_max_distance_m)/2,
                                   grid, radius)
            if path is not None:
                self.path, self.index, self.viewing = path, 0, True
            elif distance_to_end < .06:
                return None
        self.index += int(np.argmin(np.linalg.norm(self.path[self.index:]-pos, axis=1)))
        if math.dist(pos, self.path[self.index]) > .22 or not _clear(grid, [pos], radius):
            return None
        remaining = self.path[self.index:]
        if not _clear(grid, remaining, radius):
            return None
        distances = np.linalg.norm(remaining-pos, axis=1)
        # A long lookahead cuts across the short exposure segment before the camera aligns.
        lookahead = .09 if self.viewing else .16
        ahead = np.flatnonzero(distances >= lookahead)
        goal = remaining[ahead[0]] if len(ahead) else remaining[-1]
        dx, dy = goal-pos
        error = math.remainder(math.atan2(dy, dx)-pose[2], math.tau)
        limit = cfg.max_turn_rad_s
        if abs(error) > math.radians(55):
            return 0., math.copysign(limit, error)
        curvature = 2*math.sin(error)/max(.08, math.hypot(dx, dy))
        speed = min(cfg.follow_speed_m_s, .14, limit/max(.01, abs(curvature)))
        turn = speed*curvature
        # Check the actual commanded arc as well as the reference curve on each update.
        times = np.linspace(0., .8, 5)
        middle = pose[2]+turn*times/2
        chord = speed*times*np.sinc(turn*times/(2*math.pi))
        arc = pos + np.column_stack((chord*np.cos(middle), chord*np.sin(middle)))
        return (speed, turn) if _clear(grid, arc, radius) else None
