"""Follow a finite virtual wall spanning two connected LiDAR faces."""

from dataclasses import dataclass
import math

import numpy as np

from .surface_navigation import surface_path_clear


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((c, -s), (s, c)))


def clear_segment(grid, start, end, radius):
    count = max(1, math.ceil(np.linalg.norm(end-start)/.05))
    return surface_path_clear(grid, ((x,y,0.) for x,y in np.linspace(start,end,count+1)), radius)


@dataclass
class CornerDiagonal:
    # Keep the maneuver in odom, then transform it into the newest grid each tick.
    entry: np.ndarray
    exit: np.ndarray
    vertex: np.ndarray
    wall_start: np.ndarray
    wall_end: np.ndarray
    outgoing_yaw: float
    clockwise: bool
    started: float
    on_chord: bool = False
    complete: bool = False

    @classmethod
    def plan(cls, obs, position, yaw, map_pose, grid, radius, cfg, now, last_vertex, incoming_gap=None):
        wall = obs.right_wall
        if wall is None or obs.virtual_side or abs(wall.heading) > math.radians(35):
            return None
        position = np.asarray(position)
        odom_rotation, map_rotation = rotation(yaw), rotation(map_pose[2])
        for side in obs.physical_faces:
            if (abs(math.remainder(side.line.heading-wall.heading, math.tau)) > math.radians(10)
                    or abs(side.line.distance-wall.distance) > .12
                    or side.start[0] > .45 or not -.42 <= side.end[0] <= 1.6):
                continue
            for outgoing in obs.physical_faces:
                bend = math.remainder(outgoing.line.heading-side.line.heading, math.tau)
                if not math.radians(70) <= abs(bend) <= math.radians(110):
                    continue
                if math.dist(side.end, outgoing.start) > .12:
                    continue
                incoming = rotation(side.line.heading)
                leaving = rotation(outgoing.line.heading)
                # Intersect the fitted lines to place both chamfer endpoints on
                # their respective faces even when the scan omits the very tip.
                vertex = side.end+incoming[:,0]*(((outgoing.start-side.end)@leaving[:,1]) /
                                                 (incoming[:,0]@leaving[:,1]))
                odom_vertex = position+odom_rotation@vertex
                if last_vertex is not None and math.dist(odom_vertex, last_vertex) < .3:
                    continue
                gap = cfg.corner_standoff_m
                approach_gap = side.line.distance if incoming_gap is None else incoming_gap
                # Construct the chamfer on the physical faces, then intersect its
                # offset line with the incoming and outgoing wall-follow lanes.
                axis = incoming[:,0]+leaving[:,0]
                axis /= np.linalg.norm(axis)
                normal = np.array((-axis[1], axis[0]))
                entry_shift = (gap-approach_gap*(normal@incoming[:,1]))/(normal@incoming[:,0])
                exit_shift = (gap-gap*(normal@leaving[:,1]))/(normal@leaving[:,0])
                side_length = (vertex-side.start)@incoming[:,0]
                next_length = (outgoing.end-vertex)@leaving[:,0]
                # Inside bends consume part of both measured faces just reaching
                # the offset lane. Leave room for the actual transition on each.
                arm = min(.45+max(0., exit_shift), side_length+min(0., entry_shift),
                          next_length-max(0., exit_shift))
                if bend < 0.:
                    # The far face of a projecting corner appears late. Shorten
                    # the virtual wall so its lane can be joined without reversing.
                    arm = min(arm, vertex@incoming[:,0]+entry_shift+.075)
                if arm < max(.12, (vertex-side.end)@incoming[:,0], (outgoing.start-vertex)@leaving[:,0]):
                    continue
                wall_start, wall_end = vertex-arm*incoming[:,0], vertex+arm*leaving[:,0]
                entry = wall_start+approach_gap*incoming[:,1]+entry_shift*incoming[:,0]
                exit_point = wall_end+gap*leaving[:,1]+exit_shift*leaving[:,0]
                if (exit_point-entry)@axis < .25:
                    continue
                if not -.15 <= entry[0] <= .65 or abs(entry[1]) > .38 or exit_point[0] < .08:
                    continue
                # If the entry has already passed, join only from the chord itself.
                joined = False
                if entry[0] < 0. and np.linalg.norm(entry) >= .09:
                    span = exit_point-entry
                    along = -np.dot(entry, span)/np.dot(span, span)
                    if not 0. <= along < 1. or np.linalg.norm(entry+along*span) > .09:
                        continue
                    joined = True
                a = np.asarray(map_pose[:2])+map_rotation@entry
                b = np.asarray(map_pose[:2])+map_rotation@exit_point
                if ((joined or clear_segment(grid, map_pose[:2], a, radius)) and
                        clear_segment(grid, map_pose[:2] if joined else a, b, radius)):
                    return cls(position+odom_rotation@entry, position+odom_rotation@exit_point,
                               odom_vertex, position+odom_rotation@wall_start, position+odom_rotation@wall_end,
                               yaw+outgoing.line.heading, bend < 0., now, on_chord=joined)
        return None

    def command(self, obs, position, yaw, map_pose, grid, radius, cfg, now):
        if grid is None or map_pose is None or now-self.started > 18. or not obs.rotation_clear:
            return None
        position = np.asarray(position)
        xy = np.asarray(map_pose[:2])
        to_map = rotation(map_pose[2]-yaw)
        entry, end = xy+to_map@(self.entry-position), xy+to_map@(self.exit-position)
        if math.dist(position, self.entry) < .09:
            self.on_chord = True
        goal = end if self.on_chord else entry
        if not clear_segment(grid, xy, goal, radius) or (not self.on_chord and not clear_segment(grid, entry, end, radius)):
            return None
        delta = goal-xy
        if self.on_chord:
            direction = self.wall_end-self.wall_start
            direction /= np.linalg.norm(direction)
            normal = np.array((-direction[1], direction[0]))
            gap_error = (position-self.wall_start)@normal-cfg.corner_standoff_m
            remaining = (self.exit-position)@direction
            if remaining < .075:
                if abs(gap_error) > .09:
                    return None
                error = math.remainder(self.outgoing_yaw-yaw, math.tau)
                if abs(error) <= math.radians(8):
                    self.complete = True
                    return None
                return 0., float(np.clip(1.5*error, -cfg.max_turn_rad_s, cfg.max_turn_rad_s))
            heading = math.atan2(direction[1], direction[0])-math.atan2(gap_error, .30)
            error = math.remainder(heading-yaw, math.tau)
        else:
            error = math.remainder(math.atan2(delta[1], delta[0])-map_pose[2], math.tau)
        if obs.front_distance <= max(.42, radius+.18):
            return None
        turn = float(np.clip(1.8*error, -cfg.max_turn_rad_s, cfg.max_turn_rad_s))
        speed = min(cfg.follow_speed_m_s, .16, np.linalg.norm(delta)) if abs(error) < math.radians(25) else 0.
        # Check the short arc actually commanded, including its tracking deviation.
        t = np.linspace(0., .8, 5)
        chord = speed*t*np.sinc(turn*t/(2*math.pi))
        angle = map_pose[2]+turn*t/2
        arc = xy+np.column_stack((chord*np.cos(angle), chord*np.sin(angle)))
        if surface_path_clear(grid, ((x,y,0.) for x,y in arc), radius):
            return speed, turn
        return None
