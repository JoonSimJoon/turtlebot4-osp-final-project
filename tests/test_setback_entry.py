import math
from dataclasses import replace

import numpy as np
import pytest

from tb4_mission.corner_diagonal import rotation
from tb4_mission.frontier import GridMap
from tb4_mission.right_wall import WallSettings, observe_walls
from tb4_mission.setback_entry import SetbackEntry
from tb4_mission.straight_wall import StraightWallFollower
from test_protrusion_pass import update_from_scan
from test_right_wall import scan_outline


CFG = replace(WallSettings(), min_distance_m=.90, target_distance_m=.95, max_distance_m=1.,
              detection_range_m=2.50)
WALL = [(-4., -.95), (0., -.95), (0., -1.62), (7., -1.62)]


def observe(pos, yaw, walls):
    scan = scan_outline(pos, yaw, walls)
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, CFG.target_distance_m,
                        pass_right_margin=.01, detection_range_m=CFG.detection_range_m)
    return scan, obs


@pytest.mark.parametrize('late', [False, True])
def test_joins_from_current_pose_with_online_map(late):
    # Start either on the room approach or with the 08:11 run's 0.53 m overrun.
    x, y, yaw = (.53, 0., 0.) if late else (-1.6, .6, -math.pi/2)
    follower = StraightWallFollower(CFG)
    grid = GridMap(190, 150, .05, -3., -4., 0., np.full(190*150, -1, dtype=np.int8))
    axes = rotation(.7)
    shift = np.array([3., 4.])
    if late:
        follower.state = 'following'
        follower.wall_origin = shift+axes@(-1., -.95)
        follower.wall_heading = .7
        follower.wall_history.append((follower.wall_origin, .7))
        follower.wall_endpoint = shift+axes@(0., -.95)
    states = []
    for i in range(350):
        scan, obs = observe((x, y), yaw, WALL)
        update_from_scan(grid, scan, x, y, yaw)
        if late and i < 5:
            # Far wall is occluded for the first second, after the old entry point.
            obs = replace(obs, right_wall=None, outside_corner=None, physical_faces=())
        v, w = follower.command(obs, yaw+.7, i*.2, position=shift+axes@(x, y),
                                grid=grid, map_pose=(x, y, yaw))
        if not states or states[-1] != follower.state:
            states.append(follower.state)
        assert not follower.failure
        if late and i < 5:
            assert v > 0. and abs(w) < 1e-6
        if follower.state == 'setback_join_long_wall':
            assert v > 0.
            assert abs(w) <= CFG.max_turn_rad_s
        if follower.state == 'following' and 'setback_join_long_wall' in states:
            assert .90 <= y+1.62 <= 1.01 and abs(yaw) < math.radians(12)
            assert states[-3:] == ['seeking_setback_wall', 'setback_join_long_wall', 'following']
            break
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
    else:
        pytest.fail(f'Failed to hand off: {states}, pose {(x, y, yaw)}')


@pytest.mark.parametrize('case', ['confirmed', 'two_fresh_scans', 'old_baseline', 'short_pocket',
                                  'single_corner', 'continuous_wall', 'unknown_lane', 'scan_obstacle'])
def test_confirmed_geometry_and_clearance(case):
    pos = np.array([.55, 0.])
    walls = WALL.copy()
    if case == 'short_pocket':
        walls[-1] = (.8, -1.62)
    if case == 'single_corner':
        walls.pop()
    _, obs = observe(pos, 0., walls)
    grid = GridMap(180, 140, .05, -3., -3., 0., np.zeros(180*140, dtype=np.int8))
    f = StraightWallFollower(CFG)
    f.state = 'following'
    if case == 'old_baseline':
        f.wall_history.append((np.array([-2., -1.62]), 0.))
    f._start_setback_probe(np.array([0., -.95]), 0., pos, 0.)
    if case in ('continuous_wall', 'unknown_lane'):
        cell = (.35, -.95) if case == 'continuous_wall' else (.78, 0.)
        col, row = grid.world_to_cell(*cell)
        grid.data[row*grid.width+col] = 100 if case == 'continuous_wall' else -1
    if case == 'scan_obstacle':
        obs = replace(obs, passing_points=np.array([[.44, .06]]))
    for i in range(3):
        stamp = 1 if case == 'two_fresh_scans' else i
        v, w = f.command(replace(obs, scan_stamp=stamp), 0., .2*i, position=pos, grid=grid, map_pose=(*pos, 0.))
        if case in ('scan_obstacle', 'unknown_lane'):
            assert v == w == 0.
    if case == 'two_fresh_scans':
        assert f.protrusion_exit is None
        f.command(replace(obs, scan_stamp=2), 0., .6, position=pos, grid=grid, map_pose=(*pos, 0.))
    assert isinstance(f.protrusion_exit, SetbackEntry) == (case in (
        'confirmed', 'two_fresh_scans', 'scan_obstacle', 'unknown_lane'))


@pytest.mark.parametrize('obstructed', [False, True])
def test_probe_without_parallel_wall_recovers_or_stops_for_blocked_lane(obstructed):
    pos = np.array([.53, 0.])
    _, obs = observe(pos, 0., WALL[:3])
    obs = replace(obs, outside_corner=None, physical_faces=(), right_wall=None)
    grid = GridMap(140, 140, .05, -3., -3., 0., np.zeros(140*140, dtype=np.int8))
    if obstructed:
        col, row = grid.world_to_cell(.80, 0.)
        grid.data[row*grid.width+col] = -1
    f = StraightWallFollower(CFG)
    f._start_setback_probe(np.array([0., -.95]), 0., pos, 0.)
    for i in range(36):
        v, w = f.command(obs, 0., .2*i, position=pos, grid=grid, map_pose=(*pos, 0.))
        if obstructed:
            assert v == w == 0.
        if f.state != 'seeking_setback_wall':
            break
        pos[0] += .2*v
    if obstructed:
        assert f.state == 'searching_clear_route' and f.escape_reason == 'setback_probe_lane_obstructed'
    else:
        assert f.state == 'searching_right_wall' and pos[0]-.53 <= .68
