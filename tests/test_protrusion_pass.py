import math
from dataclasses import replace

import numpy as np
import pytest

from tb4_mission.corner_diagonal import CornerDiagonal
from tb4_mission.frontier import GridMap
from tb4_mission.right_wall import RightWallFollower, WallObservation, WallSettings, _segment, observe_walls
from test_right_wall import scan_outline


def live_grid():
    cells = np.full((100, 140), -1, dtype=np.int8)
    return GridMap(140, 100, .05, -2., -2., 0., cells.ravel())


def update_from_scan(grid, scan, x, y, yaw):
    # Only carve space up to the first return. Cells behind it stay unknown.
    angles = yaw + np.arange(len(scan.ranges))*scan.angle_increment
    distance = np.asarray(scan.ranges)
    samples = np.arange(.02, 3., .024)
    ix = np.floor((x+np.cos(angles)[:, None]*samples-grid.origin_x)/grid.resolution).astype(int)
    iy = np.floor((y+np.sin(angles)[:, None]*samples-grid.origin_y)/grid.resolution).astype(int)
    free = ((samples < distance[:, None]-.04) & (ix >= 0) & (iy >= 0) & (ix < grid.width) & (iy < grid.height))
    grid.data[iy[free]*grid.width+ix[free]] = 0
    hits = distance < 3.
    for angle, d in zip(angles[hits], distance[hits]):
        col, row = grid.world_to_cell(x+d*math.cos(angle), y+d*math.sin(angle))
        if grid.inside(col, row):
            grid.data[row*grid.width+col] = 100


outline = [(-3., -.85), (1.44, -.85), (1.44, -.18), (2.14, -.18), (2.14, -.85), (4., -.85)]


def observation(grid, x, y, yaw, vertices=outline):
    scan = scan_outline((x, y), yaw, vertices)
    update_from_scan(grid, scan, x, y, yaw)
    return observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .86)


def test_pass_from_unknown_grid_continues_forward_without_a_camera_turn():
    grid = live_grid()
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x = y = yaw = 0.
    states = []
    passing_offsets = []
    max_left = inward = 0.
    for step in range(180):
        obs = observation(grid, x, y, yaw)
        v, w = follower.command(obs, yaw, step*.2, position=(x, y), map_pose=(x, y, yaw), grid=grid)
        if not states or states[-1] != follower.state:
            states.append(follower.state)
        if follower.state == 'passing_protrusion':
            passing_offsets.append(y)
            assert v > 0.
            assert abs(yaw) < math.radians(25)
        max_left = max(max_left, y)
        inward = max(inward, max_left-y)
        if follower.pass_completed:
            break
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
    assert states == ['approaching_protrusion', 'passing_protrusion', 'following']
    assert follower.pass_completed and x > 1.6
    assert max(passing_offsets)-min(passing_offsets) < .04  # No second lateral bend to frame the wall.
    assert min(passing_offsets)+.18 == pytest.approx(.78, abs=.04)
    assert max_left < .68  # Compact pass around the tip.
    assert inward < .11  # The camera exposure must not pull the robot back to the close lane.


def test_entry_uses_incoming_wall_and_first_outer_tip():
    grid = live_grid()
    obs = observation(grid, 0., 0., 0.)
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    follower.command(obs, 0., 0., position=(0., 0.), grid=grid, map_pose=(0., 0., 0.))
    route = follower.protrusion_pass
    assert route is not None and follower.diagonal is None
    assert route.wall_start[1] == pytest.approx(-.85, abs=.025)
    assert route.wall_start[0] < 1.44
    assert route.tip == pytest.approx((1.44, -.18), abs=.025)
    tangent = route.tip-route.wall_start
    tangent /= np.linalg.norm(tangent)
    assert math.degrees(math.atan2(tangent[1], tangent[0])) == pytest.approx(30., abs=.1)
    normal = np.array((-tangent[1], tangent[0]))
    lane = route.path[np.abs((route.path-route.wall_start)@normal-.78) < .001]
    assert (lane[-1]-lane[0])@tangent > .75
    assert np.min(np.diff(route.path[:,0])) >= -1e-9


def test_receding_face_at_the_exit_does_not_start_an_entry():
    grid = live_grid()
    obs = observation(grid, 0., 0., 0., [(-3., -.85), (1.44, -.85), (1.44, -1.52), (4., -1.52)])
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    follower.command(obs, 0., 0., grid=grid, map_pose=(0., 0., 0.))
    assert follower.protrusion_pass is None


@pytest.mark.parametrize('condition', ['unknown', 'occupied', 'continuous_wall', 'virtual_side'])
def test_requires_measured_tip_and_known_left_clearance(condition):
    grid = live_grid()
    walls = outline if condition != 'continuous_wall' else [(-3., -.65), (1.24, -.65), (1.24, 3.)]
    obs = observation(grid, 0., 0., 0., walls)
    if condition == 'virtual_side':
        obs = replace(obs, virtual_side=True)
    if condition in ('unknown', 'occupied'):
        col, row = grid.world_to_cell(1.44, .60)
        grid.data[row*grid.width+col] = -1 if condition == 'unknown' else 100
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    follower.command(obs, 0., 0., grid=grid, map_pose=(0., 0., 0.))
    assert follower.protrusion_pass is None
    assert follower.state == ('following_diagonal' if condition == 'continuous_wall' else 'following')


@pytest.mark.parametrize('condition', ['new_obstacle', 'hidden_side'])
def test_abandons_the_pass_if_live_evidence_no_longer_supports_it(condition):
    grid = live_grid()
    obs = observation(grid, 0., 0., 0.)
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    follower.command(obs, 0., 0., grid=grid, map_pose=(0., 0., 0.))
    route = follower.protrusion_pass
    assert route is not None
    end = route.path[-1]
    if condition == 'new_obstacle':
        col, row = grid.world_to_cell(*end)
        grid.data[row*grid.width+col] = 100
        pose = (0., 0., 0.)
    else:
        pose = (*end, 0.)
        obs = replace(obs, physical_faces=())
    assert follower.command(obs, 0., .2, grid=grid, map_pose=pose) == (0., 0.)
    assert follower.state == 'following' and not follower.pass_completed


@pytest.mark.parametrize('new_value', [-1, 100])
def test_diagonal_rechecks_entire_chord_on_each_grid_update(new_value):
    grid = live_grid()
    obs = observation(grid, 0., 0., 0., [(-3., -.65), (1.24, -.65), (1.24, 2.5)])
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    # Test independent odometry and map origins and headings.
    pos, yaw = (3., 4.), math.pi/2
    follower.command(obs, yaw, 0., position=pos, grid=grid, map_pose=(0., 0., 0.))
    route = follower.diagonal
    assert route is not None
    dx, dy = (route.entry+route.exit)/2-pos
    i, j = grid.world_to_cell(dy, -dx)
    grid.data[j*grid.width+i] = new_value
    assert follower.command(obs, yaw, .2, position=pos, grid=grid, map_pose=(0.,0.,0.)) == (0.,0.)
    assert follower.diagonal is None and not route.complete


@pytest.mark.parametrize('scenario', ['clear', 'obstructed_merge', 'missing_long_wall', 'no_frames'])
def test_trailing_corner_inspection_and_direct_merge(scenario):
    grid = live_grid()
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x = y = yaw = v = w = 0.
    route = None
    states, merge_headings = [], []
    for tick in range(290):
        now = tick*.2
        obs = observation(grid, x, y, yaw)
        if route is not None:
            if route.phase == 'observe_tip':
                assert v == w == 0.
                assert math.dist((x,y), route.stop) < .04
                ray = route.corner-(x,y)
                assert abs(math.remainder(math.atan2(ray[1], ray[0])-yaw, math.tau)) < math.radians(5)
                before = route.frames
                route.record_frame(route.capture_stamp-1., (x,y), yaw)
                route.record_frame(now, (x,y), yaw+math.pi/2)
                assert route.frames == before
                if scenario != 'no_frames':
                    route.record_frame(now, (x,y), yaw)
                    route.record_frame(now, (x,y), yaw)
                    assert route.frames == before+1
            if route.phase == 'find_long_wall' and scenario == 'missing_long_wall':
                obs = replace(obs, physical_faces=())
            if route.phase == 'merge_long_wall' and scenario == 'obstructed_merge':
                col,row = grid.world_to_cell(*route.path[-1])
                grid.data[row*grid.width+col] = -1
        previous = follower.state
        v,w = follower.command(obs,yaw,now,position=(x,y),map_pose=(x,y,yaw),grid=grid,
                               stopped=abs(v)<.02 and abs(w)<.06)
        if follower.protrusion_exit is not None:
            route = follower.protrusion_exit
        if previous != follower.state and route is not None:
            states.append(follower.state)
        if follower.state == 'turn_left_to_merge':
            assert v == 0. and w >= 0.
        if follower.state == 'merge_long_wall' and v > 0.:
            merge_headings.append(yaw)
        if follower.failure or (route is not None and route.complete):
            break
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
    assert route is not None
    assert route.corner == pytest.approx((2.14, -.18), abs=.04)
    stop_vector = route.stop-route.corner
    assert math.degrees(math.atan2(stop_vector[1],stop_vector[0])) == pytest.approx(45., abs=1.)
    if scenario != 'clear':
        assert not route.complete and follower.failure and v == w == 0.
        if scenario != 'obstructed_merge':
            assert 'merge_long_wall' not in states
        return
    assert states == ['to_tip','settle_at_tip','aim_at_tip','observe_tip','find_long_wall',
                      'turn_left_to_merge','merge_long_wall','following']
    assert route.complete and route.frames >= 3 and not follower.diagonal_right_exit
    assert x > route.corner[0] and .80 <= y+.85 <= .92
    assert merge_headings and all(-math.pi/2 < angle < .05 for angle in merge_headings)


@pytest.mark.parametrize('vertex_x, sign', [(1.24, 1.), (-.08, -1.)])
def test_virtual_wall_endpoints_and_feedback_on_both_bends(vertex_x, sign):
    cfg = WallSettings()
    grid = live_grid()
    grid.data[:] = 0
    vertex = np.array((vertex_x, -.68))
    side = _segment(vertex-[2., 0.], vertex)
    outgoing = _segment(vertex, vertex+[0., sign*1.8])
    obs = WallObservation(math.inf, None, side.line, physical_faces=(side, outgoing))
    route = CornerDiagonal.plan(obs, (0., 0.), 0., (0., 0., 0.), grid, .22, cfg, 0., None)
    assert route is not None
    assert side.distance_to(route.wall_start) < .001
    assert outgoing.distance_to(route.wall_end) < .001
    tangent = route.wall_end-route.wall_start
    tangent /= np.linalg.norm(tangent)
    normal = np.array((-tangent[1], tangent[0]))
    for point in (route.entry, route.exit):
        assert (point-route.wall_start)@normal == pytest.approx(cfg.corner_standoff_m)
    route.on_chord = True
    yaw = math.atan2(tangent[1], tangent[0])
    for offset in (0., -.06, .06):
        position = (route.entry+route.exit)/2+offset*normal
        speed, turn = route.command(obs, position, yaw, (*position, yaw), grid, .22, cfg, 1.)
        assert speed > 0.
        if offset == 0.:
            assert turn == pytest.approx(0., abs=1e-8)
        else:
            assert turn*offset < 0.
