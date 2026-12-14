import math
from dataclasses import replace

import numpy as np
import pytest

from tb4_mission.right_wall import WallLine, WallObservation, WallSettings, _segment, observe_walls
from tb4_mission.straight_wall import StraightWallFollower
from tb4_mission.wall_bypass import WallBypass, WallLapTrace
from test_protrusion_pass import live_grid, update_from_scan
from test_right_wall import scan_outline


@pytest.mark.parametrize("box_y, obstructs, step", [(-.48, False, 0.), (0., True, 0.),
                                                     (0., True, -.50)])
def test_pass_freestanding_box_and_rejoin_original_wall(box_y, obstructs, step):
    cfg = WallSettings()
    follower = StraightWallFollower(cfg)
    follower.state = 'following'
    x, y, yaw = -.5, 0., 0.
    wall = [(-3., -.86), (2.12, -.86), (2.12, -.86+step), (5., -.86+step)]
    box = [(1.4, box_y-.10), (1.9, box_y-.10), (1.9, box_y+.10),
           (1.4, box_y+.10), (1.4, box_y-.10)]
    grid = live_grid()
    observed_states = []
    peak_offset = 0.
    for i in range(240):
        scan = scan_outline((x,y), yaw, wall)
        other = scan_outline((x,y), yaw, box)
        scan.ranges = np.minimum(scan.ranges, other.ranges)
        update_from_scan(grid, scan, x, y, yaw)
        obs = observe_walls(scan, (0.,0.,0.), (0.,0.,0.,1.), .22, cfg.target_distance_m, pass_right_margin=.02)
        obs = replace(obs, scan_stamp=i+1)
        v, w = follower.command(obs, yaw, i*.2, position=(x,y), grid=grid, map_pose=(x,y,yaw))
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
        peak_offset = max(peak_offset, abs(y))
        nearest = (np.clip(x, 1.4, 1.9), np.clip(y, box_y-.10, box_y+.10))
        assert math.dist((x,y), nearest) >= .22+.06
        if not observed_states or observed_states[-1] != follower.state:
            observed_states.append(follower.state)
        if x > 3.7:
            break
    assert observed_states == ['following', 'bypassing_obstacle', 'following'], (observed_states, x, y, yaw)
    assert x > 3.7 and abs(y-step) < .11
    if obstructs:
        assert peak_offset > .27
    else:
        assert peak_offset < .11


def test_lap_orientation_is_independent_of_start_pose():
    room = [(10.,-3.), (14.,-3.), (14.,0.), (10.,0.), (10.,-3.)]
    trace = WallLapTrace()
    for i,p in enumerate(room):
        trace.add(p, i*math.pi/2)
    assert trace.signed_area() == pytest.approx(12.)
    assert trace.boundary() == 'outer'
    trace = WallLapTrace()
    for i,p in enumerate(reversed(room)):
        trace.add(p, -i*math.pi/2)
    assert trace.signed_area() == pytest.approx(-12.)
    assert trace.boundary() == 'island'
    assert trace.encloses((12.,-1.)) and not trace.encloses((15.,-1.))
    trace = WallLapTrace()
    for x in (0., 1., 2., 1., 0.):
        trace.add((x, 0.), 0.)
    assert trace.boundary() is None


@pytest.mark.parametrize('direction, boundary', [(1, 'outer'), (-1, 'island')])
def test_lap_after_repeated_search_turns(direction, boundary):
    trace = WallLapTrace()
    room = [(10., -3.), (14., -3.), (14., 0.), (10., 0.), (10., -3.)]
    for i, point in enumerate(room[::direction]):
        heading = direction * i * math.pi / 2
        trace.add(point, heading)
        if i == 2:
            for step in range(1, 17):
                trace.add(point, heading - direction * step * math.pi / 4)
    assert trace.turn == pytest.approx(-direction * math.tau)
    assert trace.boundary() == boundary


@pytest.mark.parametrize('points', [
    [(0., 0.), (5., 0.), (5., 4.), (0., 4.), (0., 1.)],  # not back yet
    [(0., 0.), (8., 0.), (8., .2), (0., .2), (0., 0.)],  # out and back
    [(0., 0.), (4., 0.), (4., 3.), (2., 1.), (0., 3.), (0., 0.)],  # centre outside
    [(0., 0.), (4., 0.), (4., 4.), (0., 4.)] * 2 + [(0., 0.)],  # ambiguous winding
])
def test_uncertain_heading_requires_one_unambiguous_closed_loop(points):
    trace = WallLapTrace()
    for point in points:
        trace.add(point, 0.)
    assert trace.boundary() is None


def test_depart_clockwise_island_and_acquire_separate_wall():
    trace = WallLapTrace()
    for i in range(49):
        angle = math.pi/2-i*math.tau/48
        trace.add((1.05*math.cos(angle), 1.05*math.sin(angle)), angle-math.pi/2)
    follower = StraightWallFollower(WallSettings())
    follower.leave_island(trace)
    grid = live_grid()
    x, y, yaw = 0., 1.05, 0.
    wall = [(-3., 2.65), (4., 2.65)]
    island = [(-.25,-.25),(.25,-.25),(.25,.25),(-.25,.25),(-.25,-.25)]
    for i in range(200):
        scan = scan_outline((x,y), yaw, island)
        scan.ranges = np.minimum(scan.ranges, scan_outline((x,y), yaw, wall).ranges)
        update_from_scan(grid, scan, x, y, yaw)
        obs = observe_walls(scan,(0.,0.,0.),(0.,0.,0.,1.),.22,.86,pass_right_margin=.02)
        v,w = follower.command(obs,yaw,i*.2,position=(x,y),map_pose=(x,y,yaw),grid=grid)
        if follower.state == 'following':
            break
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
    assert follower.state == 'following' and 1.65 < y < 1.95 and math.cos(yaw) < -.95


@pytest.mark.parametrize('already_bypassing', [False, True])
@pytest.mark.parametrize('same_foot', [False, True])
def test_only_the_bypass_target_linked_to_a_chair_row_is_followed_as_a_wall(already_bypassing, same_foot):
    follower = StraightWallFollower(WallSettings())
    follower.wall_origin, follower.wall_endpoint = np.array([0., -.95]), np.array([2., -.95])
    outline = np.array([[.40, -.48], [.58, -.48]])
    follower.state = 'following'
    if already_bypassing:
        follower.state = 'bypassing_obstacle'
        follower.bypass = WallBypass(outline[0]-follower.wall_origin, outline[1]-follower.wall_origin, .95)
    shift = 0. if same_foot else 1.
    link = _segment(np.array([.49+shift, -.48]), np.array([.90+shift, -.52]))
    guide = _segment(link.start+[0., .12], link.end+[0., .12], virtual=True)
    obs = WallObservation(3., None, WallLine(0., .95), passing_points=outline, physical_outlines=(outline,),
                          leg_links=(link,), leg_boundary=(guide,))
    grid = live_grid()
    grid.data.fill(0)
    follower.command(obs, 0., 0., grid=grid, position=(0., 0.), map_pose=(0., 0., 0.))
    assert follower.state == ('following' if same_foot else 'bypassing_obstacle')
    assert (follower.bypass is None) == same_foot


def test_hidden_wall_and_unknown_space_do_not_trigger_handoff():
    f = StraightWallFollower(WallSettings())
    f.state = 'bypassing_obstacle'
    f.wall_origin, f.wall_endpoint = np.array([0., -.86]), np.array([2., -.86])
    f.bypass = WallBypass(np.array([.5, .2]), np.array([1., .5]), .86)
    obs = WallObservation(math.inf, None, None, passing_points=np.empty((0, 2)))
    grid = live_grid()
    for i in range(6):
        assert f.command(obs, 0., i*3., position=(2.2, 0.), map_pose=(2.2, 0., 0.), grid=grid) == (0., 0.)
        assert f.state == 'bypassing_obstacle' and f.wall_origin[1] == -.86


def test_unobserved_rejoin_goal_advances_to_a_known_viewpoint():
    from tb4_mission.wall_bypass import LocalWallPath
    grid = live_grid()
    cells = grid.data.reshape(grid.height, grid.width)
    col, _ = grid.world_to_cell(1.1, 0.)
    cells[:, :col] = 0
    f = StraightWallFollower(WallSettings())
    path = LocalWallPath()
    obs = WallObservation(math.inf, None, None, passing_points=np.empty((0, 2)))
    position = np.zeros(2)
    velocity = path.drive(f, obs, position, 0., (0., 0., 0.), grid, .22,
                          np.array([2., 0.]), 0., forward=np.array([1., 0.]))
    assert velocity[0] > 0. and abs(velocity[1]) < .01
    assert 0. < path.viewpoint[0] < 1.1-.22
    # A newly blocked viewpoint must not keep sending the old driving command.
    obstacle = replace(obs, passing_points=np.array([[.35, 0.]]))
    assert path.drive(f, obstacle, position, 0., (0.,0.,0.), grid, .22,
                      np.array([2.,0.]), .2) == (0., 0.)
