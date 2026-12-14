import math
from dataclasses import replace

import numpy as np
import pytest

from tb4_mission.right_wall import WallObservation, WallSettings, _segment, observe_walls
from tb4_mission.straight_wall import StraightTipInspection, StraightWallFollower
from tb4_mission.surface_navigation import surface_path_clear
from tb4_mission.wall_perimeter import PerimeterBand
from test_protrusion_pass import live_grid, update_from_scan
from test_right_wall import mapped_wall, scan_outline


def test_follows_the_two_exposed_feet_across_recessed_chairs():
    cfg = replace(WallSettings(), min_distance_m=.90, max_distance_m=1., target_distance_m=.95)
    follower = StraightWallFollower(cfg)
    follower.state = 'following'
    grid = mapped_wall(y=-1.55)
    perimeter = PerimeterBand(grid)
    wall = [(-3., -1.55), (3., -1.55)]
    legs = [(-.75, -.93, .04), (-.48, -1.12, .04), (-.18, -1.33, .04),
            (.18, -1.33, .04), (.48, -1.12, .04), (.75, -.93, .04)]
    x, y, yaw = -.5, .17, 0.
    for i in range(50):
        pose = (x, y, yaw)
        scan = scan_outline(pose[:2], yaw, wall, legs=legs)
        obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, cfg.target_distance_m,
                            follow_obstacle_rows=True, grid=grid, scan_map_pose=pose, perimeter=perimeter)
        speed, turn = follower.command(obs, yaw, i*.2, position=pose[:2], grid=grid, map_pose=pose)
        assert obs.virtual_side and follower.state == 'following' and speed > 0.
        x += .2*speed*math.cos(yaw+.1*turn)
        y += .2*speed*math.sin(yaw+.1*turn)
        yaw += .2*turn
        assert abs(y-.17) < .02
        if x >= .5:
            break
    assert x >= .5


def test_long_wall_turns_onto_a_row_of_sparse_obstacles():
    grid = live_grid()
    cfg = replace(WallSettings(), min_distance_m=.90, max_distance_m=1., target_distance_m=.95)
    follower = StraightWallFollower(cfg)
    follower.state = 'following'
    walls = [(-3., -.95), (2.4, -.95), (2.4, 4.)]
    posts = [(1.92, i*.46-.49, .035) for i in range(9)]
    pose = np.zeros(3)
    states = []
    followed_row = False
    for i in range(140):
        scan = scan_outline(pose[:2], pose[2], walls, legs=posts)
        # Narrow posts intermittently occupy just one beam. Other beams
        # still hit the room wall behind the posts.
        background = scan_outline(pose[:2], pose[2], walls)
        rays = np.arange(len(scan.ranges))*scan.angle_increment+pose[2]
        finite = np.isfinite(scan.ranges)
        indices = np.flatnonzero(finite)
        hits = pose[:2]+np.column_stack((np.cos(rays[finite]), np.sin(rays[finite])))*np.asarray(scan.ranges)[finite,None]
        for x, y, radius in posts:
            beams = indices[np.linalg.norm(hits-(x, y), axis=1) <= radius+.001]
            if len(beams):
                keep = beams[len(beams)//2]
                for beam in beams:
                    if beam != keep:
                        scan.ranges[beam] = background.ranges[beam]
        update_from_scan(grid, scan, *pose)
        obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, cfg.target_distance_m,
                            pass_right_margin=.01, follow_obstacle_rows=True, grid=grid, scan_map_pose=pose)
        speed, turn = follower.command(obs, pose[2], i*.2, position=pose[:2], grid=grid, map_pose=pose)
        if not states or states[-1] != follower.state:
            states.append(follower.state)
        followed_row |= pose[1] > .5 and obs.virtual_side
        pose[:2] += .2*speed*np.array([math.cos(pose[2]+.1*turn), math.sin(pose[2]+.1*turn)])
        pose[2] += .2*turn
        if pose[1] > 1.5:
            break
    assert states == ['following', 'aligning_corner', 'following']
    assert followed_row and pose[1] > 1.5 and .85 < posts[0][0]-pose[0] < 1.1


@pytest.mark.parametrize(('separation', 'occupied', 'linked'), [(.45, True, True), (.75, True, False),
                                                                  (.45, False, False)])
def test_single_beams_need_map_support_and_a_narrow_gap(separation, occupied, linked):
    grid = mapped_wall(x=1.2)
    pose = (.35, .64, math.pi/2)
    scan = scan_outline(pose[:2], pose[2], ())
    for y in (-separation/2, separation/2):
        angle = math.atan2(y, .8)
        beam = round(angle/scan.angle_increment) % len(scan.ranges)
        scan.ranges[beam] = math.hypot(.8, y)
        col, row = grid.world_to_cell(pose[0]-y, pose[1]+.8)
        grid.data[col+row*grid.width] = 100 if occupied else -1
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95,
                        follow_obstacle_rows=True, grid=grid, scan_map_pose=pose)
    assert bool(obs.virtual_links) == linked
    if linked:
        assert obs.front_wall.heading == pytest.approx(math.pi/2, abs=.03)


@pytest.mark.parametrize('scenario', ['pass', 'close_right', 'logged_corner', 'missing_entry_face', 'occupied', 'unknown', 'no_frames'])
def test_straight_lane_from_initial_approach(scenario):
    grid = live_grid()
    cfg = replace(WallSettings(), min_distance_m=.95, target_distance_m=1., max_distance_m=1.05,
                  pass_right_margin_m=.01)
    follower = StraightWallFollower(cfg)
    side_y = {'close_right': -.12, 'logged_corner': -.085}.get(scenario, -.4)
    walls = [(-3., -.85), (1.44, -.85), (1.44, side_y), (2.14, side_y), (2.14, -.85), (5., -.85)]
    x, y, yaw = -.7, .65, -math.pi/2
    route = None
    v = w = 0.
    offsets, states = [], []
    peak_turn = {'aim_at_tip': 0., 'restore_wall_heading': 0.}
    for i in range(320):
        now = .2*i
        scan = scan_outline((x, y), yaw, walls)
        update_from_scan(grid, scan, x, y, yaw)
        obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, cfg.target_distance_m,
                            pass_right_margin=cfg.pass_right_margin_m)
        if scenario == 'missing_entry_face':
            obs = replace(obs, physical_faces=tuple(s for s in obs.physical_faces
                                                    if abs(math.remainder(yaw+s.line.heading-math.pi/2,
                                                                          math.tau)) > .2))
        if scenario in ('occupied', 'unknown'):
            col, row = grid.world_to_cell(1.44, .15)
            grid.data[row*grid.width+col] = 100 if scenario == 'occupied' else -1
        if route and scenario != 'no_frames':
            route.record_frame(now, (x, y), yaw)
        v, w = follower.command(obs, yaw, now, position=(x, y), grid=grid, map_pose=(x, y, yaw),
                                stopped=abs(v) < .02 and abs(w) < .06)
        if follower.protrusion_exit:
            route = follower.protrusion_exit
        if follower.state in peak_turn:
            assert v == 0. and abs(w) <= cfg.tip_turn_rad_s
            peak_turn[follower.state] = max(peak_turn[follower.state], abs(w))
        if not states or states[-1] != follower.state:
            states.append(follower.state)
        if follower.leading_tip is not None:
            offsets.append(y)
        if follower.state == 'searching_clear_route' or follower.failure or x > 3.2:
            break
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
    if scenario in ('occupied', 'unknown'):
        assert follower.failure is None and follower.escape_reason == 'straight_wall_lane_obstructed'
        assert x < 1.44-.22 and v == w == 0.
        return
    assert route is not None
    assert route.corner == pytest.approx((2.14, side_y), abs=.03)
    if scenario == 'logged_corner':
        assert 0. < follower.pass_shift <= cfg.pass_max_shift_m
        assert max(offsets)-.15 <= cfg.pass_max_shift_m+.02
    else:
        assert np.ptp(offsets) < .035
    assert (route.stop-route.corner)[0] == pytest.approx((route.stop-route.corner)[1], abs=.02)
    if scenario == 'no_frames':
        assert follower.failure is None and follower.escape_reason == 'observe_tip_timeout' and not route.complete
        return
    assert states == ['straight', 'aligning', 'following', 'passing_straight', 'to_tip', 'settle_at_tip',
                      'aim_at_tip', 'observe_tip', 'restore_wall_heading', 'following']
    assert route.complete and route.frames >= 3
    assert all(rate == pytest.approx(cfg.tip_turn_rad_s) for rate in peak_turn.values())
    assert abs(yaw) < math.radians(4) and x > 3.2
    if scenario == 'logged_corner':
        # The wall servo is still converging from the shifted lane here.
        assert y < max(offsets) and .95 <= y+.85 <= 1.055
    else:
        assert .95 <= y+.85 <= 1.05


@pytest.mark.parametrize('last_yaw', [-2., -6.])
def test_restore_brakes_through_overshoot_before_correcting(last_yaw):
    grid = live_grid()
    grid.data.fill(0)
    pos = np.zeros(2)
    route = StraightTipInspection(pos, np.array([1., 0.]), pos, pos[None, :], 0.,
                                  phase='restore_wall_heading')

    def turn(degrees, now, stopped):
        yaw = math.radians(degrees)
        v, w = route.command(None, pos, yaw, (0., 0., yaw), grid, .22, WallSettings(),
                             now, stopped, now, (0., 0., 0.))
        assert v == 0. and not route.failure
        return w

    assert turn(-50., 1., True) == pytest.approx(.60)
    assert 0. < turn(-10., 1.2, False) < .16
    # Enter the tolerance band, or skip it between two odometry samples.
    assert 0. <= turn(last_yaw, 1.4, False) < .1
    assert turn(6., 1.6, False) == turn(7., 1.8, False) == 0.
    assert turn(7., 2., True) == 0.
    assert -.12 < turn(7., 2.21, True) < 0.
    assert turn(2., 2.4, False) == turn(2., 2.6, True) == 0.
    assert not route.complete
    assert turn(2., 2.81, True) == 0. and route.complete


@pytest.mark.parametrize(('y', 'can_pass'), [(-.27, True), (-.23, False), (0., False), (.27, False)])
def test_close_pass_only_narrows_right_side_of_scan(y, can_pass):
    # A short physical face at the logged stopping distance.
    walls = [(.37, y-.004), (.37, y+.004)]
    scan = scan_outline((0., 0.), 0., walls)
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, 1., pass_right_margin=.02)
    assert obs.front_distance == pytest.approx(.37)
    assert (obs.passing_front_distance > .46) == can_pass


def test_left_shift_honors_live_center_obstacle_even_if_map_is_free():
    cfg = replace(WallSettings(), pass_right_margin_m=.01)
    follower = StraightWallFollower(cfg)
    grid = live_grid()
    grid.data.fill(0)
    scan = scan_outline((0., 0.), 0., [(.37, -.04), (.37, .04)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, 1., pass_right_margin=.01)
    assert follower._passing_command(obs, (0., 0.), 0., 1., (0., 0., 0.), grid, .22,
                                     obs.passing_front_distance) is None


def test_projection_ending_in_inside_corner_hands_off_to_new_wall():
    cfg = replace(WallSettings(), min_distance_m=.90, target_distance_m=.95, max_distance_m=1.)
    follower = StraightWallFollower(cfg)
    follower.state = 'following'
    # The right wall steps towards the lane, then turns left across it.
    walls = [(-3., -.95), (.85, -.95), (.85, -.66), (2.7, -.66), (2.7, 5.)]
    grid = live_grid()
    x = y = yaw = 0.
    states = [follower.state]
    for step in range(180):
        now = .2*step
        scan = scan_outline((x, y), yaw, walls)
        update_from_scan(grid, scan, x, y, yaw)
        obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, pass_right_margin=.01)
        v, w = follower.command(replace(obs, scan_stamp=step), yaw, now, position=(x, y),
                                map_pose=(x, y, yaw), grid=grid)
        if not states or states[-1] != follower.state:
            states.append(follower.state)
        if states[-1] == 'aligning_corner':
            assert w >= 0.
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
        if y > .8 or follower.failure:
            break
    assert states == ['following', 'passing_straight', 'aligning_corner', 'following']
    assert y > .8 and abs(yaw-math.pi/2) < math.radians(15)
    assert not follower.failure and follower.leading_tip is None


def test_corner_handoff_requires_fresh_physical_evidence_and_rotation_space():
    cfg = WallSettings()
    follower = StraightWallFollower(cfg)
    grid = live_grid()
    grid.data.fill(0)
    pos = np.zeros(2)
    pose = (0., 0., 0.)
    walls = [(-2., -.66), (.55, -.66), (.55, 2.)]
    scan = scan_outline(pos, 0., walls)
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, pass_right_margin=.01)
    follower.wall_origin = np.array([0., -.95])
    follower._start_pass(np.array([-.45, .29]), pos, 0.)

    def step(obs, stamp, now):
        return follower.command(replace(obs, scan_stamp=stamp), 0., now, position=pos, map_pose=pose, grid=grid)

    assert step(obs, 1, .2) == step(obs, 1, .4) == (0., 0.)
    assert follower.state == 'passing_straight'
    assert step(replace(obs, rotation_clear=False), 2, .6) == (0., 0.)
    assert follower.state == 'passing_straight'
    col, row = grid.world_to_cell(0., 0.)
    grid.data[row*grid.width+col] = -1
    assert step(obs, 3, .7) == (0., 0.) and follower.state == 'passing_straight'
    grid.data[row*grid.width+col] = 0
    v, w = step(obs, 4, .8)
    assert v == 0. and w > 0. and follower.state == 'aligning_corner'
    # The same entry and same vertex cannot immediately schedule another pass.
    follower.wall_origin = np.array([0., -.95])
    for tip in ([-.45, .29], [.55, .29]):
        follower._start_pass(np.array(tip), pos, 1.)
        assert follower.leading_tip is None


def test_leg_or_disconnected_front_segment_is_not_a_wall_corner():
    follower = StraightWallFollower(WallSettings())
    scan = scan_outline((0., 0.), 0., [(-3., -.66), (.55, -.66)], legs=[(.55, .05, .04)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95)
    assert obs.front_distance < .6 and follower._front_corner(obs, .22) is None
    front = _segment(np.array([.55, -.15]), np.array([.55, 1.]))
    assert follower._front_corner(replace(obs, physical_faces=(*obs.physical_faces, front)), .22) is None


def test_blocked_pass_aligns_directly_with_the_chair_row():
    cfg = WallSettings()
    follower = StraightWallFollower(cfg)
    follower.wall_origin = np.array([0., -.95])
    follower._start_pass(np.array([-.40, .29]), np.zeros(2), 0.)
    grid = live_grid()
    legs = [(.78, -.25+i*.50, .04) for i in range(7)]
    x = y = yaw = 0.
    v = .20
    w = 0.
    states = []
    for step in range(160):
        scan = scan_outline((x, y), yaw, [(1.35, -2.), (1.35, 3.)], legs=legs)
        update_from_scan(grid, scan, x, y, yaw)
        obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, pass_right_margin=.01,
                            grid=grid, scan_map_pose=(x, y, yaw))
        v, w = follower.command(replace(obs, scan_stamp=step), yaw, step*.2, position=(x,y),
                                map_pose=(x,y,yaw), grid=grid, stopped=abs(v)<.02 and abs(w)<.06)
        if not states or states[-1] != follower.state:
            states.append(follower.state)
        if follower.state == 'checking_blocked_pass':
            assert (v, w) == (0., 0.)
        if follower.state == 'aligning_corner':
            assert w > 0.
        assert min(math.hypot(x-lx, y-ly)-r for lx, ly, r in legs) > .22
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
        if y > .8 or follower.failure:
            break
    assert states == ['aligning_corner', 'following']
    assert y > .8 and obs.virtual_side


@pytest.mark.parametrize('connected', [True, False])
def test_stopped_pass_uses_recent_side_and_live_map_when_joint_is_occluded(connected):
    grid = live_grid()
    follower = StraightWallFollower(WallSettings())
    pos = np.array([.7, .1])
    yaw = -.6
    map_pose = (0., 0., math.pi/2)
    # Seed the occupied grid from a previous view in the map frame.
    walls = [(.54, -1.), (.54, .42), (-2., .42)]
    full = scan_outline(map_pose[:2], map_pose[2], walls)
    update_from_scan(grid, full, *map_pose)
    if not connected:
        for x in np.arange(.15, .43, .02):
            col, row = grid.world_to_cell(x, .42)
            grid.data.reshape(grid.height, grid.width)[row-1:row+2,col] = -1
    # The current scan only sees a truncated front. The preceding scan saw the side.
    follower.wall_heading = yaw
    follower.wall_origin = pos+np.array([math.sin(yaw), -math.cos(yaw)])*.95
    follower._start_pass(np.array([-.40, .41]), pos, 0.)
    def observe(wall):
        scan = scan_outline((0., 0.), 0., wall)
        return observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, pass_right_margin=.01)
    side = observe([(-2., -.54), (.16, -.54)])
    def step(obs, stamp, t, stopped=True):
        return follower.command(replace(obs, scan_stamp=stamp), yaw, t, position=pos,
                                grid=grid, map_pose=map_pose, stopped=stopped)
    step(side, 1, .2)
    assert follower.pass_side is not None
    front = observe([(.42, -.13), (.42, 1.2)])
    assert not front.right_wall and not front.leg_boundary
    assert step(front, 2, .4) == (0., 0.) and follower.state == 'checking_blocked_pass'
    assert step(front, 3, .6, False) == (0., 0.)
    assert step(front, 4, .8) == step(front, 4, 1.) == (0., 0.)
    v, w = step(front, 5, 1.2)
    if connected:
        assert v == 0. and w > 0. and follower.state == 'aligning_corner'
    else:
        assert v == w == 0. and follower.state == 'checking_blocked_pass'
        assert 'do not connect' in follower.recheck_detail


@pytest.mark.parametrize('legs, expect_stop', [
    ([(.42, 0., .04)], True),
    ([(.78, -.43, .04), (.78, .43, .04)], False),
])
def test_pass_does_not_turn_onto_a_single_leg_or_bridge_a_wide_gap(legs, expect_stop):
    follower = StraightWallFollower(replace(WallSettings(), min_distance_m=.90,
                                            target_distance_m=.95, max_distance_m=1.))
    grid = live_grid()
    grid.data.fill(0)
    pos = np.zeros(2)
    follower.wall_origin = np.array([0., -.95])
    follower._start_pass(np.array([-.4, .29]), pos, 0.)
    scan = scan_outline(pos, 0., (), legs=legs)
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, pass_right_margin=.01)
    assert not obs.leg_boundary
    for i in range(4):
        v, w = follower.command(replace(obs, scan_stamp=i), 0., i*.2, position=pos,
                                grid=grid, map_pose=(0.,0.,0.), stopped=True)
        assert w == 0. and (v == 0.) == expect_stop
    assert follower.state == ('checking_blocked_pass' if expect_stop else 'passing_straight')


def test_stopped_maximum_shift_rechecks_original_lane(monkeypatch):
    cfg = replace(WallSettings(), target_distance_m=.95, min_distance_m=.90, max_distance_m=1.)
    follower = StraightWallFollower(cfg)
    grid = live_grid()
    grid.data.fill(0)
    pos = np.zeros(2)
    follower.wall_origin = np.array([0., -.95])
    follower._start_pass(np.array([-.4, .29]), pos, 0.)
    follower.pass_shift = cfg.pass_max_shift_m
    scan = scan_outline(pos, 0., [(-2., -.66), (2., -.66)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, pass_right_margin=.01)
    # Only the original lane is clear. Rediscover it from this exact base pose.
    monkeypatch.setattr('tb4_mission.straight_wall._passing_path_clear',
                        lambda grid, points, *args: max(abs(points[:,1])) < .001)
    def step(t, stopped):
        return follower.command(obs, 0., t, position=pos, map_pose=(0.,0.,0.), grid=grid, stopped=stopped)
    assert step(1., False) == (0., 0.) and follower.state == 'checking_blocked_pass'
    assert step(1.2, False) == (0., 0.)
    assert step(1.4, True)[0] > 0. and follower.pass_shift == 0.


def test_route_search_waits_for_clearance_then_drives_around_obstacle():
    cfg = WallSettings()
    follower = StraightWallFollower(cfg)
    grid = live_grid()
    grid.data.fill(-1)
    x = y = yaw = 0.
    v = w = 0.
    legs = [(0.55, 0., .04)]
    follower.start_route_search('straight_wall_lane_obstructed')
    for i in range(220):
        scan = scan_outline((x,y), yaw, [(-2., -.85), (2., -.85)], legs=legs)
        obs = observe_walls(scan, (0.,0.,0.), (0.,0.,0.,1.), .22, .86, pass_right_margin=.01)
        if i >= 40:
            update_from_scan(grid, scan, x, y, yaw)
        v,w = follower.command(obs, yaw, .2*i, position=(x,y), map_pose=(x,y,yaw), grid=grid,
                               stopped=abs(v)<.02 and abs(w)<.06)
        if i < 40:
            assert (v,w) == (0.,0.)
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
        assert math.hypot(x-.55, y) > .22+.04
        if follower.state != 'searching_clear_route':
            break
    assert follower.state in ('following', 'straight') and math.hypot(x,y) > .4


@pytest.mark.parametrize(('wall_distance', 'next_state'), [(1., 'searching_right_wall'), (4., 'straight')])
def test_clear_detour_reacquires_a_nearby_previously_followed_wall(wall_distance, next_state):
    grid = live_grid()
    grid.data.fill(0)
    follower = StraightWallFollower(WallSettings())
    follower.wall_history.append((np.array([0., -wall_distance]), 0.))
    follower.start_route_search('straight_wall_lane_obstructed')
    follower.escape_target = np.zeros(2)
    obs = WallObservation(math.inf, None, None, passing_points=np.empty((0, 2)))
    v, w = follower.command(obs, .5, 2., map_pose=(0., 0., .5), grid=grid, stopped=True)
    assert v == 0. and follower.state == next_state
    assert (w < 0.) == (next_state == 'searching_right_wall')


def test_route_search_can_depart_from_a_wall_inside_the_navigation_margin():
    grid = live_grid()
    grid.data.fill(0)
    col, row = grid.world_to_cell(0., -.275)
    grid.data.reshape(grid.height, grid.width)[row, :] = 100
    wall_y = grid.cell_to_world(col, row)[1] + grid.resolution/2
    wall = [(-3., wall_y), (3., wall_y)]
    x, y, yaw = 0., wall_y + .286, 0.
    assert not surface_path_clear(grid, [(x,y,yaw)], .22)
    follower = StraightWallFollower(replace(WallSettings(), pass_right_margin_m=.01))
    follower.start_route_search('protrusion_exit_path_obstructed')
    v = w = 0.
    for tick in range(100):
        scan = scan_outline((x,y), yaw, wall)
        obs = observe_walls(scan, (0.,0.,0.), (0.,0.,0.,1.), .22, .95, pass_right_margin=.01)
        v,w = follower.command(obs, yaw, tick*.2, position=(x,y), map_pose=(x,y,yaw), grid=grid,
                               stopped=abs(v)<.02 and abs(w)<.06)
        if tick == 0:
            assert v == 0. and w > 0.  # Turn away from the wall before translating.
        y_before = y
        x += .2*v*math.cos(yaw+.1*w)
        y += .2*v*math.sin(yaw+.1*w)
        yaw += .2*w
        assert y >= y_before
        if follower.state != 'searching_clear_route':
            break
    assert follower.state == 'following' and surface_path_clear(grid, [(x,y,yaw)], .22)


@pytest.mark.parametrize('hazard', ['unknown', 'too_close', 'ahead', 'short', 'lidar', 'virtual'])
def test_close_departure_rejects_unsafe_paths(hazard):
    grid = live_grid()
    grid.data.fill(0)
    follower = StraightWallFollower(replace(WallSettings(), pass_right_margin_m=.01))
    pose = (.01, .028 if hazard == 'too_close' else .036, math.pi/2)
    col, row = grid.world_to_cell(pose[0], -.275)
    grid.data[row*grid.width+col] = 100
    points = np.empty((0, 2))
    edges = ()
    length = .5
    if hazard == 'lidar':
        points = np.array([[.13, .26]])  # Clear at the goal, but first moves closer to this return.
    elif hazard == 'virtual':
        edges = (_segment(np.array([-.29, -.4]), np.array([-.29, .4]), virtual=True),)
    else:
        obstacle_y = {'ahead': .40, 'too_close': -.225, 'short': -.275, 'unknown': -.275}[hazard]
        col, row = grid.world_to_cell(pose[0], obstacle_y)
        grid.data[row*grid.width+col] = -1 if hazard == 'unknown' else 100
        if hazard == 'short':
            length = .01  # Recedes, but still finishes inside the normal margin.
    obs = WallObservation(3., None, None, passing_points=points, leg_boundary=edges)
    path = np.linspace([0.,0.], [length,0.], 12)
    assert not follower._escape_clear(obs, grid, pose, path, .22)


def test_only_outward_escape_is_allowed_from_padded_chair_guide():
    follower = StraightWallFollower(WallSettings())
    grid = live_grid()
    grid.data.fill(0)
    link = _segment(np.array([-.5, -.60]), np.array([.5, -.60]))
    guide = _segment(np.array([-.5, -.21]), np.array([.5, -.21]), virtual=True)
    observation = WallObservation(3., None, None, virtual_blocked=True, rotation_clear=True,
                                  passing_points=np.empty((0, 2)), leg_boundary=(guide,), leg_links=(link,))
    path = np.linspace([0., 0.], [0., .50], 12)
    assert follower._escape_clear(observation, grid, (0., 0., 0.), path, .22)
    assert not follower._escape_clear(observation, grid, (0., 0., 0.), -path, .22)
    blocked_path = replace(observation, leg_links=(link, _segment(np.array([-.4, .40]), np.array([.4, .40]))))
    assert not follower._escape_clear(blocked_path, grid, (0., 0., 0.), path, .22)
