import math
from types import SimpleNamespace

import numpy as np
import pytest

from tb4_mission.right_wall import (CornerCameraView, RecessInspection, RightWallFollower, WallCorner, WallLine,
                                   WallObservation, WallSettings, _rounded_links, _segment, observe_walls, wrap_angle)


def laser_scan(*, yaw=0., wall_x=math.inf, wall_y=-math.inf, mounting=0.):
    ranges = []
    for index in range(360):
        angle = math.radians(index)+yaw+mounting
        c, s = math.cos(angle), math.sin(angle)
        front = wall_x/c if c > 1e-6 else math.inf
        right = wall_y/s if s < -1e-6 else math.inf
        distance = min(front, right)
        ranges.append(distance if .1 <= distance <= 10. else math.inf)
    return SimpleNamespace(angle_min=0., angle_increment=math.tau/360, range_min=.1,
                           range_max=10., ranges=ranges)


def scan_outline(position, yaw, vertices, *, legs=()):
    ranges = []
    for index in range(720):
        angle = yaw + index*math.tau/720
        dx, dy = math.cos(angle), math.sin(angle)
        hits = []
        for a, b in zip(vertices, vertices[1:]):
            sx, sy = b[0]-a[0], b[1]-a[1]
            cross = dx*sy-dy*sx
            if abs(cross) < 1e-9:
                continue
            ox, oy = a[0]-position[0], a[1]-position[1]
            distance, along = (ox*sy-oy*sx)/cross, (ox*dy-oy*dx)/cross
            if .05 < distance <= 8. and 0. <= along <= 1.:
                hits.append(distance)
        for x, y, radius in legs:
            ox, oy = x-position[0], y-position[1]
            along = ox*dx+oy*dy
            discriminant = along**2-(ox**2+oy**2-radius**2)
            if discriminant >= 0.:
                hit = along-math.sqrt(discriminant)
                if .05 < hit <= 8.:
                    hits.append(hit)
        ranges.append(min(hits, default=math.inf))
    return SimpleNamespace(angle_min=0., angle_increment=math.tau/720, range_min=.05,
                           range_max=8., ranges=ranges)


@pytest.mark.parametrize('mounting', [0., math.pi])
def test_front_and_right_lines_are_measured_in_base_frame(mounting):
    scan = laser_scan(wall_x=.84, wall_y=-.92, mounting=mounting)
    rotation = (0., 0., math.sin(mounting/2), math.cos(mounting/2))
    observed = observe_walls(scan, (0., 0., 0.), rotation, .22, .80)

    assert observed.front_distance == pytest.approx(.84)
    assert observed.front_wall.heading == pytest.approx(math.pi/2)
    assert observed.right_wall.heading == pytest.approx(0., abs=.005)
    assert observed.right_wall.distance == pytest.approx(.92, abs=.005)


def test_unobserved_front_cannot_be_used_as_free_space():
    scan = laser_scan()
    for index in (*range(0, 17), *range(343, 360)):
        scan.ranges[index] = math.nan
    assert observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80) is None


def test_straight_approach_aligns_once_then_continuously_tracks_right_wall():
    follower = RightWallFollower(WallSettings())
    ahead = WallObservation(.82, WallLine(math.pi/2, .82), None)
    aligned = WallObservation(math.inf, None, WallLine(0., .66))

    assert follower.command(WallObservation(2., None, None), 0., 0.) == (.20, 0.)
    assert follower.command(ahead, 0., 1.) == (0., 0.)
    assert follower.command(ahead, 0., 1.2) == (0., .30)
    assert follower.command(aligned, math.pi/2, 7.) == (.20, 0.)
    assert follower.state == 'following'


def test_parallel_following_slows_proportionally_while_steering():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    for gap in (.60, .66, .72):
        assert follower.command(WallObservation(2., None, WallLine(0., gap)), 0., 0.) == (.20, 0.)
    for front, heading, gap, turn_sign in [(1.05, 0., .66, 0.), (2., .07, .66, 1.),
                                           (2., 0., .78, -1.), (2., 0., .56, 1.)]:
        speed, turn = follower.command(WallObservation(front, None, WallLine(heading, gap)), 0., 0.)
        assert .14 <= speed < .20
        if turn_sign == 0.:
            assert turn == 0.
        else:
            assert turn_sign*turn > 0.


def test_corner_camera_view_waits_for_fresh_frames_and_restores_heading():
    travel_yaw = -math.pi+.1
    view = CornerCameraView(travel_yaw, math.pi/3, .30, 0.)
    assert view.command(travel_yaw, 0., 100., stopped=False, clearance=True) == 0.
    assert view.command(travel_yaw, .2, 100.2, stopped=True, clearance=False) == 0.
    assert view.command(travel_yaw, .4, 100.4, stopped=True, clearance=True) == -.30
    target = wrap_angle(view.target_heading)
    assert view.command(target, 4., 104., stopped=False, clearance=True) == 0.
    assert view.phase == 'turning'
    assert view.command(target, 4.2, 104.2, stopped=True, clearance=True) == 0.
    assert view.phase == 'observing'
    view.record_frame(104.1, target)
    view.record_frame(104.3, travel_yaw)
    view.record_frame(104.4, target)
    view.record_frame(104.4, target)
    assert view.frames == 1
    assert view.command(target, 4.6, 104.6, stopped=True, clearance=True) == 0.
    for stamp in (104.6, 104.8):
        view.record_frame(stamp, target)
    assert view.command(target, 5., 105., stopped=True, clearance=True) == 0.
    assert view.phase == 'returning'
    assert view.command(target, 5.2, 105.2, stopped=True, clearance=False) == 0.
    assert view.command(target, 5.4, 105.4, stopped=True, clearance=True) == .30
    assert view.command(travel_yaw, 9., 109., stopped=True, clearance=True) == 0.
    assert view.phase == 'complete'


def test_corner_camera_view_times_out_if_it_cannot_restore_heading():
    view = CornerCameraView(.1, math.pi/4, .30, 0.)
    assert view.command(.1, 0., 100., stopped=True, clearance=True) < 0.
    yaw = view.target_heading
    view.command(yaw, 3., 103., stopped=True, clearance=True)
    view.command(yaw, 4.4, 104.4, stopped=True, clearance=True)
    assert view.phase == 'returning'
    assert view.command(yaw, 11., 111., stopped=True, clearance=False) == 0.
    assert view.phase == 'blocked'


def test_recess_inspection_stops_a_blocked_entry_before_rejoining():
    view = RecessInspection((0., 0.), 0., .3, .55, math.pi/4, .30, .12, 0.)
    options = dict(linear_stopped=True, stopped=True, rotation_clear=True, drive_clear=True)
    assert view.command((0., 0.), 0., 0., 100., **options) == (.12, 0.)
    view.command((.3, 0.), 0., 3., 103., **options)
    assert view.phase == 'turning_in'
    assert view.command((.3, 0.), 0., 3.2, 103.2, **options) == (0., -.30)
    view.command((.3, 0.), -math.pi/2, 9., 109., **options)
    assert view.phase == 'entering'
    assert view.command((.3, -.14), -math.pi/2, 10., 110., **options) == pytest.approx((.12, 0.))
    blocked = dict(options, drive_clear=False)
    assert view.command((.3, -.14), -math.pi/2, 10.2, 110.2, **blocked) == (0., 0.)
    assert view.command((.3, -.14), -math.pi/2, 12.3, 112.3, **blocked) == (0., 0.)
    assert view.phase == 'rejoining' and view.camera is None
    assert view.failure == 'entry_obstructed'
    assert view.command((.3, -.14), -math.pi/2, 12.5, 112.5, **blocked) == (0., .30)
    assert view.command((.3, -.14), 0., 18., 118., **blocked) == (0., 0.)
    assert view.phase == 'complete'


def test_recess_entry_deadline_excludes_sensor_recovery():
    view = RecessInspection((0., 0.), 0., .90, .64, math.pi/3, .30, .12, 0., phase='turning_in')
    options = dict(linear_stopped=True, stopped=True, rotation_clear=True, drive_clear=True)
    assert view.command((.90, 0.), 0., 18., 118., **options) == (0., -.30)
    view.resume(26., 18., 126.)
    assert view.command((.90, 0.), -math.pi/2, 27., 127., **options) == (0., 0.)
    assert view.phase == 'entering'
    assert view.command((.90, 0.), -math.pi/2, 27.2, 127.2, **options) == (.12, 0.)
    assert view.elapsed(27.2) == pytest.approx(19.2)


def test_recess_camera_requires_new_frames_after_sensor_recovery():
    view = RecessInspection((0., 0.), 0., .3, .55, math.pi/4, .30, .12, 0., phase='photographing')
    camera = CornerCameraView(view.entry_heading, view.angle, view.rate, 8.,
                              phase='observing', capture_stamp=111., phase_started=11.)
    view.camera = camera
    view.record_frame(111.1, camera.target_heading)
    view.resume(16.5, 11.5, 116.5)
    view.record_frame(116.4, camera.target_heading)
    assert camera.frames == 0
    for stamp in (116.6, 116.8, 117.):
        view.record_frame(stamp, camera.target_heading)
    options = dict(linear_stopped=True, stopped=True, rotation_clear=True, drive_clear=True)
    view.command((.3, -.55), camera.target_heading, 17.0, 117.0, **options)
    assert camera.phase == 'observing'
    view.command((.3, -.55), camera.target_heading, 17.2, 117.2, **options)
    assert camera.phase == 'returning' and camera.frames == 3


def test_far_right_wall_gets_gradual_correction_then_loss_starts_right_search():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    far = WallObservation(math.inf, None, WallLine(0., .80))
    tilted = WallObservation(math.inf, None, WallLine(.1, .80))
    lost = WallObservation(math.inf, None, None)

    speed, turn = follower.command(far, 0., 0.)
    adjusted_speed, adjusted_turn = follower.command(tilted, 0., 1.)
    assert .14 < speed < adjusted_speed < .20
    assert -.30 < turn < adjusted_turn < 0.
    assert follower.command(lost, 0., 2.) == (0., -.24)
    assert follower.state == 'searching_right_wall'
    assert follower.command(lost, math.radians(-110), 10.) == (0., 0.)
    assert follower.failure == 'search_exhausted'


def test_small_obstacle_blocks_forward_motion_without_starting_alignment():
    scan = laser_scan()
    scan.ranges[:3] = [.5]*3
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)
    assert observed.front_wall is None
    follower = RightWallFollower(WallSettings())
    assert follower.command(observed, 0., 0.) == (0., 0.)
    assert follower.state == 'straight'


@pytest.mark.parametrize(('start_distance', 'band_edge'), [(.95, .72), (.42, .60)])
def test_robot_steers_into_the_distance_band_without_stopping(start_distance, band_edge):
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x, y, yaw = 0., start_distance, 0.
    for step in range(150):
        scan = laser_scan(yaw=yaw, wall_y=-y)
        observation = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .66)
        speed, turn = follower.command(observation, yaw, step*.2)
        assert speed > 0.
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)
    assert follower.state == 'following'
    assert x > 4.
    assert y == pytest.approx(band_edge, abs=.03)
    assert yaw == pytest.approx(0., abs=.03)


def test_pillar_turns_follow_the_connected_faces_with_forward_motion():
    vertices = [(-.65, 0.), (0., 0.), (0., -.65), (-.65, -.65), (-.65, 0.)]
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x, y, yaw = -.35, .66, 0.
    exits = []
    for step in range(300):
        scan = scan_outline((x, y), yaw, vertices)
        observation = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .66)
        previous = follower.state
        speed, turn = follower.command(observation, yaw, step*.2, position=(x, y))
        if follower.state == 'rounding_corner':
            assert speed > 0.
        if previous == 'rounding_corner' and follower.state == 'following':
            exits.append((x, y, yaw))
            if len(exits) == 4:
                break
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)

    assert follower.failure is None
    assert len(exits) == 4
    assert [angle for _, _, angle in exits] == pytest.approx(
        [-math.pi/2, -math.pi, -3*math.pi/2, -2*math.pi], abs=math.radians(13))
    exit_gaps = [exits[0][0], -exits[1][1]-.65, -exits[2][0]-.65, exits[3][1]]
    cfg = follower.settings
    # The first turn enters from straight-line spacing. Successive faces stay close.
    assert cfg.outside_min_distance_m <= exit_gaps[0] < .52
    assert all(cfg.outside_min_distance_m <= gap <= cfg.outside_max_distance_m for gap in exit_gaps[1:])


@pytest.mark.parametrize('front, gap, continue_turn', [(1.2, .50, True), (.75, .50, False), (1.2, .40, False)])
def test_camera_facing_exit_requires_front_and_side_clearance(front, gap, continue_turn):
    follower = RightWallFollower(WallSettings())
    follower._start_corner(WallCorner((0., -gap), 0.), (0., 0.), 0., 0.)
    observed = WallObservation(front, None, WallLine(0., gap))
    speed, turn = follower.command(observed, 0., .2)
    assert speed > 0.
    if continue_turn:
        assert follower.state == 'rounding_corner' and turn < 0.
        yaw = -math.radians(9)
        observed = WallObservation(front, None, WallLine(-yaw, gap))
        follower.command(observed, yaw, .8, position=(.04, 0.))
    assert follower.state == 'following'


def test_close_spacing_persists_on_same_face_and_resets_on_a_setback_or_virtual_wall():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    for x in (0., .75, 1.5, 3.):
        observed = WallObservation(math.inf, None, WallLine(0., .48), protruding_side=(x == 0.))
        speed, turn = follower.command(observed, 0., x, position=(x, 0.))
        assert speed > 0. and turn < 0.

    setback = WallObservation(math.inf, None, WallLine(0., .70))
    assert follower.command(setback, 0., 4., position=(4., 0.))[1] == 0.
    assert follower.close_face is None
    follower.command(WallObservation(math.inf, None, WallLine(0., .48), protruding_side=True), 0., 5.)
    virtual = WallObservation(math.inf, None, WallLine(0., .48), virtual_side=True)
    assert follower.command(virtual, 0., 6.)[1] > 0.
    assert follower.close_face is None


def test_scan_recognizes_protruding_face_before_corner_and_tracks_its_full_length():
    vertices = [(-3., -.8), (0., -.8), (0., 0.), (4., 0.), (4., -.8), (7., -.8)]
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x, y, yaw = .1, .52, 0.
    for step in range(160):
        scan = scan_outline((x, y), yaw, vertices)
        observation = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .66)
        if step == 0:
            assert observation.protruding_side and observation.outside_corner is None
        speed, turn = follower.command(observation, yaw, step*.2, position=(x, y))
        assert speed > 0.
        yaw += turn*.2
        x += speed*.2*math.cos(yaw)
        y += speed*.2*math.sin(yaw)
        if 1.6 < x < 3.9:
            assert .38 <= y <= .47
        if x >= 3.9:
            break
    assert x >= 3.9


def test_wall_end_without_a_connected_face_starts_a_stationary_right_search():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    scan = scan_outline((.55, .8), 0., [(-2., 0.), (0., 0.)])
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)

    assert observed.outside_corner is None
    assert follower.command(observed, 0., 0., position=(.55, .8)) == (0., -.24)
    assert follower.state == 'searching_right_wall'


def test_wall_search_finds_a_wall_behind_and_restarts_forward_motion():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    vertices = [(-.80, 2.), (-.80, -3.)]
    x = y = yaw = 0.
    resumed = False
    for step in range(85):
        scan = scan_outline((x, y), yaw, vertices)
        observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)
        speed, turn = follower.command(observed, yaw, step*.2, position=(x, y))
        if follower.state == 'searching_right_wall':
            assert speed == 0. and turn <= 0.
        if follower.state == 'following' and speed > 0.:
            resumed = True
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)

    assert resumed and follower.failure is None
    assert y < -1.5 and x == pytest.approx(0., abs=.13)
    assert yaw == pytest.approx(-math.pi/2, abs=.12)


def test_wall_search_times_out_if_rotation_is_prevented():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    lost = WallObservation(math.inf, None, None)
    assert follower.command(lost, 0., 0.) == (0., -.24)
    assert follower.command(lost, 0., 15.) == (0., 0.)
    assert follower.failure == 'search_exhausted'


def test_corner_exit_without_a_wall_switches_to_right_search():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    inside = WallObservation(.70, WallLine(math.pi/2, .70), WallLine(0., .80))
    assert follower.command(inside, 0., 0.) == pytest.approx((.066, .30))
    assert follower.state == 'aligning_corner'
    lost = WallObservation(math.inf, None, None)
    assert follower.command(lost, math.pi/2, 6., position=(.36, .36)) == (0., -.24)
    assert follower.state == 'searching_right_wall'


def test_corner_alignment_times_out_after_thirty_seconds():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    inside = WallObservation(.70, WallLine(math.pi/2, .70), WallLine(0., .80))

    follower.command(inside, 0., 10.)
    assert follower.command(inside, 0., 22.) == pytest.approx((.066, .30))
    assert follower.command(inside, 0., 39.9) == pytest.approx((.066, .30))
    assert follower.command(inside, 0., 40.) == (0., 0.)
    assert follower.failure == 'alignment_timeout'


def test_obstacle_stops_the_corner_arc():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    corner = WallCorner((-.1, -.8), -math.pi/2)
    clear = WallObservation(math.inf, None, WallLine(0., .8), corner)
    assert follower.command(clear, 0., 0.)[0] > 0.

    obstructed = WallObservation(.4, None, None)
    assert follower.command(obstructed, -.2, 1.) == (0., 0.)
    assert follower.command(obstructed, -.2, 6.) == (0., 0.)
    assert follower.failure == 'corner_path_obstructed'


def test_close_inside_corner_aligns_to_the_observed_face_in_place():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    observed = observe_walls(laser_scan(wall_x=.40, wall_y=-.80),
                             (0., 0., 0.), (0., 0., 0., 1.), .22, .80)

    assert follower.command(observed, 0., 0.) == (0., .30)
    assert follower.state == 'aligning_corner'
    assert follower.command(observed, 0., .2) == (0., .30)
    assert follower.turn_heading == pytest.approx(math.pi/2)


def test_obstacle_in_the_robot_footprint_prevents_a_moving_turn():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    front_wall = WallLine(math.pi/2, .74)
    right_wall = WallLine(0., .66)
    assert follower.command(WallObservation(.74, front_wall, right_wall), 0., 0.)[0] > 0.
    assert follower.state == 'aligning_corner'
    occupied = WallObservation(.24, front_wall, right_wall, rotation_clear=False)
    assert follower.command(occupied, 0., .2) == (0., 0.)


def test_close_obstacle_without_a_wall_face_waits():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    observed = WallObservation(.55, None, WallLine(0., .80))
    assert follower.command(observed, 0., 0.) == (0., 0.)
    assert follower.state == 'following'


def test_robot_turns_through_a_left_corner_and_follows_the_next_face_without_stopping():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x = y = yaw = 0.
    turn_start = turn_end = None
    vertices = [(-3., -.80), (1.6, -.80), (1.6, 5.)]
    for step in range(130):
        scan = scan_outline((x, y), yaw, vertices)
        observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .66)
        previous = follower.state
        speed, turn = follower.command(observed, yaw, step*.2, position=(x, y))
        if follower.state == 'aligning_corner':
            assert 0. < speed <= .10 and turn > 0.
            if previous != follower.state:
                turn_start = (x, y)
        elif previous == 'aligning_corner' and follower.state == 'following':
            turn_end = (x, y)
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)

    assert follower.failure is None
    assert turn_start is not None and turn_end is not None
    assert .48 <= 1.60-turn_end[0] < .60
    assert math.dist(turn_start, turn_end) > .20
    assert y > 2.0
    assert .60 <= 1.60-x <= .72
    assert yaw == pytest.approx(math.pi/2, abs=.05)


def test_robot_rounds_a_wall_protrusion_and_resumes_original_direction():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    vertices = [(-3., -.8), (1.6, -.8), (1.6, .25), (2.2, .25), (2.2, -.8), (5., -.8)]
    x = y = yaw = 0.
    turns = []
    for step in range(300):
        scan = scan_outline((x, y), yaw, vertices)
        observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .66)
        previous = follower.state
        speed, turn = follower.command(observed, yaw, step*.2, position=(x, y))
        if follower.state == 'aligning_corner':
            assert 0. < speed <= .10 and turn > 0.
            if previous != follower.state:
                turns.append(1.)
        elif follower.state == 'rounding_corner':
            assert speed > 0.
            if previous != follower.state:
                turns.append(math.copysign(1, turn))
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)
        if x > 4.5:
            break

    assert follower.failure is None
    assert turns == [1., -1., -1., 1.]
    assert x > 4.5 and .59 <= y+.80 <= .72
    assert yaw == pytest.approx(0., abs=.08)


def test_chair_legs_across_the_front_are_treated_as_a_wall():
    scan = scan_outline((0., 0.), 0., (), legs=((.80, -.295, .04), (.80, .295, .04)))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)

    assert observed.virtual_links == 1
    assert observed.front_distance == pytest.approx(.71, abs=.025)
    assert observed.front_wall.heading == pytest.approx(math.pi/2, abs=.05)
    follower = RightWallFollower(WallSettings())
    assert follower.command(observed, 0., 0.) == (0., 0.)
    assert follower.state == 'aligning'


def test_chair_legs_do_not_join_across_a_wide_gap():
    scan = scan_outline((0., 0.), 0., (), legs=((.80, -.43, .04), (.80, .43, .04)))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)

    assert observed.virtual_links == 0
    assert math.isinf(observed.front_distance)


def test_chair_leg_extends_a_wall_endpoint():
    scan = scan_outline((0., 0.), 0., ((-2., -.8), (-.55, -.8)), legs=((-0.12, -.83, .04),))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)

    assert observed.virtual_links == 1
    assert observed.right_wall.distance == pytest.approx(.74, abs=.035)


def test_virtual_wall_joint_is_rounded_on_the_exposed_side():
    a, corner, b = np.array([[-.65, -.8], [-.10, -.8], [-.10, -1.35]])
    rounded = _rounded_links([_segment(a, corner), _segment(corner, b)])

    joint = [segment for segment in rounded if segment.distance_to(corner) < .09]
    assert joint
    assert all(segment.virtual and segment.distance_to(corner) > .035 for segment in joint)
    assert any(math.radians(-80) < segment.line.heading < math.radians(-10) for segment in joint)
    assert any(segment.distance_to(corner + (.04, .04)) < .02 for segment in joint)


def test_robot_follows_chair_leg_row_even_with_a_farther_wall_visible():
    legs = [(i*.5, 0., .035) for i in range(-3, 12)]
    background = [(-5., -.75), (8., -.75)]
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x, y, yaw = 0., .84, 0.
    for step in range(100):
        scan = scan_outline((x, y), yaw, background, legs=legs)
        observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .66)
        assert observed.virtual_links >= 2
        speed, turn = follower.command(observed, yaw, step*.2, position=(x, y))
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)

    assert follower.state == 'following'
    assert x > 2.6 and y == pytest.approx(.76, abs=.06)


def test_virtual_wall_inside_the_safety_margin_stops_wall_following():
    scan = scan_outline((0., 0.), 0., (), legs=((-0.20, -.24, .035), (.20, -.24, .035)))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)

    assert observed.virtual_blocked
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    assert follower.command(observed, 0., 0.) == (0., 0.)
