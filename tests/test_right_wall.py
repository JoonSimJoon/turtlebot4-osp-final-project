import math
from types import SimpleNamespace

import numpy as np
import pytest

from tb4_mission.frontier import GridMap
from tb4_mission.leg_curve import chair_leg_curves
from tb4_mission.wall_perimeter import PerimeterBand
from tb4_mission.right_wall import (CornerCameraView, LegGuideMemory, RecessInspection, RightWallFollower, WallCorner, WallLine,
                                   WallObservation, WallSettings, _segment, leg_guide_segments, observe_walls, wrap_angle)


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


@pytest.mark.parametrize(('distance', 'detected'), [(2.0, True), (2.50, True), (2.51, False)])
def test_right_wall_detection_range(distance, detected):
    scan = laser_scan(wall_y=-distance)
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, detection_range_m=2.50)
    assert (obs.right_wall is not None) == detected
    if detected:
        assert obs.right_wall.distance == pytest.approx(distance)


def test_unobserved_front_cannot_be_used_as_free_space():
    scan = laser_scan()
    for index in (*range(0, 17), *range(343, 360)):
        scan.ranges[index] = math.nan
    assert observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80) is None


def test_straight_approach_aligns_once_then_continuously_tracks_right_wall():
    follower = RightWallFollower(WallSettings())
    ahead = WallObservation(.82, WallLine(math.pi/2, .82), None)
    aligned = WallObservation(math.inf, None, WallLine(0., .86))

    assert follower.command(WallObservation(2., None, None), 0., 0.) == (.23, 0.)
    assert follower.command(ahead, 0., 1.) == (0., 0.)
    assert follower.command(ahead, 0., 1.2) == (0., .34)
    assert follower.command(aligned, math.pi/2, 7.) == (.23, 0.)
    assert follower.state == 'following'


def test_parallel_following_slows_proportionally_while_steering():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    for gap in (.80, .86, .92):
        assert follower.command(WallObservation(2., None, WallLine(0., gap)), 0., 0.) == (.23, 0.)
    for front, heading, gap, turn_sign in [(1.25, 0., .86, 0.), (2., .07, .86, 1.),
                                           (2., 0., .98, -1.), (2., 0., .76, 1.)]:
        speed, turn = follower.command(WallObservation(front, None, WallLine(heading, gap)), 0., 0.)
        assert .18 <= speed < .23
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


def test_recess_turns_at_mouth_then_moves_forward_while_restoring_heading():
    view = RecessInspection((0., 0.), 0., .3, 2*math.pi/3, .30, .12, 0.)
    clear = dict(linear_stopped=True, stopped=True, rotation_clear=True, drive_clear=True)
    assert view.command((0., 0.), 0., 0., 100., **clear) == (.12, 0.)
    at = (.3, 0.)
    view.command(at, 0., 3., 103., **clear)
    assert view.phase == 'photographing'
    assert view.command(at, 0., 3.2, 103.2, **clear) == (0., -.30)
    yaw = -view.angle
    view.command(at, yaw, 10., 110., **clear)
    for stamp in (110.1, 110.3, 110.5):
        view.record_frame(stamp, yaw)
    view.command(at, yaw, 10.7, 110.7, **clear)
    assert view.phase == 'rejoining' and view.failure is None
    assert view.command(at, yaw, 10.9, 110.9, **clear) == pytest.approx((.10, .30))
    assert view.command(at, yaw+.1, 11.3, 111.3, **dict(clear, drive_clear=False)) == (0., .30)
    assert view.command(at, yaw+.2, 11.5, 111.5, **dict(clear, rotation_clear=False)) == (0., 0.)
    view.command(at, 0., 18., 118., **clear)
    assert view.phase == 'complete'


def test_recess_lead_deadline_excludes_sensor_recovery():
    view = RecessInspection((0., 0.), 0., .90, math.pi*2/3, .30, .12, 0.)
    options = dict(linear_stopped=True, stopped=True, rotation_clear=True, drive_clear=True)
    view.resume(16., 5., 116.)
    assert view.command((.5, 0.), 0., 17., 117., **options) == (.12, 0.)
    assert view.elapsed(17.) == pytest.approx(6.)


def test_recess_camera_requires_new_frames_after_sensor_recovery():
    view = RecessInspection((0., 0.), 0., .3, math.pi/4, .30, .12, 0., phase='photographing')
    camera = CornerCameraView(view.heading, view.angle, view.rate, 8.,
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
    far = WallObservation(math.inf, None, WallLine(0., 1.00))
    tilted = WallObservation(math.inf, None, WallLine(.1, 1.00))
    lost = WallObservation(math.inf, None, None)

    speed, turn = follower.command(far, 0., 0.)
    adjusted_speed, adjusted_turn = follower.command(tilted, 0., 1.)
    assert .18 < speed < adjusted_speed < .23
    assert -.34 < turn < adjusted_turn < 0.
    assert follower.command(lost, 0., 2.) == (0., -.28)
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


@pytest.mark.parametrize(('start_distance', 'band_edge'), [(1.15, .92), (.62, .80)])
def test_robot_steers_into_the_distance_band_without_stopping(start_distance, band_edge):
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x, y, yaw = 0., start_distance, 0.
    for step in range(150):
        scan = laser_scan(yaw=yaw, wall_y=-y)
        observation = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .86)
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
    x, y, yaw = -.35, .86, 0.
    exits = []
    for step in range(300):
        scan = scan_outline((x, y), yaw, vertices)
        observation = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .86)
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
    assert cfg.outside_min_distance_m <= exit_gaps[0] < .72
    assert all(cfg.outside_min_distance_m <= gap <= cfg.outside_max_distance_m for gap in exit_gaps[1:])


@pytest.mark.parametrize('front, gap, continue_turn', [(1.4, .70, True), (.95, .70, False), (1.4, .60, False)])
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
        observed = WallObservation(math.inf, None, WallLine(0., .68), protruding_side=(x == 0.))
        speed, turn = follower.command(observed, 0., x, position=(x, 0.))
        assert speed > 0. and turn < 0.

    setback = WallObservation(math.inf, None, WallLine(0., .90))
    assert follower.command(setback, 0., 4., position=(4., 0.))[1] == 0.
    assert follower.close_face is None
    follower.command(WallObservation(math.inf, None, WallLine(0., .68), protruding_side=True), 0., 5.)
    virtual = WallObservation(math.inf, None, WallLine(0., .68), virtual_side=True)
    assert follower.command(virtual, 0., 6.)[1] > 0.
    assert follower.close_face is None


def test_scan_recognizes_protruding_face_before_corner_and_tracks_its_full_length():
    vertices = [(-3., -.8), (0., -.8), (0., 0.), (4., 0.), (4., -.8), (7., -.8)]
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x, y, yaw = .1, .72, 0.
    for step in range(160):
        scan = scan_outline((x, y), yaw, vertices)
        observation = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .86)
        if step == 0:
            assert observation.protruding_side and observation.outside_corner is None
        speed, turn = follower.command(observation, yaw, step*.2, position=(x, y))
        assert speed > 0.
        yaw += turn*.2
        x += speed*.2*math.cos(yaw)
        y += speed*.2*math.sin(yaw)
        if 1.6 < x < 3.9:
            assert .58 <= y <= .67
        if x >= 3.9:
            break
    assert x >= 3.9


def test_wall_end_without_a_connected_face_starts_a_stationary_right_search():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    scan = scan_outline((.55, .8), 0., [(-2., 0.), (0., 0.)])
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80)

    assert observed.outside_corner is None
    assert follower.command(observed, 0., 0., position=(.55, .8)) == (0., -.28)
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
    assert follower.command(lost, 0., 0.) == (0., -.28)
    assert follower.command(lost, 0., 15.) == (0., 0.)
    assert follower.failure == 'search_exhausted'


def test_corner_exit_without_a_wall_switches_to_right_search():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    inside = WallObservation(.90, WallLine(math.pi/2, .90), WallLine(0., .80))
    assert follower.command(inside, 0., 0.) == pytest.approx((.0748, .34))
    assert follower.state == 'aligning_corner'
    lost = WallObservation(math.inf, None, None)
    assert follower.command(lost, math.pi/2, 6., position=(.36, .36)) == (0., -.28)
    assert follower.state == 'searching_right_wall'


def test_corner_alignment_times_out_after_thirty_seconds():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    inside = WallObservation(.90, WallLine(math.pi/2, .90), WallLine(0., .80))

    follower.command(inside, 0., 10.)
    assert follower.command(inside, 0., 22.) == pytest.approx((.0748, .34))
    assert follower.command(inside, 0., 39.9) == pytest.approx((.0748, .34))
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

    assert follower.command(observed, 0., 0.) == (0., .34)
    assert follower.state == 'aligning_corner'
    assert follower.command(observed, 0., .2) == (0., .34)
    assert follower.turn_heading == pytest.approx(math.pi/2)


def test_obstacle_in_the_robot_footprint_prevents_a_moving_turn():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    front_wall = WallLine(math.pi/2, .74)
    right_wall = WallLine(0., .86)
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
        observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .86)
        previous = follower.state
        speed, turn = follower.command(observed, yaw, step*.2, position=(x, y))
        if follower.state == 'aligning_corner':
            assert 0. < speed <= .11 and turn > 0.
            if previous != follower.state:
                turn_start = (x, y)
        elif previous == 'aligning_corner' and follower.state == 'following':
            turn_end = (x, y)
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)

    assert follower.failure is None
    assert turn_start is not None and turn_end is not None
    assert .68 <= 1.60-turn_end[0] < .80
    assert math.dist(turn_start, turn_end) > .20
    assert y > 2.0
    assert .80 <= 1.60-x <= .92
    assert yaw == pytest.approx(math.pi/2, abs=.05)


def test_robot_rounds_a_wall_protrusion_and_resumes_original_direction():
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    vertices = [(-3., -.8), (1.6, -.8), (1.6, .25), (2.2, .25), (2.2, -.8), (5., -.8)]
    x = y = yaw = 0.
    turns = []
    for step in range(300):
        scan = scan_outline((x, y), yaw, vertices)
        observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .86)
        previous = follower.state
        speed, turn = follower.command(observed, yaw, step*.2, position=(x, y))
        if follower.state == 'aligning_corner':
            assert 0. < speed <= .11 and turn > 0.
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
    assert x > 4.5 and .79 <= y+.80 <= .92
    assert yaw == pytest.approx(0., abs=.08)


def mapped_wall(*, x=None, y=None):
    cells = np.zeros((200, 300), np.int8)
    grid = GridMap(300, 200, .05, -5., -5., 0., cells.ravel())
    if x is not None:
        col, _ = grid.world_to_cell(x, 0.)
        cells[:, col], cells[:, col+1:] = 100, -1
    if y is not None:
        _, row = grid.world_to_cell(0., y)
        cells[row, :], cells[:row, :] = 100, -1
    return grid


def test_chair_legs_across_the_front_are_treated_as_a_wall():
    scan = scan_outline((0., 0.), 0., (), legs=((.80, -.295, .04), (.80, .295, .04)))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80,
                             grid=mapped_wall(x=1.35), scan_map_pose=(0., 0., 0.))

    assert observed.virtual_links == 1
    assert observed.front_distance == pytest.approx(.65, abs=.025)
    assert observed.front_wall.heading == pytest.approx(math.pi/2, abs=.05)
    follower = RightWallFollower(WallSettings())
    assert follower.command(observed, 0., 0.) == (0., 0.)
    assert follower.state == 'aligning'


def test_chair_legs_do_not_join_across_a_wide_gap():
    scan = scan_outline((0., 0.), 0., (), legs=((.80, -.43, .04), (.80, .43, .04)))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80,
                             grid=mapped_wall(x=1.35), scan_map_pose=(0., 0., 0.))

    assert observed.virtual_links == 0
    assert math.isinf(observed.front_distance)


def test_chair_leg_extends_a_wall_endpoint():
    scan = scan_outline((0., 0.), 0., ((-2., -.8), (-.55, -.8)), legs=((-0.12, -.83, .04),))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80,
                             grid=mapped_wall(y=-.8), scan_map_pose=(0., 0., 0.))

    assert observed.virtual_links == 1
    assert observed.right_wall.distance == pytest.approx(.68, abs=.035)


def test_wall_lap_follows_the_chair_row_in_front_of_the_parallel_wall():
    wall = [(-2., -.95), (2., -.95)]
    scan = scan_outline((0., 0.), 0., wall, legs=[(-.21, -.52, .032), (.21, -.52, .032)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, follow_obstacle_rows=True,
                        grid=mapped_wall(y=-.95), scan_map_pose=(0., 0., 0.))
    assert obs.virtual_links == 1 and obs.virtual_side
    assert obs.right_wall.distance == pytest.approx(.38, abs=.06)
    assert not obs.virtual_blocked


def test_unrelated_close_hit_takes_precedence_over_a_linked_row():
    scan = scan_outline((0., 0.), 0., (), legs=[(.85, -.20, .04), (.85, .20, .04), (.18, 0., .03)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, follow_obstacle_rows=True,
                        grid=mapped_wall(x=1.35), scan_map_pose=(0., 0., 0.))
    assert obs.virtual_links and not obs.virtual_front
    assert obs.front_distance < .18 and not obs.rotation_clear
    assert RightWallFollower(WallSettings()).command(obs, 0., 0.) == (0., 0.)


def test_compact_bent_row_has_one_straight_support_on_the_exposed_side():
    a, corner, b = np.array([[-.65, -.8], [-.10, -.8], [-.10, -1.35]])
    curve, = chair_leg_curves([_segment(a, corner), _segment(corner, b)])
    guide = _segment(*curve, virtual=True)
    assert guide.distance_to(corner) == pytest.approx(.12)
    assert guide.line.heading == pytest.approx(-math.pi/4)
    assert guide.distance_to(corner + (.085, .085)) < .02


@pytest.mark.parametrize('angle', [0., -math.pi/2, math.pi])
def test_two_rows_have_one_straight_aisle_facing_guide(angle):
    front = np.array([[-.8, -.85], [-.4, -.72], [0., -.62], [.4, -.72], [.8, -.85]])
    rear = front + (0., -.26)
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array([[c, -s], [s, c]])
    pairs = list(zip(front, rear)) + list(zip(rear, rear[1:])) + list(zip(front, front[1:]))
    links = [_segment(axes@a, axes@b) for a, b in pairs]
    curve, = chair_leg_curves(links[::-1])
    points = curve@axes
    assert np.all(np.diff(points[:, 0]) > 0.)
    assert points[:, 0].min() < -.79 and points[:, 0].max() > .79
    assert np.all(points[:, 1] > np.interp(points[:, 0], front[:, 0], front[:, 1]))
    assert points.shape == (2, 2)
    assert points[:, 1] == pytest.approx(front[:, 1].max()+.12)


def test_a_single_protruding_leg_sets_the_clearance_across_the_row():
    x = np.arange(-5, 6)*.30
    y = np.array([-.9, -.83, -.91, -.85, -.65, -.48, -.65, -.85, -.91, -.83, -.9])
    legs = np.column_stack((x, y))
    curve, = chair_leg_curves([_segment(a, b) for a, b in zip(legs, legs[1:])])
    assert curve.shape == (2, 2)
    assert curve[:, 0] == pytest.approx([x.min(), x.max()])
    assert curve[:, 1] == pytest.approx(y.max()+.12)


def test_outer_tips_define_the_line_across_a_recess_with_asymmetric_rear_legs():
    # More returns at the back right tilt the principal axis away from the
    # aisle. Both exposed feet should still determine the driving direction.
    front = np.array([[-.9, -.65], [.9, -.65]])
    rear = np.array([[-.6, -.89], [-.22, -.92], [.15, -1.05], [.44, -1.08], [.71, -1.13]])
    legs = np.vstack((front[0], rear, front[1]))
    guide, = chair_leg_curves([_segment(a, b) for a, b in zip(legs, legs[1:])])
    assert guide == pytest.approx(front+[0., .12])


def test_a_straight_leg_guide_leaves_unsupported_perimeter_spans_open():
    band = PerimeterBand(mapped_wall(y=-1.25))
    gap = np.array([band.grid.cell_to_world(i, 0)[0] for i in range(band.grid.width)])
    band.mask[:, np.abs(gap) < .2] = False
    a, b = np.array([[-.6, -.8], [.6, -.8]])
    guides = leg_guide_segments([_segment(a, b)], band, (0., 0., 0.))
    assert len(guides) == 2
    assert all(edge.end[0] < -.19 or edge.start[0] > .19 for edge in guides)


def test_square_chair_cluster_tracks_its_aisle_face_after_small_scan_changes():
    for depth in (.39, .41):
        corners = np.array([[-.20, -.75], [.20, -.75], [.20, -.75-depth], [-.20, -.75-depth]])
        curve, = chair_leg_curves([_segment(a, b) for a, b in zip(corners, np.roll(corners, -1, axis=0))])
        assert np.ptp(curve[:, 0]) == pytest.approx(.40)
        assert curve[:, 1] == pytest.approx(-.63)


def test_curve_leaves_doorway_and_depth_jump_open():
    left, right, behind = np.array([[[-1., -.8], [-.4, -.8]], [[.4, -.8], [1., -.8]],
                                     [[-.65, -1.35], [.65, -1.35]]])
    curves = list(chair_leg_curves([_segment(*pair) for pair in (left, right, behind)]))
    assert len(curves) == 3 and all(np.ptp(p[:, 1]) < .01 for p in curves)
    assert all(np.all(p[:, 0] <= -.39) or np.all(p[:, 0] >= .39) for p in curves if p[0, 1] > -1.)


def test_virtual_side_covers_a_brief_dropout_only_on_the_measured_span():
    grid = mapped_wall(y=-1.40)
    perimeter = PerimeterBand(grid)
    legs = [(-.24, -.8, .04), (.24, -.8, .04)]
    memory = LegGuideMemory()
    def observe(sec, x, posts, wall=()):
        scan = scan_outline((x, 0.), 0., wall, legs=posts)
        scan.header = SimpleNamespace(stamp=SimpleNamespace(sec=20, nanosec=round(sec*1e9)))
        return observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, grid=grid,
                             scan_map_pose=(x, 0., 0.), perimeter=perimeter, guide_memory=memory)

    assert observe(.0, 0., legs).virtual_side
    held = observe(.2, .04, [(.22, 0., .03)])
    assert held.virtual_side and not held.leg_boundary and not held.rotation_clear
    assert held.front_distance < .20
    background = [(-2., -1.4), (2., -1.4)]
    assert observe(.4, .08, [], background).virtual_side
    expired = observe(.52, .08, [], background)
    assert not expired.virtual_side and expired.right_wall.distance == pytest.approx(1.4)
    assert observe(.6, 0., legs).virtual_side
    assert observe(.7, .38, []).right_wall is None
    assert observe(.8, 0., legs).virtual_side
    closer = observe(.9, 0., [], [(-2., -.45), (2., -.45)])
    assert not closer.virtual_side and closer.right_wall.distance == pytest.approx(.45)


def test_robot_follows_chair_leg_row_even_with_a_farther_wall_visible():
    legs = [(i*.5, 0., .035) for i in range(-3, 12)]
    background = [(-5., -.75), (8., -.75)]
    grid = mapped_wall(y=-.75)
    perimeter = PerimeterBand(grid)
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    x, y, yaw = 0., 1.04, 0.
    for step in range(100):
        scan = scan_outline((x, y), yaw, background, legs=legs)
        observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .86,
                                 grid=grid, scan_map_pose=(x, y, yaw), perimeter=perimeter)
        assert observed.virtual_links >= 2
        speed, turn = follower.command(observed, yaw, step*.2, position=(x, y))
        yaw += .2*turn
        x += .2*speed*math.cos(yaw)
        y += .2*speed*math.sin(yaw)

    assert follower.state == 'following'
    assert x > 2.6 and y == pytest.approx(1.02, abs=.06)


def test_virtual_wall_inside_the_safety_margin_stops_wall_following():
    scan = scan_outline((0., 0.), 0., (), legs=((-0.20, -.24, .035), (.20, -.24, .035)))
    observed = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80,
                             grid=mapped_wall(y=-.80), scan_map_pose=(0., 0., 0.))

    assert observed.virtual_blocked
    follower = RightWallFollower(WallSettings())
    follower.state = 'following'
    assert follower.command(observed, 0., 0.) == (0., 0.)


@pytest.mark.parametrize('yaw', [0., 1.3, 2.75, -2.])
@pytest.mark.parametrize('convex', [True, False])
def test_all_around_corner_records_survive_rotation(yaw, convex):
    faces = [(.6, 1.6), (.6, 1.), (1.1, 1.)] if convex else [(.6, .55), (.6, 1.), (.1, 1.)]
    scan = scan_outline((0., 0.), yaw, faces)
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, 1., record_corners=True)
    corner, = obs.scan_corners
    bearing = yaw+scan.angle_min+corner.beam*scan.angle_increment
    distance = scan.ranges[corner.beam]
    assert (distance*math.cos(bearing), distance*math.sin(bearing)) == pytest.approx((.6, 1.), abs=.014)
    assert corner.shape == ('convex' if convex else 'concave')


@pytest.mark.parametrize('pose, links', [((0., 0., 0.), True), ((0., 3., 0.), False), (None, False)])
def test_wall_and_center_legs_keep_raw_hits_but_only_the_wall_has_bridges(pose, links):
    scan = scan_outline((0., 0.), 0., [], legs=[(.4, -.5, .04), (.8, -.5, .04), (.8, -.9, .04)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, 1., record_corners=True,
                        pass_right_margin=.01, grid=mapped_wall(y=-1.2), scan_map_pose=pose)
    assert bool(obs.virtual_links) == bool(obs.leg_boundary) == links
    assert len(obs.passing_points) and not obs.scan_corners


@pytest.mark.parametrize('lap', [True, False])
def test_one_scan_sees_wall_side_and_interior_posts(lap):
    grid = mapped_wall(y=-1.8)
    legs = [(-.2, -1., .04), (.2, -1., .04), (-.2, .15, .04), (.2, .15, .04)]
    scan = scan_outline((0., 0.), 0., (), legs=legs)
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, grid=grid,
                        scan_map_pose=(0., 0., 0.), pass_right_margin=.01, follow_obstacle_rows=lap)
    assert obs.virtual_links == 1 and all(edge.start[1] < -.8 for edge in obs.leg_boundary)
    assert not obs.virtual_blocked and not obs.rotation_clear
    assert obs.front_distance < .22 and np.any(obs.passing_points[:, 1] > 0)


def test_interior_pair_cannot_establish_a_physical_wall_via_the_line_fit():
    scan = scan_outline((0., 0.), 0., (), legs=[(-.18, -.70, .035), (.18, -.70, .035)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .80,
                        pass_right_margin=.01, grid=mapped_wall(y=-3.), scan_map_pose=(0., 0., 0.))
    assert obs.right_wall is None and not obs.leg_boundary and len(obs.passing_points)


def test_box_profile_can_confirm_a_corner_beyond_the_local_wall_sensing_radius():
    faces = [(2., 5.3), (2., 4.5), (3., 4.5)]
    scan = scan_outline((0., 0.), 0., faces)
    args = (scan, (0., 0., 0.), (0., 0., 0., 1.), .22, 1.)
    assert not observe_walls(*args, record_corners=True).scan_corners
    corners = observe_walls(*args, record_corners=True, corner_range_m=7.5).scan_corners
    assert any(corner.shape == 'convex' for corner in corners)


def test_survey_axis_includes_return_leg_and_skips_end_walls():
    from tb4_mission.right_wall import follows_survey_axis

    first = 2.1
    for offset in (0., math.pi, -math.pi, math.radians(23)):
        assert follows_survey_axis(first+offset, first)
    for offset in (math.pi/2, -math.pi/2, math.radians(35)):
        assert not follows_survey_axis(first+offset, first)


def test_path_only_turn_counts_distinct_recent_views_before_settling():
    view = CornerCameraView(0., .8, .5, 0., count_during_turn=True)
    view.command(0., 0., 10., stopped=True, clearance=True)
    for t, yaw in [(9., -.8), (10.1, -.2), (10.2, -.7), (10.2, -.7), (10.4, -.75)]:
        view.record_frame(t, yaw)
    assert view.frames == 2
    view.command(-.8, 1., 11., stopped=True, clearance=True)
    view.command(-.8, 1.1, 11.1, stopped=True, clearance=True)
    assert view.phase == 'observing'
    view.record_frame(11.2, -.8)
    view.command(-.8, 1.2, 11.2, stopped=True, clearance=True)
    assert view.frames == 3 and view.phase == 'returning'
