"""Behavioral regressions for rows that merge into a long return during SLAM."""
from dataclasses import replace
import math

import numpy as np
import pytest

from tb4_mission.corner_diagonal import rotation
from tb4_mission.right_wall import (WallLine, WallObservation, WallSettings, _segment,
                                    mapped_side_rows, observe_walls)
from tb4_mission.straight_wall import StraightWallFollower
from tb4_mission.wall_bypass import WallBypass, linked_row_return
from tb4_mission.wall_perimeter import PerimeterBand
from test_right_wall import mapped_wall, scan_outline


def add_feet(grid, points):
    for x, y in points:
        c, r = grid.world_to_cell(x, y)
        grid.data.reshape(grid.height, grid.width)[r:r+2, c:c+2] = 100


def test_map_row_carries_the_side_past_a_missing_middle_foot():
    grid = mapped_wall(y=-1.48)
    feet = np.array([[-.48, -.9], [-.04, -.99], [.38, -.93]])
    add_feet(grid, feet)
    before = grid.data.copy()
    scan = scan_outline((0., 0.), 0., [(-2., -1.48), (2., -1.48)],
                        legs=[(*feet[0], .03), (*feet[-1], .03)])
    obs = observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95, follow_obstacle_rows=True,
                        grid=grid, scan_map_pose=(0., 0., 0.))
    assert not obs.leg_links
    assert obs.virtual_side and len(obs.mapped_rows) == 1
    edge, group = obs.mapped_rows[0]
    assert len(group) == 3 and edge.start[0] < 0. < edge.end[0]
    assert .65 < obs.right_wall.distance < .90
    assert np.array_equal(grid.data, before)
    # The same static map cannot keep steering through an empty scan.
    assert not list(mapped_side_rows(PerimeterBand(grid), (0., 0., 0.), feet[:1], .55))


def test_opening_and_isolated_interior_returns_keep_their_topology():
    grid = mapped_wall(y=-1.55)
    feet = np.array([[x, -.92] for x in (-1.25, -.85, -.43, .43, .85, 1.25)])
    add_feet(grid, feet)
    rows = list(mapped_side_rows(PerimeterBand(grid), (0., 0., 0.), feet, .55))
    assert len(rows) == 2
    assert rows[0][0].end[0] < -.30 and rows[1][0].start[0] > .30
    interior = mapped_wall(y=-3.0)
    add_feet(interior, feet)
    assert not list(mapped_side_rows(PerimeterBand(interior), (0., 0., 0.), feet, .55))


def test_solid_box_does_not_supply_three_mapped_feet():
    grid = mapped_wall(y=-1.55)
    col, row = grid.world_to_cell(-.40, -.90)
    grid.data.reshape(grid.height, grid.width)[row:row+8, col:col+16] = 100
    hits = np.array([[x, -.5] for x in (-.3, 0., .3)])
    assert not list(mapped_side_rows(PerimeterBand(grid), (0., 0., 0.), hits, .55))


@pytest.mark.parametrize('angle', [0., 1.34, -2.1])
@pytest.mark.parametrize('mapped', [False, True])
def test_rejoin_elongated_row_in_incoming_wall_frame(angle, mapped):
    feet = np.array([[.4, -.58], [.62, -.5], [.84, -.55]])
    guide = _segment(np.array([.25, -.38]), np.array([1.10, -.38]), virtual=True)
    links = tuple(_segment(a, b) for a, b in zip(feet, feet[1:]))
    obs = WallObservation(math.inf, None, WallLine(0., .95), leg_boundary=() if mapped else (guide,),
                          leg_links=() if mapped else links, mapped_rows=((guide, feet),) if mapped else ())
    axes, pos = rotation(angle), np.array([1., 2.])
    origin = pos + axes@np.array([0., -.95])
    low, high = np.array([.28, .32]), np.array([.97, .49])
    def match(view, a=low, b=high):
        return linked_row_return(view, pos, angle, origin, axes, a, b, .55)
    assert match(obs)
    assert not match(obs, low, high+[0., .22])  # Deep box.
    assert not match(obs, low+[.7, 0.], high+[.7, 0.])  # Neighboring object.
    assert not match(replace(obs, leg_links=(links[0], links[0]), mapped_rows=()))


def test_bypass_oscillation_stops_then_replans_only_after_base_has_stopped():
    grid = mapped_wall(y=-1.4)
    f = StraightWallFollower(WallSettings())
    f.state = 'bypassing_obstacle'
    f.wall_origin, f.wall_endpoint = np.array([0., -.86]), np.array([2., -.86])
    f.bypass = WallBypass(np.array([.5, .2]), np.array([1., .5]), .86)
    obs = WallObservation(math.inf, None, None, passing_points=np.empty((0, 2)))
    for i in range(13):
        x = 2.25 - .40*(i%2)
        command = f.command(obs, 0., i*2., position=(x, 0.), grid=grid, map_pose=(x, 0., 0.))
        if i < 12:
            assert f.bypass is not None
    assert command == (0., 0.) and f.bypass is None
    assert f.state == 'searching_clear_route' and f.bypass_replans == 1
    assert f.command(obs, 0., 24.2, position=(x, 0.), grid=grid, map_pose=(x, 0., 0.)) == (0., 0.)
    assert f.escape_target is None
    f.command(obs, 0., 24.4, position=(x, 0.), grid=grid, map_pose=(x, 0., 0.), stopped=True)
    assert f.escape_target is not None and f.escape_target[1] > .1


def test_slow_but_continued_progress_does_not_abandon_a_pass():
    route = WallBypass(np.zeros(2), np.ones(2), .95)
    for i in range(9):
        assert not route.stalled(i*.25, 10.*i)
    assert route.stalled(2., 104.)


def test_row_survives_a_map_merge_but_not_removal_or_stale_scans():
    from tb4_mission.right_wall import LegGuideMemory
    pose = (0., 0., 0.)
    feet = np.array([[-.45, -.90], [0., -.92], [.45, -.90]])
    grid = mapped_wall(y=-1.45)
    add_feet(grid, feet)
    band = PerimeterBand(grid)
    fresh = tuple(mapped_side_rows(band, pose, feet, .55))
    memory = LegGuideMemory()
    assert memory.supported_rows(fresh, pose, 0, band, feet)
    c, r = grid.world_to_cell(-.45, -.90)
    grid.data.reshape(grid.height, grid.width)[r:r+2, c:c+20] = 100
    merged = PerimeterBand(grid)
    assert not list(mapped_side_rows(merged, pose, feet, .55))
    moved = (.1, 0., 0.)
    held = memory.supported_rows((), moved, 1_000_000_000, merged, feet-[.1, 0.])
    assert len(held) == 1
    np.testing.assert_allclose(held[0][1], fresh[0][1]-[.1, 0.])
    assert not memory.supported_rows((), pose, 2_000_000_000, merged, feet[:1])
    cleared = PerimeterBand(mapped_wall(y=-1.45))
    assert not memory.supported_rows((), pose, 3_000_000_000, cleared, feet)
    assert not memory.supported_rows((), pose, 6_100_000_000, merged, feet)


def test_two_offset_rows_beyond_a_recess_are_not_woven_together():
    grid = mapped_wall(y=-2.60)
    front = np.array([[x, -1.74+.12*x] for x in (-.60, -.30, 0., .30, .60)])
    back = front+[.10, -.45]
    add_feet(grid, np.vstack((front, back)))
    band = PerimeterBand(grid)
    pose = (0., 0., 0.)
    both = list(mapped_side_rows(band, pose, np.vstack((front, back)), .55))
    assert len(both) == 2
    for edge, feet in both:
        assert len(feet) == 5 and np.ptp(feet[:, 1]) < .21
        assert abs(edge.line.heading-math.atan(.12)) < .09
    visible = list(mapped_side_rows(band, pose, front, .55))
    assert len(visible) == 1 and visible[0][0].line.distance < 1.7
    assert not list(mapped_side_rows(band, pose, front, .55, 1.35))


def _edge_observation(end_y):
    edge = _segment(np.array([.18, -.89]), np.array([.72, end_y]), virtual=True)
    return WallObservation(edge.front_distance(.28), edge.line, WallLine(.1, .96),
                           virtual_front=True, leg_boundary=(edge,))


def test_glancing_virtual_foot_does_not_latch_a_corner_heading():
    follower = StraightWallFollower(WallSettings())
    follower.state = 'following'
    obs = _edge_observation(-.20)
    v, w = follower.command(obs, 0., 1.)
    assert v == 0. and w > 0. and follower.state == 'following'
    # Once clear, the wall along our side still determines our travel.
    v, w = follower.command(WallObservation(2., None, WallLine(0., .85)), .05, 1.2)
    assert v > 0. and abs(w) < .01 and follower.state == 'following'


def test_row_across_lane_is_still_a_corner_and_clearance_is_required():
    follower = StraightWallFollower(WallSettings())
    follower.state = 'following'
    edge = _edge_observation(-.20)
    for blocked in (replace(edge, virtual_blocked=True), replace(edge, rotation_clear=False)):
        assert follower.command(blocked, 0., 0.) == (0., 0.)
    follower.command(_edge_observation(.35), 0., 1.)
    assert follower.state == 'aligning_corner'


def test_stationary_edge_rechecks_stop_before_route_search():
    follower = StraightWallFollower(WallSettings())
    follower.state = 'following'
    edge = _edge_observation(-.20)
    for i in range(10):
        assert follower.command(edge, 0., i*.2)[1] > 0.
    assert follower.command(edge, 0., 2.) == (0., 0.)
    assert follower.state == 'searching_clear_route'


@pytest.mark.parametrize('heading', [0., math.pi/2, -1.1])
def test_aisle_recovery_uses_approach_course_after_yaw_changes(heading):
    f = StraightWallFollower(WallSettings())
    grid = mapped_wall(y=-1.45)
    f.aisle_trace.extend(rotation(heading)@np.array([d, 0.]) for d in np.linspace(-1.5, 0., 15))
    f.start_route_search('search_exhausted')
    turn = -1.5
    local = np.array([[x, -.89] for x in (-.35, .04, .43)])@rotation(turn)
    links = tuple(_segment(a, b) for a, b in zip(local, local[1:]))
    obs = WallObservation(math.inf, None, None, leg_links=links, passing_points=local)
    kwargs = dict(position=(0., 0.), grid=grid, map_pose=(0., 0., turn))
    assert f.command(obs, heading+turn, 0., **kwargs) == (0., 0.)
    assert f.escape_target is None
    v, w = f.command(obs, heading+turn, .2, stopped=True, **kwargs)
    assert v == 0. and w > 0. and f.row_recoveries == 1
    np.testing.assert_allclose(f.escape_target, rotation(heading)[:, 0]*.50, atol=1e-6)
    # A new return on the chosen line cancels the recovery before driving.
    blocked = replace(obs, passing_points=np.array([[.40, 0.]])@rotation(turn))
    assert f.command(blocked, heading+turn, .4, **kwargs) == (0., 0.)
    assert f.escape_target is None


def test_aisle_recovery_requires_recent_motion_and_right_side_support():
    f = StraightWallFollower(WallSettings())
    grid = mapped_wall(y=-1.5)
    f.start_route_search('search_exhausted')
    f.aisle_trace.extend(np.array([d, 0.]) for d in np.linspace(-1.5, 0., 15))
    obs = WallObservation(math.inf, None, None, passing_points=np.empty((0, 2)))
    samples = np.linspace(0., 1., 12)[:, None]
    def candidate(observation, pos):
        return f._aisle_escape(observation, pos, 0., grid, (0., 0., 0.), samples, .22)
    assert candidate(obs, np.zeros(2)) is None
    feet = np.array([[x, -.85] for x in (-.4, 0., .4)])
    links = tuple(_segment(a, b) for a, b in zip(feet, feet[1:]))
    assert candidate(replace(obs, leg_links=links), np.array([2., 0.])) is None
    grid.data[:] = -1
    assert candidate(replace(obs, leg_links=links), np.zeros(2)) is None


def test_rough_return_requires_dense_live_hits_and_perimeter_support():
    from tb4_mission.right_wall import uneven_side_edge

    x = (np.arange(12)-5.5)*.1
    points = np.column_stack((x, -.98 + .19*x + .035*(-1.)**np.arange(12)))
    pose = (0., 0., 0.)
    band = PerimeterBand(mapped_wall(y=-1.2))

    def fit(hits, support=band):
        return uneven_side_edge(hits, support, pose, .28, 1.55)

    edge = fit(points)
    assert edge.virtual and abs(edge.line.heading-math.atan(.19)) < .04
    assert edge.line.distance == pytest.approx(.96, abs=.02)
    assert fit(points, PerimeterBand(mapped_wall(y=-3.5))) is None
    assert fit(np.delete(points, 5, axis=0)) is None
    assert fit(np.delete(points, [2, 3], axis=0)) is None
    assert fit(np.vstack((points, [.25, -.38]))) is None
    assert fit(points * [1., .25]) is None
    assert fit(points + np.column_stack((np.zeros(12), .5*x))) is None
    assert fit(points[:8]) is None


def _row_gap_case():
    f = StraightWallFollower(WallSettings())
    f.state = 'following'
    pose = (0., 0., 0.)
    grid = mapped_wall(y=-1.35)
    seen = WallObservation(3., None, WallLine(0., .9), virtual_side=True, scan_stamp=1,
                           passing_points=np.array([[-.24, -.95], [.23, -.94]]), scan_map_pose=pose)
    assert f.command(seen, 0., 0., grid=grid, map_pose=pose)[0] > 0.
    return f, grid, pose, replace(seen, scan_stamp=2, right_wall=None, virtual_side=False)


def test_brief_leg_gap_slows_without_search_and_recovers_on_the_next_scan():
    f, grid, pose, gap = _row_gap_case()
    assert f.command(gap, 0., .2, grid=grid, map_pose=pose) == (.07, 0.)
    assert f.state == 'following'
    assert f.command(gap, 0., .3, grid=grid, map_pose=pose) == (0., 0.)
    side = replace(gap, scan_stamp=3, right_wall=WallLine(0., .90), virtual_side=True)
    assert f.command(side, 0., .4, grid=grid, map_pose=pose)[0] > .07
    assert f.row_resumes == f.row_dropouts == f.row_creep_ticks == 1


def test_late_transform_or_occupied_path_cannot_cause_blind_translation():
    f, grid, pose, gap = _row_gap_case()
    for sample in (replace(gap, scan_map_pose=None), replace(gap, scan_stamp=3, passing_points=None),
                   replace(gap, scan_stamp=4, passing_points=np.array([[.41, .17], [-.25, -.94], [.23, -.94]]))):
        assert f.command(sample, 0., .2, grid=grid, map_pose=pose) == (0., 0.)
    assert f.row_creep_ticks == 0
    assert f.command(replace(gap, scan_stamp=5), 0., .65, grid=grid, map_pose=pose) == (0., 0.)
    assert f.command(replace(gap, scan_stamp=6), 0., 1.05, grid=grid, map_pose=pose)[1] < 0.
    assert f.state == 'searching_right_wall'


def test_dropout_does_not_hide_a_real_front_corner():
    f, grid, pose, gap = _row_gap_case()
    corner = replace(gap, front_distance=.75, front_wall=WallLine(math.pi/2, .75))
    f.command(corner, 0., .2, grid=grid, map_pose=pose)
    assert f.state == 'aligning_corner' and f.row_dropouts == 0


def test_two_live_tips_can_use_an_earlier_middle_foot_after_slam_merges_the_row():
    from types import SimpleNamespace
    from tb4_mission.right_wall import LegGuideMemory
    grid = mapped_wall(y=-1.50)
    # Single connected SLAM component. Individual compact hits are still
    # visible to the laser, but the grid cannot segment three distinct legs.
    c, r = grid.world_to_cell(-.45, -.95)
    grid.data.reshape(grid.height, grid.width)[r:r+2, c:c+20] = 100
    memory = LegGuideMemory()

    def observe(x, sec, legs):
        scan = scan_outline((x, 0.), 0., (), legs=[(a, -.94, .03) for a in legs])
        scan.header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=0))
        return observe_walls(scan, (0., 0., 0.), (0., 0., 0., 1.), .22, .95,
                             follow_obstacle_rows=True, grid=grid, scan_map_pose=(x, 0., 0.),
                             guide_memory=memory)

    assert not observe(-.11, 1, [0.]).tracked_side
    obs = observe(0., 2, [-.35, .35])
    assert not obs.mapped_rows and not obs.leg_links
    assert obs.tracked_side and obs.virtual_side and not obs.virtual_front
    assert .75 < obs.right_wall.distance < .90
    assert not observe(.04, 3, [-.35]).tracked_side
    assert not observe(.05, 4, [-.35, .35]).tracked_side


def test_temporal_fit_cannot_bridge_a_doorway_or_join_offset_rows():
    from tb4_mission.leg_curve import supported_span
    history = np.array([[0., -1.]])
    assert supported_span(np.array([[-.48, -1.], [.48, -1.]]), history, .55) is None
    assert supported_span(np.array([[-.34, -1.], [.34, -1.4]]), history, .55) is None
    assert supported_span(np.array([[-.32, -1.], [.32, -1.]]), history+[0., .24], .55) is None
    assert supported_span(np.array([[.08, -1.], [.67, -1.]]), history, .55) is None
