"""Sensor-only entry and closure checks for the SLAM tour."""
import math
from dataclasses import replace

import numpy as np
import pytest

from tb4_mission.frontier import GridMap
from tb4_mission.perimeter_entry import PerimeterEntry, approach_angle, supported_side
from tb4_mission.right_wall import WallObservation, WallSegment, WallLine, WallSettings
from tb4_mission.wall_perimeter import PerimeterBand


def approach():
    face = WallSegment(np.array([-3., 2.]), np.array([-3., -2.]), WallLine(-math.pi/2, 3.))
    points = np.array([[-3., y] for y in np.arange(-2., 2., .05)] + [[.52, 0.]])
    return WallObservation(.52, None, None, physical_faces=(face,), passing_points=points)


def test_turn_away_from_post_only_when_a_clear_approach_exists():
    obs = approach()
    assert abs(approach_angle(obs, .22)) == pytest.approx(math.pi)
    blocked = np.vstack((obs.passing_points, [-.55, 0.]))
    assert approach_angle(replace(obs, passing_points=blocked), .22) is None
    virtual = replace(obs.physical_faces[0], virtual=True)
    assert approach_angle(replace(obs, physical_faces=(virtual,)), .22) is None


def test_entry_respects_clearance_timeout_and_heading_wrap():
    settings = WallSettings()
    entry = PerimeterEntry()
    assert entry.steer(approach(), (0, 0), 2., 0., .22, settings) == -settings.max_turn_rad_s
    assert entry.steer(approach(), (0, 0), 2.-math.pi, 1., .22, settings) is None
    assert entry.done
    for field in [dict(rotation_clear=False), dict(virtual_blocked=True)]:
        entry = PerimeterEntry()
        assert entry.steer(replace(approach(), **field), (0, 0), 0., 0., .22, settings) is None
    entry = PerimeterEntry()
    entry.steer(approach(), (0, 0), 0., 0., .22, settings)
    assert entry.steer(approach(), (0, 0), 0., settings.alignment_timeout_sec, .22, settings) is None


def test_right_line_needs_both_lidar_span_and_live_map_perimeter():
    cells = np.zeros((120, 120), dtype=np.int8)
    cells[:11] = -1
    cells[11] = 100
    band = PerimeterBand(GridMap(120, 120, .05, -3., -1.45, 0., cells.ravel()))
    points = np.array([[x, -.86] for x in np.arange(-2., 2., .05)])
    obs = WallObservation(3., None, WallLine(0., .86), passing_points=points, scan_map_pose=(0., 0., 0.))
    assert supported_side(obs, band)
    assert not supported_side(replace(obs, scan_map_pose=(0., 3., 0.)), band)
    assert not supported_side(replace(obs, virtual_side=True), band)
    assert not supported_side(replace(obs, passing_points=points[34:46]), band)
    assert not supported_side(replace(obs, scan_map_pose=None), band)


def test_out_and_back_is_not_a_lap_even_on_a_diagonal():
    entry = PerimeterEntry()
    start = (1., 2., math.pi/4)
    assert not entry.traversed(start, (8., 9.))
    assert not entry.traversed(start, start[:2])
    assert entry.traversed(start, (-2., 5.))


def test_compact_turn_keeps_rate_limit_and_rotation_clearance():
    from tb4_mission.right_wall import CornerCameraView
    view = CornerCameraView(0., 1.5, .6, 0., count_during_turn=True, turn_gain=3.5)
    assert view.command(0., 0., 0., stopped=True, clearance=True) == -.6
    assert view.command(-1.4, 1., 1., stopped=False, clearance=True) == pytest.approx(-.35)
    assert view.command(-1.4, 1., 1., stopped=False, clearance=False) == 0.
    assert view.command(-1.5, 2., 2., stopped=True, clearance=True) == 0.
    assert view.phase == 'observing'
    view.command(-1.5, 2.2, 2.2, stopped=True, clearance=True)
    assert view.phase == 'observing'


def test_handoff_only_defers_blocked_start_when_still_approaching_reference():
    from tb4_mission.perimeter_entry import prefer_later_handoff
    cells = np.zeros((100, 100), dtype=np.int8)
    grid = GridMap(100, 100, .05, -2.5, -2.5, 0., cells.ravel())
    pose = (0., 0., 0.)
    obs = WallObservation(2., None, None, scan_map_pose=pose, passing_points=np.array([[0., -.27]]))

    def defer(scan, reference=.4, speed=.15):
        return prefer_later_handoff(grid, scan, pose, pose[:2], 0., (reference, 0., 0.), .22, speed)

    assert defer(obs)
    assert not defer(obs, reference=-.1)
    assert not defer(obs, speed=0.)
    assert not defer(replace(obs, passing_points=np.array([[0., -.60]])))
    assert not defer(replace(obs, scan_map_pose=None))
