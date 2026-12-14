import math
from dataclasses import replace

import numpy as np
import pytest

from tb4_mission.right_wall import WallObservation, side_sweep


def side(gap):
    points = np.array([[x, -gap] for x in np.linspace(-.6, .6, 19)])
    return WallObservation(3., None, None, passing_points=points)


def test_sweep_overlaps_at_close_range_and_sees_behind_a_post():
    obs = side(.94)
    angle, spacing = side_sweep(obs, 'following')
    assert angle == pytest.approx(math.radians(115))
    assert .95 < spacing <= 1.15
    assert side_sweep(side(.50), 'following')[1] < spacing
    clutter = replace(obs, passing_points=np.vstack((obs.passing_points, [.12,-.43])))
    for scan, state in ((clutter, 'following'), (obs, 'passing_straight')):
        behind, step = side_sweep(scan, state)
        assert angle < behind < math.pi
        assert step <= .75


def test_survey_never_replaces_turn_control_or_rotates_without_clearance():
    obs = side(.95)
    for change in (dict(virtual_blocked=True), dict(rotation_clear=False),
                   dict(front_distance=.45), dict(passing_points=None),
                   dict(passing_points=np.array([[.7, .8], [-1., -1.]]))):
        assert side_sweep(replace(obs, **change), 'following') is None
    for state in ('straight', 'aligning_corner', 'to_tip', 'searching_clear_route'):
        assert side_sweep(obs, state) is None


def test_long_wall_axis_uses_only_live_free_space_and_preserves_return_heading():
    from tb4_mission.frontier import GridMap
    from tb4_mission.perimeter_entry import PerimeterEntry
    from tb4_mission.right_wall import follows_survey_axis

    scene = np.full((220, 260), -1, dtype=np.int8)
    scene[40:120, 50:130] = 0
    grid = GridMap(260, 220, .1, -9., 4., .5, scene.ravel())
    entry = PerimeterEntry()
    # The square partial observation does not yet justify switching axes.
    assert entry.survey_heading(grid, 0., .5, 1.) == 1.
    scene[40:200, 50:130] = 0
    assert entry.survey_heading(grid, .25, .5, 1.) == 1.
    axis = entry.survey_heading(grid, 2., .5, 1.)
    assert follows_survey_axis(1.+math.pi/2, axis)
    assert follows_survey_axis(1.-math.pi/2, axis)
    assert not follows_survey_axis(1., axis)
    # If the first wall is already long, keep the odometry axis unchanged.
    assert PerimeterEntry().survey_heading(grid, 2., .5+math.pi/2, -.9) == -.9
