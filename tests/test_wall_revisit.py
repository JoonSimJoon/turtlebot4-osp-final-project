import math

import numpy as np
import pytest

from tb4_mission.frontier import GridMap
from tb4_mission.wall_revisit import covered, long_sides, next_view


def room(yaw=0.):
    cells = np.zeros((180, 100), np.int8)
    cells[[0, -1], :] = cells[:, [0, -1]] = 100
    return GridMap(100, 180, .05, -2., 3., yaw, cells.ravel())


MOUNT = (.08, 0., 0.)
FOV = (-.4, .4)


@pytest.mark.parametrize('angle', [0., .66, -math.pi/2])
def test_room_axes_rotated_and_foreground_post(angle):
    grid = room(angle)
    grid.data.reshape(180, 100)[87:94, 24:26] = 100
    sides = list(long_sides(grid))
    assert len(sides) == 2
    assert np.dot(sides[0][1], sides[1][1]) == pytest.approx(-1.)
    for anchors, normal in sides:
        assert abs(normal @ [math.cos(angle), math.sin(angle)]) > .99
        assert len(anchors) > 35
        assert all(grid.world_to_cell(*xy)[0] in (0, 1, 98, 99) for xy in anchors)


def test_history_requires_full_fov_three_samples_and_unblocked_paper_edges():
    grid = room()
    anchor = np.array([[-1.95, 7.5]])
    pose = (-.75, 7.5, math.pi)
    free = grid.data.reshape(180, 100) == 0

    def viewed(views):
        return covered(grid, free, anchor, np.array([1., 0.]), views, MOUNT, FOV)[0]

    assert not viewed([])
    assert not viewed([pose]*2)
    assert not viewed([(-.75, 7.5, math.pi+.35)]*4)
    assert not viewed([(1., 7.5, math.pi)]*3)
    assert viewed([pose, pose, (0., 0., 0.), pose])
    # A ray to the middle is clear but a paper edge is hidden.
    free[91, 10:14] = False
    assert not viewed([pose]*3)


def test_room_planner_avoids_duplicates_and_unreachable_stops():
    grid = room()
    grid.data.reshape(180, 100)[:, 48:53] = -1
    pose = (-1., 7., 0.)
    first, stats = next_view(grid, pose, [], MOUNT, FOV, .22, [])
    assert first.x < 0 and stats['gain'] > 0
    previous = [(first.x, first.y)]
    other, _ = next_view(grid, pose, [], MOUNT, FOV, .22, previous)
    assert other.x < 0 and math.dist(previous[0], (other.x, other.y)) >= .75
    assert next_view(grid, (.5, 7., 0.), [], MOUNT, FOV, .22, [])[0] is None


def test_already_covered_walls_and_empty_map_do_not_trigger_motion():
    grid = room()
    history = []
    for anchors, normal in long_sides(grid):
        for point in anchors:
            pose = (*(point+normal), math.atan2(-normal[1], -normal[0]))
            history.extend([pose]*3)
    goal, stats = next_view(grid, (-1., 7., 0.), history, MOUNT, FOV, .22, [])
    # The four extreme corners cannot fit a paper without touching an end wall.
    assert goal is None and stats['gain'] == 0
    assert 0 <= stats['missing'] <= 4 < stats['sites']
    grid.data[:] = -1
    assert not list(long_sides(grid))
