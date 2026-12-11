import math

import numpy as np
import pytest

from tb4_mission.frontier import GridMap, inflated_free, reachable_distances
from tb4_mission.corner_inspection import corner_visible, right_angle_corners
from tb4_mission.fast_frontier import (plan_mapping, visible_unknown_area, StartPositionBlocked,
                                      frontier_near, _distances)


def make_grid(data, resolution=0.1, origin=(0., 0., 0.)):
    data = np.asarray(data)
    return GridMap(data.shape[1], data.shape[0], resolution, *origin,
                   tuple(int(v) for v in data.ravel()))


def test_fast_route_distances_match_reference_in_detour_and_blocked_corners():
    safe = np.ones((18, 24), dtype=bool)
    safe[:14, 12] = False
    safe[1, 2] = safe[2, 1] = False
    grid = make_grid(np.where(safe, 0, 100))
    distances = _distances(safe, (8, 3), grid.resolution)
    reference = reachable_distances(grid, bytearray(safe.ravel()), (3, 8))
    for index, distance in reference.items():
        assert distances.ravel()[index] == pytest.approx(distance*grid.resolution)
    assert distances[8, 18] > 2.0  # Euclidean distance is only 1.5 m.
    corner = np.array([[True, False], [False, True]])
    assert math.isinf(_distances(corner, (0, 0), 1.)[1, 1])


def test_full_component_search_finds_frontier_more_than_2_5_m_away():
    data = np.full((50, 100), -1)
    data[2:48, 2:80] = 0
    grid = make_grid(data)
    plan = plan_mapping(grid, 2., 2.5, robot_radius=.22)
    assert plan.goals
    # Blacklist every nearby viewpoint: the far boundary must remain available.
    plan = plan_mapping(grid, 2., 2.5, robot_radius=.22,
                        blacklist=[(2., 2.5, 4.)])
    assert plan.goals and plan.goals[0].path_distance > 4.
    for goal in plan.goals:
        cx, cy = grid.world_to_cell(goal.x, goal.y)
        assert grid.data[cy*grid.width+cx] == 0
        assert inflated_free(grid, .22)[cy*grid.width+cx]
        assert frontier_near(grid, goal.x, goal.y)


def test_long_boundary_produces_multiple_viewpoints_and_rotates_with_origin():
    data = np.full((60, 50), -1)
    data[:, :35] = 0
    grid = make_grid(data, origin=(3., -2., math.pi/2))
    robot = grid.cell_to_world(12, 30)
    plan = plan_mapping(grid, *robot, robot_yaw=math.pi/2)
    assert len(plan.goals) >= 3
    assert all(abs(math.atan2(math.sin(g.yaw-math.pi/2),
                              math.cos(g.yaw-math.pi/2))) < .2 for g in plan.goals)


def test_walls_block_information_gain_and_disconnected_frontiers():
    data = np.zeros((40, 50), dtype=int)
    data[:, 25] = 100
    data[:, 26:] = -1
    grid = make_grid(data)
    assert visible_unknown_area(grid, (15, 20), sensor_range=3.) == 0
    plan = plan_mapping(grid, 1.5, 2.)
    assert not plan.goals and plan.frontier_cells == 0
    data[12:28, 25] = 0
    grid = make_grid(data)
    assert visible_unknown_area(grid, (15, 20), sensor_range=3.) > 0
    assert plan_mapping(grid, 1.5, 2.).goals


def test_no_false_completion_when_blacklisted_or_boundary_too_narrow():
    data = np.zeros((35, 50), dtype=int)
    data[:, 35:] = -1
    plan = plan_mapping(make_grid(data), 1.5, 1.5, blacklist=[(2., 2., 10.)])
    assert not plan.goals and plan.frontier_cells > 0
    closed = plan_mapping(make_grid(np.zeros((35, 50))), 1.5, 1.5)
    assert not closed.goals and closed.frontier_cells == 0


def test_limits_raise_instead_of_claiming_exploration_complete():
    grid = make_grid(np.zeros((30, 30)))
    with pytest.raises(ValueError, match='search limit'):
        plan_mapping(grid, 1.5, 1.5, max_cells=200)
    with pytest.raises(ValueError, match='outside'):
        plan_mapping(grid, -5., -5.)
    with pytest.raises(ValueError):
        plan_mapping(grid, 1.5, 1.5, linear_speed=float('nan'))


def test_blocked_start_reports_clearance_without_relaxing_footprint():
    data = np.zeros((30, 30), dtype=int)
    data[10, :] = 100
    grid = make_grid(data, resolution=.05)
    robot = grid.cell_to_world(15, 15)
    with pytest.raises(StartPositionBlocked, match=r'occupancy=0, clearance=0.250m, required>0.255m'):
        plan_mapping(grid, *robot, robot_radius=.22)
    # A genuinely clear start passes the same footprint test.
    assert plan_mapping(grid, *grid.cell_to_world(15, 19), robot_radius=.22)


def test_heading_cost_prefers_forward_symmetric_frontier():
    data = np.full((45, 85), -1)
    data[2:43, 12:73] = 0
    grid = make_grid(data)
    right = plan_mapping(grid, 4.25, 2.25, robot_yaw=0.)
    left = plan_mapping(grid, 4.25, 2.25, robot_yaw=math.pi)
    assert right.goals and left.goals
    assert right.goals[0].x > 4.25
    assert left.goals[0].x < 4.25


@pytest.mark.parametrize('attached', [False, True])
def test_corner_goals_include_boxes_and_wall_pillars_and_skip_inspected(attached):
    data = np.zeros((90, 100), dtype=int)
    data[36:49, 48:60] = 100
    if attached:
        data[:, 60:63] = 100
    grid = make_grid(data, resolution=.05, origin=(3., -2., .4))
    robot = grid.cell_to_world(25, 36)
    plan = plan_mapping(grid, *robot, inspected_corners=())
    assert not plan.goals and plan.frontier_cells == 0
    assert plan.corner_goals
    corner = grid.cell_to_world(48, 36)
    goal = next(g for g in plan.corner_goals if math.dist(g.corner, corner) < .1)
    assert .50 <= math.dist((goal.x, goal.y), goal.corner) <= .90
    assert corner_visible(grid, (goal.x, goal.y), goal.corner)
    cx, cy = grid.world_to_cell(goal.x, goal.y)
    assert inflated_free(grid, .22)[cy * grid.width + cx]
    replanned = plan_mapping(grid, *robot, inspected_corners=(goal.corner,))
    assert all(math.dist(g.corner, goal.corner) > .18 for g in replanned.corner_goals)


def test_corner_detector_rejects_straight_walls_and_planner_respects_visibility_and_reachability():
    data = np.zeros((90, 100), dtype=int)
    data[:, 40] = 100
    grid = make_grid(data, resolution=.05)
    assert right_angle_corners(grid, data >= 65, ()) == []
    data[34:51, 51:68] = 100
    grid = make_grid(data, resolution=.05)
    corner = grid.cell_to_world(51, 34)
    assert not corner_visible(grid, grid.cell_to_world(32, 34), corner)
    plan = plan_mapping(grid, *grid.cell_to_world(30, 34), inspected_corners=())
    assert plan.uninspected_corners == 4 and not plan.corner_goals
