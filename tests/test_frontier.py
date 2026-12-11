import math
import pytest

from tb4_mission.frontier import (GridMap, find_coverage_goal, find_frontiers,
                                 inflated_free, known_line_of_sight, planning_context,
                                 planning_diagnostics, reachable_distances)


def grid(rows, resolution=1.0, origin=(0.0, 0.0, 0.0)):
    symbols = {'.': 0, '#': 100, '?': -1}
    return GridMap(len(rows[0]), len(rows), resolution, *origin,
                   tuple(symbols[cell] for row in rows for cell in row))


def test_coordinates_respect_rotated_origin_and_cell_centers():
    value = grid(['..', '..'], 0.5, (2.0, -3.0, math.pi / 2))
    assert value.cell_to_world(0, 0) == pytest.approx((1.75, -2.75))
    for x in range(2):
        for y in range(2):
            assert value.world_to_cell(*value.cell_to_world(x, y)) == (x, y)
    assert value.world_to_cell(2.1, -3.1) == (-1, -1)


def test_reject_invalid_maps():
    with pytest.raises(ValueError):
        GridMap(2, 3, 1.0, 0, 0, 0, (0,))
    with pytest.raises(ValueError):
        GridMap(1, 1, 0.0, 0, 0, 0, (0,))


def test_no_diagonal_corner_cutting():
    value = grid(['.#', '#.'])
    distances = reachable_distances(value, inflated_free(value, 0.0), (0, 0))
    assert distances == {0: 0.0}


def test_unknown_is_not_traversable():
    value = grid(['.?.', '.?.', '.?.'])
    reachable = reachable_distances(value, inflated_free(value, 0.0), (0, 1))
    assert set(reachable) == {0, 3, 6}


def test_inflation_blocks_wall_clearance():
    value = grid(['.....', '..#..', '.....'], resolution=0.1)
    safe = inflated_free(value, 0.1)
    assert safe[0] == 1
    assert safe[6] == 0
    assert safe[7] == 0
    assert safe[8] == 0
    assert safe[2] == 0


def test_frontier_goal_is_in_known_space_and_faces_unknown():
    value = grid(['.........???'] * 8, resolution=0.1)
    result = find_frontiers(value, 0.25, 0.35, robot_radius=0.1,
                            standoff=0.15, min_cluster_cells=3,
                            min_goal_distance=0.1)
    assert result
    goal = result[0]
    assert 0.45 <= goal.x <= 0.75
    assert abs(goal.yaw) < 0.4
    cell = value.world_to_cell(goal.x, goal.y)
    assert value.data[cell[1] * value.width + cell[0]] == 0


def test_disconnected_frontier_is_not_selected():
    value = grid(['....#....???'] * 8, resolution=0.1)
    result = find_frontiers(value, 0.15, 0.35, robot_radius=0.0,
                            standoff=0.0, min_cluster_cells=2,
                            min_goal_distance=0.0)
    assert result == []


def test_blacklist_and_explored_map_return_no_goal():
    value = grid(['.........???'] * 8, resolution=0.1)
    assert not find_frontiers(value, 0.25, 0.35, robot_radius=0.0,
                               min_cluster_cells=2, blacklist=[(0.6, 0.4, 10.0)])
    assert not find_frontiers(grid(['........'] * 8), 2.5, 2.5)


def test_search_is_bounded_and_returns_only_settled_distances():
    value = grid(['........'] * 8)
    result = reachable_distances(value, inflated_free(value, 0), (0, 0), max_cells=4)
    assert len(result) == 4
    assert result[0] == 0


def test_frontier_goal_rotates_with_map_origin():
    value = grid(['.........???'] * 8, resolution=0.1,
                 origin=(3.0, -1.0, math.pi / 2))
    robot = value.cell_to_world(2, 3)
    result = find_frontiers(value, *robot, robot_radius=0.1,
                            standoff=0.15, min_cluster_cells=3,
                            min_goal_distance=0.1)
    assert result
    assert result[0].yaw == pytest.approx(math.pi / 2, abs=0.4)


def test_fully_known_room_still_requires_camera_coverage():
    value = grid(['####################'] + ['#..................#'] * 18 +
                 ['####################'], resolution=0.2)
    assert find_frontiers(value, 1.0, 1.0, robot_radius=0.2) == []
    goal = find_coverage_goal(value, 1.0, 1.0, observed=[(1.0, 1.0)],
                              robot_radius=0.2, observation_radius=1.0)
    assert goal is not None
    assert math.hypot(goal.x - 1.0, goal.y - 1.0) > 1.0
    safe = inflated_free(value, 0.2)
    x, y = value.world_to_cell(goal.x, goal.y)
    assert safe[y * value.width + x]


def test_coverage_does_not_cross_wall_and_exhausts_observed_room():
    value = grid(['..........#..........'] * 10, resolution=0.2)
    goal = find_coverage_goal(value, 0.7, 0.9, robot_radius=0.2)
    assert goal is not None and goal.x < 2.0
    assert find_coverage_goal(value, 0.7, 0.9, robot_radius=0.2,
                               observed=[(0.7, 0.9)], observation_radius=3.0) is None


def test_coverage_blacklist_rejects_failed_viewpoints():
    value = grid(['..........'] * 10, resolution=0.2)
    assert find_coverage_goal(value, 0.7, 0.9, robot_radius=0.1,
                               blacklist=[(1.0, 1.0, 5.0)]) is None


def test_coverage_does_not_count_views_through_parallel_corridor_wall():
    width, height = 12, 24
    data = [100] * (width * height)
    for y in range(2, 22):
        for x in (2, 3, 4, 6, 7, 8):
            data[y * width + x] = 0
    for y in range(19, 22):
        for x in range(2, 9):
            data[y * width + x] = 0
    value = GridMap(width, height, 0.25, 0.0, 0.0, 0.0, tuple(data))
    observed = [value.cell_to_world(3, y) for y in range(3, 21)]
    robot = value.cell_to_world(3, 10)
    goal = find_coverage_goal(value, *robot, observed=observed,
                              robot_radius=0.22, observation_radius=1.2)
    assert goal is not None
    assert value.world_to_cell(goal.x, goal.y)[0] >= 6
    assert not known_line_of_sight(value, *robot, *value.cell_to_world(7, 10))


def test_visibility_supercover_blocks_corners_unknown_and_stale_observation_cells():
    assert known_line_of_sight(grid(['..', '..']), 0.5, 0.5, 1.5, 1.5)
    assert not known_line_of_sight(grid(['.#', '..']), 0.5, 0.5, 1.5, 1.5)
    assert not known_line_of_sight(grid(['.?', '..']), 0.5, 0.5, 1.5, 1.5)
    value = grid(['#.........'] * 10, resolution=0.2)
    # A stale SLAM observation now inside a wall cannot hide the entire room.
    assert find_coverage_goal(value, 0.7, 0.9, robot_radius=0.1,
                               observed=[(0.1, 0.9)], observation_radius=5.0) is not None


def blind_spot_map(*, frontier=True, origin=(0.0, 0.0, 0.0)):
    width, height, resolution = 60, 40, 0.05
    data = [0] * (width * height)
    for y in range(height):
        for x in range(width):
            if (frontier and x >= 50) or math.hypot(x - 20, y - 20) <= 2.1:
                data[y * width + x] = -1
    value = GridMap(width, height, resolution, *origin, tuple(data))
    return value, value.cell_to_world(20, 20)


@pytest.mark.parametrize('origin', [(0.0, 0.0, 0.0), (3.0, -2.0, math.pi / 3)])
def test_lidar_blind_spot_inside_current_footprint_does_not_strand_frontiers(origin):
    value, robot = blind_spot_map(origin=origin)
    original = value.data
    context = planning_context(value, *robot, robot_radius=0.22)
    assert context.diagnostics['reason'] == 'ready'
    assert context.diagnostics['start_occupancy'] == -1
    assert context.diagnostics['cleared_cells'] > 0
    assert context.diagnostics['reachable_cells'] > 1000
    assert context.diagnostics['frontier_cells'] > 0
    goals = find_frontiers(value, *robot, robot_radius=0.22, context=context)
    assert goals
    assert value.data is original  # The SLAM input remains unchanged.
    for goal in goals:
        x, y = value.world_to_cell(goal.x, goal.y)
        assert original[y * value.width + x] == 0


def test_lidar_blind_spot_also_allows_known_room_camera_coverage():
    value, robot = blind_spot_map(frontier=False)
    assert find_frontiers(value, *robot) == []
    goal = find_coverage_goal(value, *robot, robot_radius=0.22)
    assert goal is not None
    assert math.hypot(goal.x - robot[0], goal.y - robot[1]) >= 0.35


def test_footprint_clear_uses_actual_pose_and_entire_cell_not_cell_center_distance():
    value = grid(['??????????'] * 10, resolution=0.1)
    robot = (0.401, 0.499)
    context = planning_context(value, *robot, robot_radius=0.22)
    changed = [i for i, (before, after) in enumerate(zip(value.data, context.grid.data))
               if before != after]
    assert changed
    for index in changed:
        x, y = index % value.width, index // value.width
        assert value.data[index] == -1 and context.grid.data[index] == 0
        assert all(math.hypot(cx * 0.1 - robot[0], cy * 0.1 - robot[1]) <= 0.22 + 1e-9
                   for cx in (x, x + 1) for cy in (y, y + 1))
    assert context.reachable == {}
    assert context.diagnostics['reason'] == 'no_known_free_connection'


@pytest.mark.parametrize('occupancy,reason', [(100, 'start_occupied'), (40, 'start_uncertain')])
def test_known_nonfree_start_is_never_cleared(occupancy, reason):
    value, robot = blind_spot_map()
    data = list(value.data)
    data[20 * value.width + 20] = occupancy
    value = GridMap(value.width, value.height, value.resolution, 0.0, 0.0, 0.0, tuple(data))
    diagnostics = planning_diagnostics(value, *robot)
    assert diagnostics['reason'] == reason
    assert diagnostics['cleared_cells'] == diagnostics['reachable_cells'] == 0
    assert find_frontiers(value, *robot) == []
    assert find_coverage_goal(value, *robot) is None


@pytest.mark.parametrize('occupancy,reason', [(100, 'footprint_occupied'), (40, 'footprint_uncertain')])
def test_obstacle_or_uncertain_cell_inside_footprint_prevents_blind_spot_repair(occupancy, reason):
    value, robot = blind_spot_map()
    data = list(value.data)
    data[20 * value.width + 23] = occupancy
    value = GridMap(value.width, value.height, value.resolution, 0.0, 0.0, 0.0, tuple(data))
    context = planning_context(value, *robot)
    assert context.diagnostics['reason'] == reason
    assert context.diagnostics['cleared_cells'] == 0
    assert context.grid is value
    assert context.reachable == {}


def test_blind_spot_repair_never_bridges_unknown_beyond_current_footprint():
    value = grid(['...............???????????????...............'] * 40, resolution=0.05)
    robot = value.cell_to_world(22, 20)
    context = planning_context(value, *robot, robot_radius=0.22)
    assert context.diagnostics['cleared_cells'] > 0
    assert context.diagnostics['reason'] == 'no_known_free_connection'
    assert context.reachable == {}
    assert find_frontiers(value, *robot, context=context) == []
    assert find_coverage_goal(value, *robot, context=context) is None


def test_square_cell_clearance_does_not_reject_a_nonintersecting_start():
    value, robot = blind_spot_map()
    data = list(value.data)
    # Cell center is 0.25 m away, but its nearest edge is 0.225 m away.
    data[20 * value.width + 25] = 100
    value = GridMap(value.width, value.height, value.resolution, 0.0, 0.0, 0.0, tuple(data))
    context = planning_context(value, *robot, robot_radius=0.22)
    assert context.diagnostics['reason'] == 'ready'
    assert context.diagnostics['nearest_obstacle_center_distance_m'] == 0.25
    assert context.diagnostics['obstacle_surface_clearance_at_start_cell_m'] == 0.225
    assert context.diagnostics['required_obstacle_surface_distance_m'] == 0.22
    assert context.reachable
    # Touching the occupied square must remain blocked.
    safe = inflated_free(value, robot_radius=0.225)
    cx, cy = value.world_to_cell(*robot)
    assert not safe[cy * value.width + cx]


def test_square_cell_inflation_checks_diagonal_edges_and_preserves_obstacles():
    value = grid(['.......'] * 7, resolution=0.1)
    data = list(value.data)
    data[3 * 7 + 3] = 100
    value = GridMap(7, 7, .1, 0., 0., 0., tuple(data))
    safe = inflated_free(value, robot_radius=.1)
    assert not safe[3 * 7 + 3]
    assert not safe[4 * 7 + 4]  # square corner is sqrt(2) * 0.05 m away
    assert safe[3 * 7 + 5]  # nearest square edge is 0.15 m away


def test_coarse_unknown_start_and_outside_pose_explain_missing_goals():
    value = grid(['.?.', '...', '...'], resolution=1.0)
    assert planning_diagnostics(value, 1.5, 0.5)['reason'] == 'start_unknown_outside_footprint'
    assert planning_diagnostics(value, -0.1, 0.5)['reason'] == 'start_outside_map'


def test_long_frontier_keeps_viewpoints_along_the_boundary():
    value = grid(['.' * 35 + '?' * 15] * 60, resolution=.1)
    robot = value.cell_to_world(12, 30)
    goals = find_frontiers(value, *robot, min_goal_distance=1.)
    assert len(goals) >= 3
    assert max(g.y for g in goals) - min(g.y for g in goals) > 2.
    safe = inflated_free(value, .22)
    for goal in goals:
        cx, cy = value.world_to_cell(goal.x, goal.y)
        assert safe[cy*value.width+cx]
        assert math.hypot(goal.x-robot[0], goal.y-robot[1]) >= 1.


def test_marker_approach_faces_wall_and_never_crosses_it():
    from tb4_mission.frontier import find_marker_approach
    value = grid(['...............#...............'] * 30, resolution=.1)
    robot = value.cell_to_world(3, 15)
    marker = value.cell_to_world(15, 15)
    goal = find_marker_approach(value, *robot, *marker)
    assert goal is not None
    assert goal.x < 1.5
    assert .9 <= math.hypot(goal.x-marker[0], goal.y-marker[1]) <= 1.5
    assert goal.yaw == pytest.approx(math.atan2(marker[1]-goal.y, marker[0]-goal.x))
    assert find_marker_approach(value, *robot, 2.95, marker[1]) is None
    assert find_marker_approach(value, *robot, *marker, blacklist=[(1.,1.5,10.)]) is None


def test_oblique_sighting_gets_a_frontal_goal_on_the_visible_side():
    from tb4_mission.frontier import find_marker_approach

    value = grid(['....................#...................'] * 40, resolution=.1)
    marker = (2., 2.05)
    goal = find_marker_approach(value, .75, .55, *marker, surface_normal=(-1., 0.))
    assert goal is not None
    assert .9 <= math.dist((goal.x, goal.y), marker) <= 1.5
    assert abs(goal.yaw) <= math.radians(20)
    assert find_marker_approach(value, 3.45, 2.05, *marker, surface_normal=(-1., 0.)) is None

    # When the robot already occupies the frontal pose, Nav2 can just align yaw.
    aligned = find_marker_approach(value, .85, 2.05, *marker, surface_normal=(-1., 0.))
    assert (aligned.x, aligned.y, aligned.yaw) == pytest.approx((.85, 2.05, 0.))
