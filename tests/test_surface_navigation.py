import math

import pytest

from tb4_mission.frontier import FrontierGoal, GridMap, planning_context
from tb4_mission.surface_navigation import SurfaceNavigation, surface_path_clear
from tb4_mission.visual_coverage import VisualCoverage


def test_frontier_score_prefers_new_surface_facing_goal_then_returns_to_baseline():
    width, height = 80, 70
    data = [0]*(width*height)
    for row in range(22, 45):
        data[row*width+34] = 100
    grid = GridMap(width, height, .1, 0., 0., 0., tuple(data))
    surface = SurfaceNavigation()
    out_of_view = FrontierGoal(2., 5., 0., 1.5, 4, .28)
    wall_view = FrontierGoal(2., 3.3, math.pi/2, 1.5, 4, .27)
    options = dict(baseline=lambda g: .057 if g == out_of_view else .051,
                   linear=.2, angular=.6, failures=[], failure_radius=.65)
    goal, new_faces = surface.select(grid, [out_of_view, wall_view], .5, 3.3, 0., **options)
    assert (goal.x, goal.y) == (wall_view.x, wall_view.y)
    assert abs(goal.yaw) <= math.radians(30) and new_faces > 0

    for heading in range(0, 360, 30):
        for viewpoint in (out_of_view, wall_view):
            surface.observe(grid, viewpoint.x, viewpoint.y, math.radians(heading))
    assert surface.select(grid, [out_of_view, wall_view], .5, 3.3, 0., **options) == (out_of_view, 0)


def test_surface_observation_stops_at_occlusion_and_uses_1_8m_cutoff():
    data = [0]*1600
    data[20*40+28] = 100
    grid = GridMap(40, 40, .1, 0., 0., 0., tuple(data))
    surface = SurfaceNavigation()
    assert surface._ray_face(grid, 1.4, 2.05, 0.) is not None
    assert surface._ray_face(grid, .5, 2.05, 0.) is None
    data[20*40+22] = -1
    occluded = GridMap(40, 40, .1, 0., 0., 0., tuple(data))
    assert surface._ray_face(occluded, 1.4, 2.05, 0.) is None


def corridor(rows=(19, 40), obstacle=None):
    width, height = 80, 60
    cells = tuple(100 if i//width in rows or (i%width, i//width) == obstacle else 0
                  for i in range(width*height))
    return GridMap(width, height, .1, 0., 0., 0., cells)


def test_wave_makes_forward_progress_swings_both_ways_and_rejoins_goal():
    planner = SurfaceNavigation()
    grid = corridor()
    goal = FrontierGoal(6., 3., 0., 4.5, 8, 1.)
    path = planner.wave_path(grid, 1.5, 3., 0., goal, robot_radius=.22, exclusions=[])
    assert path.cycles == 3 and path.extra_patches > 0
    assert path.poses[0] == pytest.approx((1.5, 3., 0.))
    assert path.poses[-1] == pytest.approx((6., 3., 0.))
    assert all(a[0] < b[0] for a, b in zip(path.poses, path.poses[1:]))
    for start in (1.5, 3., 4.5):
        lateral = [y for x, y, _ in path.poses if start <= x <= start+1.5]
        assert min(lateral) < 2.93 and max(lateral) > 3.07
    assert min(yaw for _, _, yaw in path.poses) < -.25 < .25 < max(yaw for _, _, yaw in path.poses)
    assert surface_path_clear(grid, path.poses, .22)
    assert not surface_path_clear(corridor(obstacle=(33, 30)), path.poses, .22)


def test_wave_rejects_blocked_narrow_and_unproductive_routes():
    planner = SurfaceNavigation()
    goal = FrontierGoal(3.3, 3., 0., 1.8, 8, 1.)
    wide = planner.wave_path(corridor(), 1.5, 3., 0., goal, robot_radius=.22, exclusions=[])
    narrow = planner.wave_path(corridor((25, 34)), 1.5, 3., 0., goal, robot_radius=.22, exclusions=[])
    assert narrow is not None
    assert max(abs(y-3.) for _, y, _ in narrow.poses) < max(abs(y-3.) for _, y, _ in wide.poses)
    for grid in (corridor((27, 32)), corridor((0, 59)), corridor(obstacle=(24, 30))):
        assert planner.wave_path(grid, 1.5, 3., 0., goal, robot_radius=.22, exclusions=[]) is None


def test_surface_routes_scan_a_long_wall_then_prioritize_unmapped_interior():
    width, height = 90, 70
    legs = {(27, 23), (32, 24), (40, 21), (46, 25)}
    cells = tuple(100 if row == 48 or (col, row) in legs else -1 if row < 14 and col > 35 else 0
                  for row in range(height) for col in range(width))
    grid = GridMap(width, height, .1, 0., 0., 0., cells)
    x, y, yaw = 7., 3.9, math.pi
    context = planning_context(grid, x, y)
    goal = FrontierGoal(5.5, 2., 0., 2.5, 4, 1.)
    planner = SurfaceNavigation()
    options = dict(robot_radius=.22, exclusions=[], linear=.2, angular=.6,
                   sensor_range=3., failures=[], failure_radius=.65)

    wall = planner.select_route(context, [goal], x, y, yaw, **options)
    assert wall.path.kind == 'wall' and wall.wall_length > .3
    assert wall.path.cycles >= 1 and wall.path.wavelength <= 1.6
    assert wall.goal.y == pytest.approx(3.95, abs=.05)
    assert all(a[0] > b[0] for a, b in zip(wall.path.poses, wall.path.poses[1:]))
    assert all(wall.path.wall.project(px, py)[1] > 0. for px, py, _ in wall.path.poses)
    assert any(math.radians(20) < heading < math.radians(150) for _, _, heading in wall.path.poses)
    assert surface_path_clear(grid, wall.path.poses, .22)

    # The bottom-facing side of this wall has already passed the camera.
    planner.observed.update((patch, round(4.8/.25), 0, -1) for patch in range(40))
    interior = planner.select_route(context, [goal], x, y, yaw, **options)
    assert interior.path.kind == 'frontier' and interior.wall_length == 0.
    assert interior.map_area > wall.map_area


def test_right_hand_wall_routes_continue_around_an_inside_corner():
    width, height = 90, 80
    cells = tuple(100 if (row == 20 and 5 <= col <= 70) or (col == 70 and 20 <= row <= 72) else 0
                  for row in range(height) for col in range(width))
    grid = GridMap(width, height, .1, 0., 0., 0., cells)
    x, y, yaw = 3.6, 2.95, 0.
    planner = SurfaceNavigation()
    options = dict(robot_radius=.22, exclusions=[], linear=.2, angular=.6,
                   sensor_range=3., failures=[], failure_radius=.65)
    directions = []
    for _ in range(5):
        route = planner.select_route(planning_context(grid, x, y), [], x, y, yaw, **options)
        if route is None:
            break
        wall = route.path.wall
        directions.append((wall.ux, wall.uy))
        assert surface_path_clear(grid, route.path.poses, .22)
        for pose in route.path.poses:
            planner.observe(grid, *pose)
        x, y, yaw = route.path.poses[-1]
    assert directions[0] == pytest.approx((1., 0.))
    assert directions[-1] == pytest.approx((0., 1.))


def test_lidar_gain_does_not_count_unknown_cells_behind_a_wall():
    width, height = 60, 40
    cells = tuple(100 if i%width == 20 else -1 if i%width > 20 else 0
                  for i in range(width*height))
    grid = GridMap(width, height, .1, 0., 0., 0., cells)
    planner = SurfaceNavigation()
    assert planner._visible_unknown(grid, 1.35, 2.05, 3., 2) == set()


def test_visual_coverage_counts_only_exposed_faces_from_real_camera_poses():
    grid = corridor()
    coverage = VisualCoverage()
    faces = coverage.surface_patches(grid)
    assert faces and not coverage.observed
    view = ((3., 3., .4), (0., 1., 0.))
    rotation = (0., 0., 0., 1.)
    coverage.record_frame(grid, *view, (0., 0., 0.), rotation)
    original = set(coverage.observed)
    first_seen = set(coverage.seen)
    assert original and original <= faces
    assert all(ny == -1 for _, _, _, ny in original)

    coverage.record_frame(grid, *view, (.5, 0., 0.), rotation)
    assert coverage.reprojections == 1
    assert coverage.observed == {(x+2, y, nx, ny) for x, y, nx, ny in original}
    assert coverage.seen == {(x+2, y, nx, ny) for x, y, nx, ny in first_seen}


def test_camera_coverage_keeps_partial_observations_separate_and_respects_occlusion():
    grid = GridMap(70, 60, .1, 0., 0., 0.,
                   tuple(100 if col in (45, 55) else 0 for _ in range(60) for col in range(70)))
    coverage = VisualCoverage()
    front, behind = (18, 12, -1, 0), (22, 12, -1, 0)
    coverage.observe(grid, 2.05, 3.05, 0.)
    states = coverage.patch_states(grid)
    assert front in states['partial']
    assert not states['observed']
    assert behind in states['unseen']

    coverage.observe(grid, 3.05, 3.05, 0.)
    states = coverage.patch_states(grid)
    assert front in states['observed']
    assert front not in states['partial']
    assert behind in states['unseen']
    assert set.union(*states.values()) == coverage.surface_patches(grid)
    assert sum(map(len, states.values())) == len(coverage.surface_patches(grid))


def test_visual_coverage_can_visit_unseen_walls_without_frontiers():
    grid = corridor()
    origin = (1.5, 3., 0.)
    context = planning_context(grid, *origin[:2])
    coverage = VisualCoverage()
    options = dict(exclusions=[], robot_radius=.22, linear=.2, angular=.6, failures=[], failure_radius=.65)
    goal, gain = coverage.find_viewpoint(context, *origin, **options)
    assert goal is not None and gain > 0
    assert abs(math.sin(goal.yaw)) > .8
    coverage.observed.update(coverage.surface_patches(grid))
    assert coverage.find_viewpoint(context, *origin, **options) == (None, 0)


def test_visual_coverage_initial_forward_step_stays_in_known_free_space():
    width, height = 80, 60
    cells = tuple(-1 if i%width >= 34 else 0 for i in range(width*height))
    grid = GridMap(width, height, .1, 0., 0., 0., cells)
    coverage = VisualCoverage()
    coverage.search_heading = 0.
    context = planning_context(grid, 2., 3.)
    goal = coverage.forward_viewpoint(context, 2., 3., 0., exclusions=[], robot_radius=.22)
    assert goal.x == pytest.approx(3.04, abs=.08)
    assert (goal.y, goal.yaw) == pytest.approx((3., 0.))
    assert surface_path_clear(grid, [(goal.x, goal.y, goal.yaw)], .22)
    assert coverage.forward_viewpoint(context, goal.x, 3., 0., exclusions=[], robot_radius=.22) is None


def test_visual_coverage_uses_calibrated_horizontal_fov_for_recording():
    from types import SimpleNamespace

    coverage = VisualCoverage()
    grid = corridor()
    position = (3., 3., .95)
    coverage.observe(grid, *position)
    original = set(coverage.observed)
    coverage.set_camera_info(SimpleNamespace(width=250, height=250,
        k=[201., 0., 123., 0., 201., 125., 0., 0., 1.], d=[], distortion_model='plumb_bob'))
    coverage.observe(grid, *position)
    assert min(coverage.camera_angles) < -.45 and max(coverage.camera_angles) > .45
    assert original < coverage.observed


def test_right_corner_view_waits_until_the_recess_is_visible():
    from types import SimpleNamespace

    width, height = 80, 60
    grid = GridMap(width, height, .1, 0., 0., 0.,
                   tuple(100 if row <= 18 or (24 <= col < 32 and row <= 23) else 0
                         for row in range(height) for col in range(width)))
    coverage = VisualCoverage()
    coverage.set_camera_info(SimpleNamespace(width=1280, height=720,
        k=[806., 0., 639.5, 0., 806., 359.5, 0., 0., 1.], d=[], distortion_model='plumb_bob'))
    options = dict(robot_radius=.22, speed=.12, rate=.30, time_budget=60.)
    assert coverage.right_corner_view(grid, 2.60, 3.22, 0., **options) is None
    assert coverage.right_corner_view(grid, 3.30, 3.22, 0., **dict(options, time_budget=12.)) is None
    plan = coverage.right_corner_view(grid, 3.30, 3.22, 0., **options)
    assert plan.lead == pytest.approx(.6)
    assert plan.angle > math.pi/2 and len(plan.patches) >= 2
    assert all((nx, ny) == (1, 0) for _, _, nx, ny in plan.patches)
    def at_mouth(current):
        return coverage.aim_at_recess(current, 3.30+plan.lead, 3.22, 0., plan.angle, plan.patches, .30, 40.)
    assert at_mouth(grid).patches == plan.patches
    # A changed return corridor must not disqualify a stationary exposure.
    from tb4_mission.visual_coverage import return_arc_poses
    arc = return_arc_poses(3.30+plan.lead, 3.22, -plan.angle, plan.angle, .10/.30)
    col, row = grid.world_to_cell(*arc[-1][:2])
    data = list(grid.data)
    data[row*width+col] = 100
    blocked = GridMap(width, height, .1, 0., 0., 0., tuple(data))
    assert not surface_path_clear(blocked, arc, .22)
    assert surface_path_clear(blocked, arc[:1], .22)
    assert at_mouth(blocked)
    # A single remaining planned patch can be photographed after re-aiming.
    last = frozenset([min(plan.patches)])
    aim = coverage.aim_at_recess(grid, 3.30+plan.lead, 3.22, 0., math.pi/2, last, .30, 40.)
    assert aim and aim.patches == last
    assert coverage.aim_at_recess(grid, 3.30+plan.lead, 3.22, 0., plan.angle, {(0, 0, 1, 0)}, .30, 40.) is None
    coverage.observed.update(coverage.surface_patches(grid))
    assert coverage.right_corner_view(grid, 3.55, 3.22, 0., **options) is None


def test_side_survey_aims_across_the_corridor_and_requires_an_actual_frame_for_credit():
    from types import SimpleNamespace

    coverage = VisualCoverage()
    grid = corridor()
    pose = (3., 3., 0.)
    assert coverage.side_view_angle(grid, pose) is None
    coverage.set_camera_info(SimpleNamespace(width=640, height=480,
        k=[495., 0., 320., 0., 495., 240., 0., 0., 1.], d=[], distortion_model='plumb_bob'))
    angle = coverage.side_view_angle(grid, pose)
    assert angle is not None and not coverage.observed
    assert coverage.side_view_angle(grid, pose, minimum_deg=85) == max(angle, math.radians(85))
    assert coverage.side_view_angle(grid, pose, minimum_deg=105) == math.radians(105)
    coverage.observe(grid, pose[0], pose[1], -angle)
    assert coverage.observed
    coverage.observed.update(coverage.surface_patches(grid))
    assert coverage.side_view_angle(grid, pose) is None
    assert coverage.side_view_angle(grid, pose, minimum_deg=85) is None
