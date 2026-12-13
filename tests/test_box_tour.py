import itertools
import math

import numpy as np

from tb4_mission.box_inspection import Box, BoxInspection
from tb4_mission.box_tour import best_order, plan_tour
from tb4_mission.frontier import GridMap


def test_global_order_matches_all_32_tours_and_can_leave_nearest_box_until_last():
    options = [[(1, 3), (3, 1), (2, 4), (4, 2)], [(5, 7), (7, 5), (6, 8), (8, 6)]]
    rng = np.random.default_rng(23)
    costs = rng.uniform(1., 10., (9, 9))
    costs[0, 1] = .05
    costs[0, 5] = .1
    costs[5, 7] = costs[7, 2] = costs[2, 4] = .1
    candidates = []
    for order in itertools.permutations(range(2)):
        for indices in itertools.product(range(4), repeat=2):
            choices = tuple(zip(order, indices))
            nodes = [0, *(v for i, j in choices for v in options[i][j])]
            candidates.append((sum(costs[a, b] for a, b in zip(nodes, nodes[1:])), choices))
    assert len(candidates) == 32
    assert best_order(options, lambda a, b: costs[a, b]) == min(candidates)
    assert min(candidates)[1] == ((1, 0), (0, 2))


def make_scene():
    grid = GridMap(200, 160, .05, -2., -2., 0., np.zeros(200*160, dtype=np.int8))
    runs = []
    for xy, angle in [((1., 2.), .38), ((5., 2.), -.57)]:
        c, s = math.cos(angle), math.sin(angle)
        v = np.array([[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25]])
        box = Box(v @ np.array([[c,s], [-s,c]]) + xy, require_four_faces=True)
        runs.append(BoxInspection(box, (-.49, .49), (.08, 0., 0.), .22))
    return grid, (-1., 0., 0.), runs, [i.box.vertices for i in runs]


def test_rotated_boxes_have_two_diagonals_and_all_faces_stay_pending_until_observed():
    grid, pose, runs, polygons = make_scene()
    runs[0].box.marker_ids.add(10)
    plan, info = plan_tour(grid, pose, runs, polygons)
    assert info['combinations'] == 32
    assert len(plan) == 2
    for i, views in plan:
        assert (views[0].corner-views[1].corner) % 4 == 2
        assert set(views[0].sides + views[1].sides) == set(range(4))
        assert runs[i].box.faces == ['pending']*4
    i, views = plan[0]
    runs[i].suggested_views = views
    assert len(runs[i].checked_entry_routes(grid, pose, polygons)) == 2
    assert runs[i].view is views[0]
    for side in views[0].sides:
        runs[i].box.faces[side] = 'viewed'
    assert len(runs[i].checked_entry_routes(grid, pose, polygons)) == 1
    assert runs[i].view is views[1]


def test_new_leg_blocks_a_suggested_view_and_forces_safe_replanning():
    grid, pose, runs, polygons = make_scene()
    plan, _ = plan_tour(grid, pose, runs, polygons)
    i, views = plan[0]
    run = runs[i]
    run.suggested_views = views
    run.live_points = run.route_points = np.array([views[0].xy])
    assert run.checked_entry_routes(grid, pose, polygons)
    assert math.dist(run.view.xy, views[0].xy) > .31
    assert run.box.faces == ['pending']*4


def test_disconnected_box_is_left_for_local_retry():
    grid, pose, runs, polygons = make_scene()
    grid.data.reshape(grid.height, grid.width)[:,100] = -1
    plan, info = plan_tour(grid, pose, runs, polygons)
    assert [i for i, _ in plan] == [0]
    assert info['local_only'] == [1]


def test_virtual_marker_needs_vertical_room_front_incidence_and_clear_view():
    from tb4_mission.marker_view import face_quality

    grid, _, runs, _ = make_scene()
    inspection = runs[0]
    mid, normal = inspection.box.face(0)
    tangent = np.array([-normal[1], normal[0]])
    for delta, expected in [(normal, 1.), (-normal, 0.), (2*normal, 0.),
                            (.2*normal+tangent, 0.)]:
        view = inspection._view_at(None, (0,), mid, mid+delta)
        assert face_quality(inspection, view, 0, .4) == expected
        assert face_quality(inspection, view, 0, .05) == 0.
    view = inspection._view_at(None, (0,), mid, mid+normal)
    assert inspection.view_visible(grid, view)
    inspection.live_points = np.array([mid+.5*normal])
    assert not inspection.view_visible(grid, view)


def test_marker_cost_improves_expected_framing_without_marking_faces_seen():
    from tb4_mission.marker_view import face_quality

    grid, pose, runs, polygons = make_scene()
    runs[0].box.marker_ids.add(23)
    baseline, _ = plan_tour(grid, pose, runs, polygons)
    plan, info = plan_tour(grid, pose, runs, polygons, vertical_slope=.4)

    def quality(path):
        return np.mean([face_quality(runs[i], v, s, .4)
                        for i, views in path for v in views for s in v.sides])

    assert len(plan) == 2
    assert quality(plan) > quality(baseline)
    assert info['estimated_face_quality'] == round(quality(plan), 3)
    assert info['cost_sec'] > info['estimated_motion_sec']
    for i, views in plan:
        assert sorted(s for v in views for s in v.sides) == list(range(4))
        assert all(runs[i].view_visible(grid, v) for v in views)
        assert runs[i].box.faces == ['pending']*4


def test_penalty_alone_changes_the_tour_with_identical_candidates():
    from tb4_mission.marker_view import MISS_COST_SEC, STOP_COST_SEC

    grid, pose, runs, polygons = make_scene()
    _, fast = plan_tour(grid, pose, runs, polygons, vertical_slope=.4, miss_cost_sec=0.)
    _, clear = plan_tour(grid, pose, runs, polygons, vertical_slope=.4)
    assert fast['combinations'] == clear['combinations']
    assert fast['stops'] == clear['stops'] == 4
    assert fast['estimated_motion_sec'] < clear['estimated_motion_sec']
    assert fast['estimated_face_quality'] < clear['estimated_face_quality']
    assert fast['cost_sec'] == fast['estimated_motion_sec'] + fast['stops']*STOP_COST_SEC
    # Switching the penalty on changes which of the two routes wins.
    assert clear['cost_sec'] < fast['cost_sec'] + 8*MISS_COST_SEC*(1-fast['estimated_face_quality'])


def test_single_representative_keeps_a_smaller_search_space_with_the_same_face_constraints():
    grid, pose, runs, polygons = make_scene()
    plan, single = plan_tour(grid, pose, runs, polygons, vertical_slope=.4, keep_near=False)
    _, paired = plan_tour(grid, pose, runs, polygons, vertical_slope=.4, keep_near=True)
    assert len(plan) == 2
    assert all(sorted(s for v in views for s in v.sides) == list(range(4)) for _, views in plan)
    assert single['combinations'] < paired['combinations']
    assert paired['cost_sec'] <= single['cost_sec']


def test_slam_tour_accounts_for_bends_heading_and_disconnected_space():
    from tb4_mission.slam_tour import motion_matrix, ramp_seconds

    grid, *_ = make_scene()
    poses = [(-1., 0., 0.), (1., 0., 0.)]
    cells = [grid.world_to_cell(*p[:2])[::-1] for p in poses]
    free = np.ones((grid.height, grid.width), dtype=bool)
    space = np.ones_like(free, float)
    direct = motion_matrix(grid, free, space, poses, cells)
    assert math.isclose(direct[0, 1], ramp_seconds(2., 0))
    assert math.isclose(direct[1, 0], direct[0, 1]+2*ramp_seconds(math.pi, 2))
    free[:60, 40] = False
    detour = motion_matrix(grid, free, space, poses, cells)
    assert direct[0, 1] < detour[0, 1] < math.inf
    free[:, 40] = False
    assert math.isinf(motion_matrix(grid, free, space, poses, cells)[0, 1])


def test_slam_tour_rechecks_first_pose_on_new_scan_and_preserves_coverage():
    grid, pose, runs, polygons = make_scene()
    for run in runs:
        run.box.marker_ids.add(1)
    plan, info = plan_tour(grid, pose, runs, polygons, vertical_slope=.4, slam_tour=True)
    assert info['model'] == 'slam_tour'
    assert len(plan) == 2 and info['poses'] <= 32
    for i, views in plan:
        assert sorted(s for v in views for s in v.sides) == list(range(4))
        assert runs[i].box.faces == ['pending']*4
    i, views = plan[0]
    run = runs[i]
    run.suggested_views = views
    run.live_points = run.route_points = np.array([views[0].xy])
    assert run.checked_entry_routes(grid, pose, polygons)
    assert math.dist(run.view.xy, views[0].xy) > .31


def test_slam_tour_does_not_cross_diagonally_between_two_unknown_cells():
    from tb4_mission.slam_tour import motion_matrix

    grid, *_ = make_scene()
    safe = np.zeros((grid.height, grid.width), dtype=bool)
    safe[12, 12] = safe[13, 13] = True
    poses = [(*grid.cell_to_world(i, i), 0.) for i in (12, 13)]
    matrix = motion_matrix(grid, safe, safe.astype(float), poses, [(12, 12), (13, 13)])
    assert math.isinf(matrix[0, 1])
