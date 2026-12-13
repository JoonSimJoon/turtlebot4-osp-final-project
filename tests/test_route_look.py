import math
from types import SimpleNamespace

import numpy as np

from tb4_mission.box_inspection import Box, BoxInspection
from tb4_mission.frontier import GridMap
from tb4_mission.route_look import plan_with_look
from tb4_mission.surface_navigation import SurfacePath


def fixture():
    grid = GridMap(140, 140, .05, -3.5, -3.5, 0., np.zeros(140*140, dtype=np.int8))
    box = Box(np.array([[-.3, -.3], [.3, -.3], [.3, .3], [-.3, .3]]), require_four_faces=True)
    box.faces[0] = 'viewed'
    box.observed_from.append((0., -1.3))
    inspection = BoxInspection(box, (-.49, .49), (.08, 0., 0.), .22)
    inspection.view = inspection._view_at(None, (2,), np.array([0., .3]), np.array([0., 1.3]))
    inspection.plan = [inspection.view]
    path = SurfacePath(tuple((-1.3, k*.025, math.pi/2) for k in range(-56, 57)), 'box')
    inspection.checked_entry_routes = lambda *_: [path]
    return grid, inspection, path


def test_look_only_splits_checked_route_and_resumes_without_face_credit():
    grid, run, path = fixture()
    prefix, suffix = plan_with_look(run, grid, path.poses[0], [], 60.)
    assert prefix.poses[:-1]+suffix.poses == path.poses
    assert prefix.poses[-1][:2] == suffix.poses[0][:2]
    assert abs(run.view.yaw) < .06
    assert run.view.look_sec > 4.
    goal = run.dispatch_view()
    run.navigation_result(True)
    assert run.phase == 'observing'
    for t in (1., 1.3, 1.6, 1.7):
        run.observe(grid, (goal.x, goal.y, goal.yaw), None, True, t, t)
        run.record_frame(grid, run.view.camera_xy, goal.yaw, t)
    assert run.phase == 'entry'
    assert run.box.faces == ['viewed', 'pending', 'pending', 'pending']
    assert plan_with_look(run, grid, path.poses[0], [], 100.) == [path]


def test_insufficient_time_occluded_or_already_seen_bearings_do_not_add_stops():
    grid, run, path = fixture()
    assert plan_with_look(run, grid, path.poses[0], [], 26.) == [path]
    run.live_points = np.array([[-.75, y] for y in np.arange(-2., 2., .02)])
    assert plan_with_look(run, grid, path.poses[0], [], 60.) == [path]
    run.live_points = np.empty((0, 2))
    run.box.observed_from.append((-1., 0.))
    assert plan_with_look(run, grid, path.poses[0], [], 60.) == [path]


def test_blocked_rotation_times_out_and_does_not_retry_optional_view():
    grid, run, path = fixture()
    plan_with_look(run, grid, path.poses[0], [], 60.)
    run.dispatch_view()
    run.navigation_result(True)
    obs = SimpleNamespace(rotation_clear=False)
    for t in (1., 5.):
        assert run.observe(grid, (*run.view.xy, math.pi), obs, True, t, t) == 0.
    assert run.phase == 'entry' and run.box.look_attempted
    assert not run.interrupted_view


def test_visible_paper_can_trigger_a_look_but_not_verify_a_partially_hidden_face():
    from dataclasses import replace

    grid, run, path = fixture()
    plan_with_look(run, grid, path.poses[0], [], 60.)
    assert run.view.look_sec is not None
    # Halfway to one edge of the face, outside the printable centre strip.
    edge = run.box.vertices[run.view.sides[0]]
    run.live_points = np.array([.5*(run.view.camera_xy+edge)])
    assert run.view_visible(grid, run.view)
    assert not run.view_visible(grid, replace(run.view, look_sec=None))
