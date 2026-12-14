import math

import numpy as np
import pytest

from tb4_mission.box_inspection import BoxInspection, find_boxes, match_box_markers
from tb4_mission.frontier import GridMap


def course():
    data = np.zeros((120, 150), dtype=np.int8)
    data[12:15, 8:135] = 100  # Long boundary including an attached projection.
    data[14:24, 22:35] = 100
    data[17:25, 45:53] = 100  # Separate but within the exclusion distance.
    data[45:54, 50:61] = data[75:86, 40:51] = 100
    g = GridMap(150, 120, .05, -1., -1., .4, data.ravel())
    corners = [dict(zip(('x','y'),g.cell_to_world(x,y)),box_candidate=True)
               for x,y in [(23,23),(46,24),(50,45),(60,53),(40,75)]]
    return g, corners


def test_wall_filter_and_marker_association():
    grid, corners = course()
    boxes = find_boxes(grid, corners, .55)
    assert len(boxes) == 2
    assert [c['inspection_filter'] for c in corners[:2]] == ['near_wall']*2
    assert boxes[0].corner_indices == {2, 3}
    match_box_markers(boxes, {42: grid.cell_to_world(24,23)})
    assert not boxes[0].marker_ids
    match_box_markers(boxes, {3: boxes[0].face(0)[0]})
    assert boxes[0].marker_ids == {3} and boxes[0].faces == ['skipped_marker']*4
    assert boxes[1].faces == ['pending']*4


def add_perimeter_by_first_box(grid):
    cells = grid.data.reshape(grid.height, grid.width)
    cells[30:66, 72] = 100
    cells[30:66, 73:] = -1


def test_map_box_near_joined_legs_is_excluded_but_single_leg_does_not_hide_box():
    grid, corners = course()
    add_perimeter_by_first_box(grid)
    cells = grid.data.reshape(grid.height, grid.width)
    # The link between these legs runs just outside the candidate's right face.
    cells[43, 66] = 100
    assert len(find_boxes(grid, corners, .55)) == 2
    cells[53, 66] = 100
    assert len(find_boxes(grid, corners, .55, leg_gap=.40)) == 2
    remaining = find_boxes(grid, corners, .55, leg_gap=.55)
    assert [b.corner_indices for b in remaining] == [{4}]
    assert corners[2]['inspection_filter'] == corners[3]['inspection_filter'] == 'near_mapped_leg_wall'
    assert cells[43, 66] == cells[53, 66] == 100


def test_observed_wall_uses_two_independent_scans_in_the_map_frame():
    from tb4_mission.box_boundary import LegWallEvidence
    from tb4_mission.right_wall import _segment
    grid, corners = course()
    add_perimeter_by_first_box(grid)
    box = find_boxes(grid, corners, .55)[0]
    mid, normal = max((box.face(i) for i in range(4)), key=lambda face: grid.world_to_cell(*face[0])[0])
    xy = mid+.3*normal
    wall = LegWallEvidence()
    edge = _segment(np.array([.5, 0.]), np.array([.6, 0.]))
    pose = (xy[0], xy[1]-.5, math.pi/2)
    wall.record([edge], pose, 1_000_000_000)
    wall.record([edge], pose, 1_000_000_000)
    assert len(wall.points()) == 0
    wall.record([edge], pose, 1_300_000_000)
    remaining = find_boxes(grid, corners, .55, observed_leg_wall=wall.points())
    assert [b.corner_indices for b in remaining] == [{4}]
    assert corners[2]['inspection_filter'] == 'near_observed_leg_wall'


def test_central_box_survives_live_and_mapped_links_even_beside_a_long_interior_object():
    grid, corners = course()
    add_perimeter_by_first_box(grid)
    cells = grid.data.reshape(grid.height, grid.width)
    cells[[43, 53], 66] = 100  # Wall-side legs by the first box.
    cells[[75, 85], 34] = 100  # Identical spacing in the interior.
    cells[61:102, 24] = 100   # Long interior surface with an enclosed unknown pocket.
    cells[70:80, 21:24] = -1
    observed = [grid.cell_to_world(34, 80), grid.cell_to_world(66, 48)]
    for evidence in ((), observed):
        remaining = find_boxes(grid, corners, .55, observed_leg_wall=evidence)
        assert [b.corner_indices for b in remaining] == [{4}]
        assert corners[4]['inspection_filter'] == 'isolated_box'


def inspection(reverse=False):
    grid, corners = course()
    box = find_boxes(grid, corners, .55)[0]
    if reverse:
        box.vertices = box.vertices[::-1]
    run = BoxInspection(box, (-.5,.5), (.08,.006,.02), .22)
    return grid, box, run


def block(grid, point, value=100):
    x, y = grid.world_to_cell(*point)
    grid.data[y*grid.width+x] = value


def capture(run, grid, goal, now):
    view = run.view
    run.navigation_result(True)
    pose = (goal.x, goal.y, goal.yaw)
    run.observe(grid, pose, None, True, now, now)
    for stamp in (now+.10, now+.50, now+1.0):
        run.record_frame(grid, view.camera_xy, view.yaw+run.mount[2], stamp)
    run.observe(grid, pose, None, True, now+1.1, now+1.1)
    return view.xy


@pytest.mark.parametrize('reverse', [True, False])
def test_two_opposite_views_cover_four_faces(reverse):
    grid, box, run = inspection(reverse)
    xy = grid.cell_to_world(25, 40)
    for now in (1., 4.):
        goal = run.entry_goal(grid, xy, now)
        assert goal and len(run.view.sides) == 2
        xy = capture(run, grid, goal, now)
    assert (box.selected_corners[1]-box.selected_corners[0]) % 4 == 2
    assert box.faces == ['viewed']*4 and run.phase == 'done'


@pytest.mark.parametrize('source', ['mapped', 'unknown', 'scan'])
def test_adjacent_blocked_corners_still_start_and_inspect_every_face(source):
    grid, box, run = inspection()
    xy = grid.cell_to_world(25, 40)
    blocked = [run._candidate(i).xy for i in (0, 1)]
    if source == 'scan':
        run.update_scan((0., 0., 0.), blocked)
    else:
        for point in blocked:
            block(grid, point, -1 if source == 'unknown' else 100)
    for i in range(4):
        goal = run.entry_goal(grid, xy, i*3.)
        assert goal
        assert all(math.dist(run.view.xy, point) > run.radius+.09 for point in blocked)
        xy = capture(run, grid, goal, i*3.)
        if run.phase == 'done':
            break
    assert box.faces == ['viewed']*4
    assert i == 1  # A shifted pose safely restores the two-stop tour.


def test_interrupted_without_a_view_returns_to_planning():
    grid, box, run = inspection()
    run.phase = 'approaching'
    run.interrupt(retry_goal=True)
    run.navigation_result(False)
    assert run.phase == 'entry' and run.interrupted_view is None
    assert run.entry_goal(grid, grid.cell_to_world(25, 40), 1.)
    assert box.faces == ['pending']*4


@pytest.mark.parametrize('blocked', [False, True])
def test_sensor_recovery_rechecks_interrupted_view(blocked):
    grid, box, run = inspection()
    xy = grid.cell_to_world(25, 40)
    assert run.entry_goal(grid, xy, 1.)
    first = run.view
    run.interrupt(retry_goal=True)
    run.navigation_result(False)  # Delayed result for the cancelled goal.
    if blocked:
        run.update_scan((0., 0., 0.), [first.xy])
    assert run.entry_goal(grid, xy, 4.)
    assert (run.view.location != first.location) == blocked
    assert box.faces == ['pending']*4


def test_failed_navigation_and_partial_capture_retry_remaining_face():
    grid, box, run = inspection()
    xy = grid.cell_to_world(25, 40)
    goal = run.entry_goal(grid, xy, 1.)
    first = run.view.location
    run.navigation_result(False)
    goal = run.entry_goal(grid, xy, 2.)
    assert goal and run.view.location != first
    view = run.view
    run.navigation_result(True)
    pose = (goal.x, goal.y, goal.yaw)
    run.observe(grid, pose, None, True, 3., 3.)
    for stamp in (3.1, 3.1, 3.8):
        run.record_frame(grid, view.camera_xy, view.yaw+run.mount[2], stamp)
    run.observe(grid, pose, None, True, 9., 9.)
    assert all(box.faces[s] == 'partial' for s in view.sides)
    for i in range(4):
        goal = run.entry_goal(grid, pose[:2], 10.+3*i)
        assert goal and run.view.location not in (first, view.location)
        xy = capture(run, grid, goal, 10.+3*i)
        pose = (*xy, goal.yaw)
        if run.phase == 'done':
            break
    assert box.faces == ['viewed']*4


def test_unknown_or_disconnected_viewpoints_never_count_as_inspected():
    grid, box, run = inspection()
    xy = grid.cell_to_world(15, 40)
    grid.data.reshape(grid.height, grid.width)[:,22] = -1
    assert run.entry_goal(grid, xy, 1.) is None and run.phase == 'entry'
    assert run.entry_goal(grid, xy, 3.1) is None and run.phase == 'done'
    assert box.faces == ['unobserved']*4


def test_confirmed_marker_after_first_view_ends_same_box():
    grid, box, run = inspection()
    xy = grid.cell_to_world(25, 40)
    goal = run.entry_goal(grid, xy, 1.)
    xy = capture(run, grid, goal, 1.)
    assert run.phase == 'entry' and box.faces.count('viewed') == 2
    match_box_markers([box], {42:box.face(0)[0]})
    assert run.entry_goal(grid, xy, 3.) is None and run.phase == 'done'
    assert sorted(box.faces) == ['skipped_marker']*2+['viewed']*2


def test_departure_uses_wall_tangent_and_wall_to_center_distance():
    from tb4_mission.box_inspection import Box
    from tb4_mission.right_wall import WallLine

    # Northbound wall at x=1, lane at x=0, room to the west.
    wall = WallLine(math.radians(12.), 1.)
    pose = (0., 2., math.pi/2-wall.heading)
    shape = np.array([[-.2, -.2], [-.2, .2], [.2, .2], [.2, -.2]])
    def check(center):
        return Box(shape+center).beside_wall(pose, wall, 8.)
    assert check((-5., 2.)) == 6.
    assert check((-5.7, 2.)) == pytest.approx(6.7)
    assert check((-7., 2.)) == 8.
    assert check((-7.01, 2.)) is None
    assert check((-4., 2.3)) is None
    assert check((-4., 1.7)) is None
    assert check((1.5, 2.)) is None


def test_blocker_cannot_supply_a_face_observation_or_confirm_its_marker():
    grid, corners = course()
    box = find_boxes(grid,corners,.55)[0]
    run = BoxInspection(box,(-.5,.5),(0.,0.,0.),.22)
    goal = run.entry_goal(grid,grid.cell_to_world(25,40), 0.)
    view = run.view
    mid, normal = box.face(view.sides[0])
    blocker = mid+.30*(view.camera_xy-mid)
    box.blockers = np.array([blocker])
    match_box_markers([box],{42:blocker})
    assert not box.marker_ids
    run.update_scan((0.,0.,0.),[blocker])
    run.navigation_result(True)
    run.observe(grid,(goal.x,goal.y,goal.yaw),None,True,1.,1.)
    for stamp in (1.1,1.5,1.9):
        run.record_frame(grid,view.camera_xy,view.yaw,stamp)
    assert view.sides[0] not in run.frames and box.faces[view.sides[0]] != 'viewed'


def test_marker_on_mapped_neighbor_does_not_skip_box_before_approach():
    grid, corners = course()
    box = find_boxes(grid, corners, .55)[0]
    np.asarray(grid.data).reshape(grid.height,grid.width)[46:52,63:65] = 100
    target = grid.cell_to_world(63,49)
    assert box.surface_distance(target) < .22
    match_box_markers([box], {48:target}, grid=grid, clearance=.31)
    assert not box.marker_ids and box.faces == ['pending']*4

def test_partial_tour_then_observe_last_face_from_multiple_positions(monkeypatch):
    grid, box, run = inspection()
    visible = run._visible
    monkeypatch.setattr(run, '_visible', lambda g, camera, optical, side, section=None:
                        (side != 3 or section is not None) and visible(g, camera, optical, side, section))
    xy = grid.cell_to_world(25, 40)
    assert run.select_view(grid, xy)
    assert {s for v in run.plan for s in v.sides} == {0, 1, 2}
    sections = []
    for step in range(7):
        routes = run.checked_entry_routes(grid, (*xy, 0.), [box.vertices])
        assert routes
        goal = run.dispatch_view()
        if run.view.section is not None:
            assert box.faces[3] != 'viewed'
            sections.append(run.view.section)
        xy = capture(run, grid, goal, 2.*step)
        if run.phase == 'done':
            break
    assert sorted(sections) == [0, 1, 2]
    assert box.faces == ['viewed']*4


def test_adjacent_views_and_face_front_make_complete_three_stop_plan(monkeypatch):
    grid, box, run = inspection()
    corners = run._corner_views
    monkeypatch.setattr(run, '_corner_views', lambda g, remaining, offsets, **kwargs:
                        (v for v in corners(g, remaining, offsets, **kwargs) if v.corner in (0, 1)))
    xy = grid.cell_to_world(25, 40)
    assert run.select_view(grid, xy) and len(run.plan) == 3
    assert {s for v in run.plan for s in v.sides} == set(range(4))
    assert any(v.corner is None for v in run.plan)
    for i in range(3):
        goal = run.entry_goal(grid, xy, i*3.)
        xy = capture(run, grid, goal, i*3.)
    assert box.faces == ['viewed']*4


def test_live_barrier_between_robot_and_departure_blocks_retry():
    grid, box, run = inspection()
    gate = grid.cell_to_world(25, 40)
    robot = grid.cell_to_world(10, 40)
    assert run.select_view(grid, gate, connected_to=robot)
    run.update_scan((0., 0., 0.), [grid.cell_to_world(18, row) for row in range(grid.height)])
    assert not run.select_view(grid, gate, connected_to=robot)


def test_confirmed_marker_needs_measured_approach_without_facing_or_frames():
    grid, box, run = inspection()
    start = grid.cell_to_world(118, 58)
    match_box_markers([box], {71: box.face(0)[0]})
    goal = run.entry_goal(grid, start, 1.)
    assert goal and box.surface_distance((goal.x, goal.y)) <= 1.7
    assert run.phase == 'approaching_marker' and not box.approached
    run.navigation_result(True)  # Nav2 reported arrival, but TF still shows the start.
    retry = run.entry_goal(grid, start, 2.)
    assert retry and math.dist((goal.x, goal.y), (retry.x, retry.y)) > .25
    assert not box.approached
    run.navigation_result(True)
    assert run.entry_goal(grid, (retry.x, retry.y), 3.) is None
    assert run.phase == 'done' and box.approached and not run.frames


def test_confirmed_marker_across_unreachable_area_stays_pending():
    grid, box, run = inspection()
    start = grid.cell_to_world(118, 58)
    grid.data.reshape(grid.height, grid.width)[:, 103] = -1
    match_box_markers([box], {71: box.face(0)[0]})
    assert run.entry_goal(grid, start, 0.) is None
    assert run.phase != 'done' and box.closest_approach_m > 2.


def test_close_to_opposite_box_face_still_approaches_marker():
    grid, box, run = inspection()
    # OpenCV versions choose different first vertices. Use the same physical
    # face so the opposite start stays in the open aisle, clear of the wall.
    index = min(range(4), key=lambda i: grid.world_to_cell(*box.face(i)[0])[1])
    marker, normal = box.face(index)
    mid, _ = box.face((index+2) % 4)
    start = mid-1.85*normal
    assert box.surface_distance(start) < 2. < math.dist(start, marker)
    match_box_markers([box], {71: marker})
    goal = run.marker_goal(grid, start)
    assert goal and not box.approached
    assert math.dist((goal.x, goal.y), marker) <= 2.
    assert box.record_position((goal.x, goal.y))

@pytest.mark.parametrize('barrier', ['map', 'scan', 'unknown', 'box'])
def test_box_route_detours_and_rechecks_the_remaining_path(barrier):
    from tb4_mission.box_route import BoxRouteGrid
    data = np.zeros((90, 100), dtype=np.int8)
    grid = GridMap(100, 90, .05, -2., -2., .4, data.ravel())
    start, goal = [grid.cell_to_world(x, 40) for x in (15, 85)]
    sample = np.array([grid.cell_to_world(50, y) for y in range(28, 55)])
    boxes, scan = [], []
    if barrier == 'box':
        boxes = [np.array([grid.cell_to_world(x,y) for x,y in [(49,28),(51,28),(51,54),(49,54)]])]
    elif barrier == 'scan':
        scan = sample
    else:
        data[28:55, 50] = -1 if barrier == 'unknown' else 100
    router = BoxRouteGrid(grid, boxes, scan, .22)
    legs = router.plan(start, [(*goal, 1.2), (*start, -.8)])
    assert len(legs) == 2
    for route, origin, end in zip(legs, (start, goal), (goal, start)):
        xy = np.array(route.poses)[:, :2]
        assert np.allclose(xy[0], origin) and np.allclose(xy[-1], end)
        assert router.path_clear_from(origin, route.poses)
        assert np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() > math.dist(start, goal)+.1
        assert np.linalg.norm(xy[:,None,:]-sample, axis=2).min() > .31
    assert legs[0].poses[-1][2] == 1.2
    data[:, 50] = 100
    closed = BoxRouteGrid(grid, boxes, scan, .22)
    assert not closed.path_clear_from(start, legs[0].poses)
    assert not closed.plan(start, [(*goal, 1.2)])

def test_box_path_reports_first_obstruction_and_evidence():
    from tb4_mission.box_route import BoxRouteGrid
    data = np.zeros((60, 120), dtype=np.int8)
    g = GridMap(120,60,.05,0.,0.,0.,data.ravel())
    start = g.cell_to_world(15,25)
    end = g.cell_to_world(100,25)
    path, = BoxRouteGrid(g, [], [], .22).plan(start,[(*end,0.)])
    near, far = [g.cell_to_world(x,25) for x in (25,75)]
    grid = BoxRouteGrid(g, [], [far], .22, [near])
    hit = grid.first_block(start, path.poses)
    assert hit['source'] == 'virtual_boundary' and 0 < hit['ahead_m'] < .6
    assert hit['obstacle_xy'] == pytest.approx(near)
    data[25,75] = 100
    hit = BoxRouteGrid(g, [], [far], .22).first_block(start,path.poses)
    assert hit['source'] == 'occupied_map+lidar_return' and hit['ahead_m'] > 2.5
    assert BoxRouteGrid(g, [], [], .22).first_block((0.,0.), path.poses)['source'] == 'path_deviation'


def test_actual_pose_can_leave_clear_edge_of_padded_start_cell():
    from tb4_mission.box_route import BoxRouteGrid
    data = np.zeros((60, 100), dtype=np.int8)
    data[:, 15] = 100
    grid = GridMap(100, 60, .05, 0., 0., 0., data.ravel())
    router = BoxRouteGrid(grid, [], [], .22)
    start = (1.143, 1.025, 0.)
    assert router.start_cell(start[:2]) != grid.world_to_cell(*start[:2])
    goal = (2., 1.025, 0.)
    route, = router.plan(start, [goal])
    assert router.first_block(start, route.poses) is None
    assert not router.plan((1.07, 1.025, 0.), [goal])


def test_resume_pose_uses_final_fresh_map_to_base_transform(tmp_path):
    from tb4_mission.box_resume import saved_robot_pose

    trace = tmp_path/'sensor_tf.csv'
    header = 'receive_unix_sec,kind,frame,source_frame,status,stamp_sec,age_sec,x,y,yaw_rad\n'
    log = (header + '19,tf,map,base_link,ok,18.9,.1,1,2,1.5\n'
           + '20,tf,map,base_link,ok,19.9,.1,2,3,-.4\n'
           + '20,tf,odom,base_link,ok,19.9,.1,23,44,1.6\n')
    trace.write_text(log)
    assert saved_robot_pose(tmp_path, 'map', 'base_link') == dict(x=2., y=3., yaw=-.4)
    for tail in ['24,image,camera,,ok,24,0,,,\n', '20,tf,map,base_link,missing,,,,,\n',
                 '20,tf,map,base_link,ok,19.9,.1,nan,3,-.4\n']:
        trace.write_text(log + tail)
        assert saved_robot_pose(tmp_path, 'map', 'base_link') is None


def test_restart_requeues_even_a_fully_completed_run_without_old_evidence(tmp_path):
    import json
    from tb4_mission.box_resume import saved_boxes
    from tb4_mission.box_inspection import BoxVisit

    grid, corners = course()
    first, second = find_boxes(grid, corners, .55)
    marker = first.face(0)[0]
    match_box_markers([first], {723: marker})
    first.record_position(marker)
    second.faces = ['viewed']*4
    second.viewed_sections = [7]*4
    entries = [BoxVisit(box, (0., 0., 0.), 2., phase='finished').report(i)
               for i, box in enumerate((first, second), 1)]
    summary = dict(loop_completed=True, corner_frame='map', detected_corners=corners, box_inspections=entries)
    (tmp_path/'summary.json').write_text(json.dumps(dict(right_wall=summary)))
    (tmp_path/'targets.csv').write_text(f'id,x,y\n723,{marker[0]},{marker[1]}\n')
    with pytest.raises(ValueError, match='no unfinished'):
        saved_boxes(tmp_path, 'map')
    queued, finished, _, _ = saved_boxes(tmp_path, 'map', require_four_faces=True)
    assert len(queued) == len(finished) == 1
    assert queued[0].box.marker_ids == {723} and queued[0].box.faces == ['pending']*4
    assert finished[0].box.faces == ['viewed']*4
    queued, finished, _, targets = saved_boxes(tmp_path, 'map', restart=True)
    assert len(queued) == 2 and not finished and not targets
    for visit, original in zip(queued, (first, second)):
        box = visit.box
        assert np.array_equal(box.vertices, original.vertices)
        assert visit.phase == 'queued' and box.faces == ['pending']*4
        assert box.viewed_sections == [0]*4 and not box.marker_ids
        assert box.closest_approach_m is None and not box.approached


def test_probe_requires_clear_scan_in_direction_of_motion():
    from types import SimpleNamespace
    from tb4_mission.box_resume import probe_scan_clear
    scan = SimpleNamespace(angle_min=-math.pi, angle_increment=math.pi/180, range_min=.08,
                           range_max=10., ranges=np.ones(360))
    def clear(direction):
        return probe_scan_clear(scan, (0., 0.), (0., 0., 0., 1.), direction, .16, .22)
    scan.ranges[0] = .4
    assert clear(1) and not clear(-1)
    scan.ranges[:90] = np.nan
    assert clear(1) and not clear(-1)
    scan.ranges[180] = .4
    assert not clear(1)


def test_stationary_view_requires_actual_frames_and_does_not_repeat_failed_pose():
    grid, box, run = inspection()
    view = run._candidate(0)
    pose = (*view.xy, view.yaw)
    assert run.observe_here(grid, pose) and run.phase == 'observing'
    assert not run.plan and box.faces == ['pending']*4
    run.observe(grid, pose, None, True, 1., 1.)
    run.record_frame(grid, view.camera_xy, view.yaw+run.mount[2], 1.1)
    assert 'viewed' not in box.faces
    run.observe(grid, pose, None, True, 8., 8.)
    assert run.phase == 'entry' and not run.observe_here(grid, pose)


def test_view_alignment_allows_sustained_angular_progress_then_times_out_when_stuck():
    from types import SimpleNamespace
    grid, box, run = inspection()
    goal = run.entry_goal(grid, grid.cell_to_world(25, 40), 0.)
    run.navigation_result(True)
    for t in range(9):
        pose = (goal.x, goal.y, goal.yaw - (2.8-.15*t))
        run.observe(grid, pose, SimpleNamespace(rotation_clear=True), False, t, t)
        assert run.phase == 'observing'
    run.observe(grid, pose, None, False, 15., 15.)
    assert run.phase == 'entry' and 'viewed' not in box.faces


def test_checked_tour_moves_unreachable_view_outward_and_checks_every_leg(monkeypatch):
    from tb4_mission.box_route import BoxRouteGrid
    grid, box, run = inspection()
    pose = (*grid.cell_to_world(25, 40), 0.)
    standard = [run._candidate(i).camera_xy for i in range(4)]
    # Simulate a segment obstruction the coarse viewpoint cost grid missed.
    original = BoxRouteGrid.plan
    def obstruct(self, start, goals):
        if any(np.linalg.norm(np.asarray(goals[0][:2])-run._candidate(i).xy) < .001 for i in range(4)):
            return []
        return original(self, start, goals)
    monkeypatch.setattr(BoxRouteGrid, 'plan', obstruct)
    routes = run.checked_entry_routes(grid, pose, [box.vertices])
    assert len(routes) == len(run.plan) == 2
    assert {i for view in run.plan for i in view.sides} == set(range(4))
    for view, route in zip(run.plan, routes):
        assert route.poses[-1][:2] == pytest.approx(view.xy)
        assert .049 <= min(np.linalg.norm(view.camera_xy-xy) for xy in standard) <= .151
        assert all(run._visible(grid, view.camera_xy, view.yaw+run.mount[2], i) for i in view.sides)


@pytest.mark.parametrize('first_detection_view', [0, 1])
def test_simulated_marked_box_still_requires_all_four_faces(first_detection_view):
    from tb4_mission.box_inspection import BoxVisit

    grid, box, run = inspection()
    box.require_four_faces = True
    xy = grid.cell_to_world(25, 40)
    visit = BoxVisit(box, (*xy, 0.), 2.)
    for i, now in enumerate((1., 4.)):
        if i == first_detection_view:
            marker = box.face(0)[0]
            match_box_markers([box], {42: marker})
            box.record_position(marker)
            assert box.approached and not box.stop_for_marker
            assert visit.report(1)['inspection_result'] == 'incomplete'
        goal = run.entry_goal(grid, xy, now)
        assert goal
        xy = capture(run, grid, goal, now)
    assert box.faces == ['viewed']*4
    assert visit.report(1)['inspection_result'] == 'four_faces_viewed'
    assert visit.report(1)['marker_ids'] == [42]


def test_box_departure_recovers_tracking_margin_only_on_outward_motion():
    from tb4_mission.box_route import BoxRouteGrid
    cells = np.zeros((60, 100), dtype=np.int8)
    cells[:, 15] = 100
    grid = GridMap(100, 60, .05, 0., 0., 0., cells.ravel())
    router = BoxRouteGrid(grid, [], [], .22, departure_recovery=True)
    start = (1.108, 1.025, 0.)
    route, = router.plan(start, [(2., 1.025, 0.)])
    assert router.first_block(start, route.poses) is None
    assert router.first_block(start, [start, (1.10, 1.025, 0.), *route.poses])
    assert not router.plan((1.06, 1.025, 0.), [(2., 1.025, 0.)])


def test_chair_sized_box_needs_corroboration_from_another_lidar_observation():
    grid, _ = course()
    grid.data.reshape(grid.height, grid.width)[60:67, 90:96] = 100
    corner = dict(zip(('x', 'y'), grid.cell_to_world(90, 60)),
                  box_candidate=True, lidar_observations=1)
    assert not find_boxes(grid, [corner], .55, corroborate_small=True)
    assert corner['inspection_filter'] == 'uncorroborated_small_return'
    corner['lidar_observations'] = 2
    assert len(find_boxes(grid, [corner], .55, corroborate_small=True)) == 1


def test_zero_length_dispatch_connector_cannot_mask_a_safe_departure():
    from tb4_mission.box_route import BoxRouteGrid
    cells = np.zeros((60, 100), dtype=np.int8)
    cells[:, 15] = 100
    grid = GridMap(100, 60, .05, 0., 0., 0., cells.ravel())
    start = (1.122, 1.025, 0.)  # 34.7 cm from the wall cell centre
    router = BoxRouteGrid(grid, [], [], .22, departure_recovery=True)
    route, = router.plan(start, [(2., 1.025, 0.)])
    assert router.first_block(start, route.poses) is None
    assert router.first_block(start, [start, (1.11, 1.025, 0.), *route.poses])
    assert BoxRouteGrid(grid, [], [], .22).first_block(start, route.poses)
