"""Exercise the optional detector on synthetic SLAM cells, independent of the 092909 layout."""
import math

import numpy as np

from tb4_mission.box_inspection import Box, find_boxes, supported_edges
from tb4_mission.right_wall import WallLine
from test_box_inspection import add_perimeter_by_first_box, course


def test_repeated_compact_corner_is_insufficient_and_does_not_change_occupancy():
    grid, _ = course()
    grid.data.reshape(grid.height, grid.width)[60:67, 90:96] = 100
    before = grid.data.copy()
    corner = dict(zip(('x', 'y'), grid.cell_to_world(90, 60)),
                  box_candidate=True, lidar_observations=30)
    assert len(find_boxes(grid, [corner], .55, corroborate_small=True)) == 1
    assert not find_boxes(grid, [corner], .55, corroborate_small=True, box_evidence=True)
    assert corner['inspection_filter'] == 'short_adjacent_edges'
    np.testing.assert_array_equal(before, grid.data)


def test_separate_corners_can_support_a_box_near_virtual_legs_but_not_an_actual_wall():
    grid, corners = course()
    add_perimeter_by_first_box(grid)
    for c in corners:
        c['lidar_observations'] = 3
    wall = [grid.cell_to_world(66, 48)]
    boxes = find_boxes(grid, corners, .55, observed_leg_wall=wall, box_evidence=True)
    assert [box.corner_indices for box in boxes] == [{2, 3}, {4}]
    assert boxes[0].multi_corner_support and not boxes[1].multi_corner_support
    assert corners[2]['leg_wall_overlap'] == 'near_observed_leg_wall'
    assert corners[0]['inspection_filter'] == corners[1]['inspection_filter'] == 'near_wall'
    boxes = find_boxes(grid, corners[:3], .55, observed_leg_wall=wall, box_evidence=True)
    assert not boxes
    assert corners[2]['inspection_filter'] == 'near_observed_leg_wall'


def test_spans_ignore_disconnected_returns_but_allow_one_cell_dropout():
    vertices = np.array([[0., 0.], [.6, 0.], [.6, .6], [0., .6]])
    xy = np.array([[x/20, 0.] for x in (0, 1, 2, 8, 9, 10, 12)])
    assert math.isclose(supported_edges(vertices, xy, .05)[0], .2)


def test_single_scan_is_not_a_box_and_duplicate_corners_do_not_override_legs():
    grid, corners = course()
    candidate = dict(corners[2], lidar_observations=1)
    assert not find_boxes(grid, [candidate], .55, box_evidence=True)
    assert candidate['inspection_filter'] == 'single_lidar_hit'
    candidate['lidar_observations'] = 4
    duplicate = dict(candidate, x=candidate['x']+.13)
    box, = find_boxes(grid, [candidate, duplicate], .55, box_evidence=True)
    assert not box.multi_corner_support


def test_footprint_can_bridge_abreast_sample_gap_but_respects_measured_wall_range():
    wall = WallLine(0., 1.)
    pose = (0., 0., 0.)
    shape = np.array([[-.3, -.25], [-.3, .25], [.3, .25], [.3, -.25]])
    box = Box(shape+[.23, 1.])
    assert box.beside_wall(pose, wall, 8.) is None
    box.multi_corner_support = True
    assert box.beside_wall(pose, wall, 8.) == 2.
    assert box.beside_wall(pose, wall, 1.9) is None
    assert box.beside_wall((1., 0., 0.), wall, 8.) is None


def test_slam_distance_only_fills_missing_sample_with_two_separate_repeated_corners():
    grid, corners = course()
    for corner in corners:
        corner['lidar_observations'] = 5
    two, one = find_boxes(grid, corners, .55, box_evidence=True)
    assert two.inspection_distance([], 8.) == (None, False)
    gap, used = two.inspection_distance([], 8., wall_fallback=True)
    assert used and .55 < gap < 3.
    assert two.inspection_distance([], gap-.01, wall_fallback=True) == (None, False)
    assert one.inspection_distance([], 8., wall_fallback=True) == (None, False)
    x, y = two.vertices.mean(axis=0)
    samples = [((x, y-1., 0.), WallLine(0., 1.))]
    assert two.inspection_distance(samples, 8., wall_fallback=True) == (2., False)


def test_no_wall_on_slam_map_cannot_supply_a_fallback():
    grid, corners = course()
    grid.data.reshape(grid.height, grid.width)[:30] = 0
    for c in corners:
        c['lidar_observations'] = 5
    two = find_boxes(grid, corners, .55, box_evidence=True)[0]
    assert two.multi_corner_support
    assert two.inspection_distance([], 8., wall_fallback=True) == (None, False)


def test_center_retry_requires_separated_repeat_hits_and_four_continuous_edges():
    from tb4_mission.box_inspection import check_box_evidence
    vertices = np.array([[0., 0.], [.6, 0.], [.6, .6], [0., .6]])
    points = np.array([[a, b] for a in np.arange(.1, .51, .05) for b in (.1, .5)])
    records = [dict(x=x, y=y, lidar_observations=3) for x, y in ((.1, .1), (.5, .5))]
    box = Box(vertices.copy(), corner_indices={0, 1})
    assert not check_box_evidence(box, points, records, .05, retry_centers=True)
    ring = np.vstack((points, points[:, ::-1]))
    assert not check_box_evidence(box, ring, records, .05)
    assert check_box_evidence(box, ring, records, .05, retry_centers=True)
    assert box.multi_corner_support
    np.testing.assert_array_equal(box.vertices, vertices)
    records[1]['lidar_observations'] = 1
    assert not check_box_evidence(box, ring, records, .05, retry_centers=True)
