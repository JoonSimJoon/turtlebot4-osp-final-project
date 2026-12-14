"""Run with pytest on this file. Both fixtures are archived SLAM data, never driving inputs."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/'scripts'))
from tb4_mission.box_inspection import find_boxes
from tb4_mission.map_io import load_map_yaml
from tb4_mission.perimeter_entry import prefer_later_handoff
from tb4_mission.right_wall import WallObservation


def test_old_corner_mission_recovers_second_box_with_cell_center_retry():
    case = HERE.parent/'start-obstacles/corner/random03'
    grid = load_map_yaml(case/'lap-map.yaml')
    corners = json.loads((case/'summary.json').read_text())['right_wall']['detected_corners']
    assert len(find_boxes(grid, corners, .55, box_evidence=True)) == 1
    boxes = find_boxes(grid, corners, .55, box_evidence=True, retry_centers=True)
    assert len(boxes) == 2
    assert any(min(c.get('center_edge_spans_m', [0.])) > .29 for c in corners)


def test_post_return_selects_a_clearer_handoff_inside_the_same_return_window():
    case = HERE/'post/random03'
    grid = load_map_yaml(case/'lap-map.yaml')
    # The original box planner logged a blocked start at this map position.
    lines = (case/'console.log').read_text().splitlines()
    event = next(json.loads(s.split('Box route: ')[1]) for s in lines if '"event": "no_view_plan"' in s)
    assert event['reason'] == 'start_clearance'
    x,y = event['block']['route_xy']
    start = (-5.11456, -.39534, -1.654)
    for distance, wait in ((0., True), (.1, False)):
        pose = (x, y-distance, -np.pi/2)
        scan = WallObservation(2., None, None, scan_map_pose=pose, passing_points=np.empty((0, 2)))
        assert prefer_later_handoff(grid, scan, pose, pose[:2], pose[2], start, .22, .18) == wait
