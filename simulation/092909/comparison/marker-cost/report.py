"""Regenerate the route figure and compare the planners on identical inputs."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'diagonal'))
from compare import render
from score_exposure import BUNDLED, camera_calibration
from tb4_mission.box_inspection import Box, BoxInspection
from tb4_mission.box_tour import plan_tour
from tb4_mission.map_io import load_map_yaml
from tb4_mission.marker_view import face_quality, MISS_COST_SEC
from tb4_mission.visual_coverage import VisualCoverage

LAYOUTS = [('default', '기본'), ('moved', '상자와 다리 이동'), ('legs', '인접 다리'), ('swap', '상자 교환')]
MODES = [('diagonal', '대각선', '#225bc2'), ('marker', '관측 비용 v1', '#7945ad'),
         ('paired', '관측 비용 v2', '#00746b')]


def directory(mode, layout):
    parent = HERE.parent/'diagonal' if mode == 'diagonal' and layout != 'swap' else HERE
    return parent/f'{mode}-{layout}'


def replay():
    # Only the saved SLAM grid, fitted boxes, departure pose and calibration
    # enter this comparison. No instantaneous scan was saved with the grid.
    w, h, k, _, _ = camera_calibration(BUNDLED, 640)
    coverage = VisualCoverage()
    # sim_world publishes rectified CameraInfo even in path-only mode.
    coverage.set_camera_info(SimpleNamespace(width=w, height=h, k=k, d=[0.]*5, distortion_model='plumb_bob'))
    slope = min(k[5], h-1-k[5])/k[4]
    for mode, _, _ in MODES:
        for layout, _ in LAYOUTS:
            path = directory(mode, layout)
            grid = load_map_yaml(path/'lap-map.yaml')
            boxes = json.loads((path/'summary.json').read_text())['right_wall']['box_inspections']
            for planner in ('diagonal', 'marker-no-penalty', 'marker', 'paired-no-penalty', 'paired'):
                runs = [BoxInspection(Box(np.array(b['vertices']), require_four_faces=True),
                                      coverage.camera_angles, (.08, 0., 0.), .22) for b in boxes]
                plan, info = plan_tour(grid, boxes[0]['departure'], runs, [r.box.vertices for r in runs],
                                       vertical_slope=None if planner == 'diagonal' else slope,
                                       keep_near=planner.startswith('paired'),
                                       miss_cost_sec=0. if planner.endswith('-no-penalty') else MISS_COST_SEC)
                scores = [face_quality(runs[i], view, s, slope)
                          for i, views in plan for view in views for s in view.sides]
                assert len(scores) == 4*len(boxes), path
                yield dict(snapshot=path.name, planner=planner, boxes=len(boxes),
                           stops=sum(len(v) for _, v in plan), motion_sec=info['estimated_motion_sec'],
                           mean_quality=round(np.mean(scores), 4))


if __name__ == '__main__':
    rows = list(replay())
    with (HERE/'replay.csv').open('w') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    render(HERE, MODES, LAYOUTS, directory)
