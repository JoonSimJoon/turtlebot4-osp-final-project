"""Compare rejection rules on the same historic candidates before running new ROS trials."""
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]/'scripts'))
from box_only import cases
from tb4_mission.box_inspection import find_boxes
from tb4_mission.map_io import load_map_yaml


def replay(directory):
    wall = json.loads((directory/'summary.json').read_text())['right_wall']
    corners = wall['detected_corners']
    grid = load_map_yaml(directory/'lap-map.yaml')
    # Reuse the actual detector. Only the pre-boundary edge test is measured:
    # the archive does not contain the full virtual boundary or wall samples.
    find_boxes(grid, corners, .55, corroborate_small=True, box_evidence=True)
    evaluation = json.loads((directory/'sim-evaluation.json').read_text())
    labels = [b['estimated_center_map_m'] for b in evaluation['boxes'].values() if b]
    detections = [v for k in ('box_inspections', 'queued_boxes', 'deferred_boxes') for v in wall[k]]
    assert len(detections) == len(labels)+len(evaluation['unmatched_estimates_world_xy'])
    for visit in detections:
        records = [corners[n-1] for n in visit['corner_numbers']]
        hits = sum(c['lidar_observations'] for c in records)
        spans = records[0]['edge_spans_m']
        assert all(c['edge_spans_m'] == spans for c in records)
        keep = records[0]['inspection_filter'] not in ('short_adjacent_edges', 'single_lidar_hit')
        real = any(math.dist(p, visit['center']) < .001 for p in labels)
        yield dict(version=directory.parent.name, name=directory.name, x=round(visit['center'][0], 3),
                   y=round(visit['center'][1], 3), matched=real, corners=len(records), hits=hits,
                   adjacent_m=max(min(spans[i-1], span) for i, span in enumerate(spans)),
                   previous=True, five_hits=hits >= 5, two_corners=len(records) >= 2, supported_edges=keep)


def main():
    rows = [row for version in ('box-only', 'marker-look') for name in cases()
            for row in replay(HERE.parent/version/name)]
    with (HERE/'replay.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for key in ('previous', 'five_hits', 'two_corners', 'supported_edges'):
        print(key, 'retained true / false', *(sum(r[key] and r['matched']==label for r in rows)
                                              for label in (True, False)))


if __name__ == '__main__':
    main()
