import json
import math
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from box_only import BASE, BOXES, cases, check, layouts
from sim_scene import compose_layout
from simulate import scene_layout
from tb4_mission.map_io import save_map


def test_frozen_trials_change_both_anchors_and_never_reuse_either_original_site():
    trials = cases()
    assert trials == dict(layouts())
    assert len(trials) == 14
    original = scene_layout(BASE)
    objects = {o['name']: o for o in original['objects']}
    assert len(objects) == 94
    for name, coords in trials.items():
        anchors = check(coords)
        assert math.dist(*anchors) > 1.
        for box, p in zip(BOXES, anchors):
            for ref in BOXES:
                distance = math.dist(p, (objects[ref]['x'], objects[ref]['y']))
                assert distance > 1.4
                if name.startswith('random') and ref == box:
                    assert 2. <= distance <= 4.


def test_world_validation_rejects_post_and_marker_changes(tmp_path):
    coords = cases()['far']
    layout = scene_layout(BASE, coords[:2], coords[2:])
    grid, start, poses, markers = compose_layout(layout)
    world = tmp_path/'world'
    save_map(grid, world)
    (tmp_path/'simulation.json').write_text(json.dumps({'start': start}))
    (world/'layout.yaml').write_text(yaml.safe_dump(layout))
    (world/'markers.json').write_text(json.dumps(markers))
    assert check(coords, tmp_path) == [poses[b][:2] for b in BOXES]
    markers[1]['x'] += 1
    (world/'markers.json').write_text(json.dumps(markers))
    with pytest.raises(ValueError, match='marker mismatch'):
        check(coords, tmp_path)
    layout['objects'][2]['x'] += .05
    (world/'layout.yaml').write_text(yaml.safe_dump(layout))
    with pytest.raises(ValueError, match='object or start'):
        check(coords, tmp_path)


def test_start_override_is_world_only_and_checked_in_both_files(tmp_path):
    from sim_world import RecordedWorld

    coords = cases()['shift']
    override = (-6., 2., 0.)
    original = scene_layout(BASE, coords[:2], coords[2:])
    moved = scene_layout(BASE, coords[:2], coords[2:], start=override)
    assert original['start'] == [0., 0., 0.]
    assert moved == dict(original, start=list(override))
    grid, start, boxes, markers = compose_layout(moved)
    assert start == override
    assert (grid.data == compose_layout(original)[0].data).all()
    simulator = RecordedWorld(grid, start)
    assert simulator.world_pose() == override
    assert tuple(simulator.odom) == (0., 0., 0.)

    world = tmp_path/'world'
    save_map(grid, world)
    (world/'markers.json').write_text(json.dumps(markers))
    (world/'layout.yaml').write_text(yaml.safe_dump(moved))
    meta = tmp_path/'simulation.json'
    meta.write_text(json.dumps({'start': start}))
    assert check(coords, tmp_path, start=override) == [boxes[b][:2] for b in BOXES]
    with pytest.raises(ValueError, match='object or start'):
        check(coords, tmp_path)
    meta.write_text(json.dumps({'start': original['start']}))
    with pytest.raises(ValueError, match='object or start'):
        check(coords, tmp_path, start=override)
    meta.write_text(json.dumps({'start': start}))
    (world/'layout.yaml').write_text(yaml.safe_dump(original))
    with pytest.raises(ValueError, match='object or start'):
        check(coords, tmp_path, start=override)


def test_reject_start_inside_box():
    coords = cases()['random03']
    with pytest.raises(ValueError, match='overlaps'):
        check(coords, start=(*coords[:2], 0.))
