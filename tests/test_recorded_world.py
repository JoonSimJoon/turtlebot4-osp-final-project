import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from simulate import first_pose, select_world
from sim_world import RecordedWorld, camera_calibration


def save_world(directory, occupied, origin=(0., 0., 0.)):
    path = directory/'world.yaml'
    # The bottom-left cell of the ROS map is the bottom row of the saved image.
    Image.fromarray(np.where(occupied < 0, 205, np.where(occupied, 0, 254)).astype('uint8')[::-1]).save(directory/'world.pgm')
    path.write_text(yaml.safe_dump(dict(image='world.pgm', resolution=.05, origin=list(origin),
                                        occupied_thresh=.65, free_thresh=.196, negate=0)))
    return path


def test_ranges_stop_at_first_hit_and_unknown_without_revealing_objects(tmp_path):
    cells = np.zeros((100,140), dtype=np.int8)
    cells[:,70] = cells[:,110] = 1
    cells[25,:] = -1
    world = RecordedWorld(save_world(tmp_path,cells), (2., 2., 0.))
    ranges = world.ranges()
    assert ranges[world.beams//2] == pytest.approx(1.5, abs=.025)
    assert math.isnan(ranges[world.beams//4])
    assert math.isnan(ranges[0])  # outside recorded environment
    assert np.array_equal(world.odom, [0.,0.,0.])


def test_rotated_map_and_footprint_collision(tmp_path):
    cells = np.zeros((100,100), dtype=np.int8)
    cells[:,60] = 1
    origin = (4.,-3.,math.pi/2)
    path = save_world(tmp_path,cells,origin)
    world = RecordedWorld(path,(2.,-2.,math.pi/2))
    assert world.ranges()[world.beams//2] == pytest.approx(2., abs=.025)
    world.move(.5, 0., 5.)
    assert world.contacts and world.world_pose()[1] <= -world.radius
    assert world.odom[0] > 1.7
    with pytest.raises(ValueError,match='overlaps'):
        RecordedWorld(path, (2., -.08, 0.))


def test_default_world_uses_a_driven_lap_and_first_pose_not_resume(tmp_path):
    for name, complete, travel in [('20260101',True,45.), ('20260102',True,0.), ('20260103',False,15.)]:
        directory = tmp_path/name
        directory.mkdir()
        (directory/'map.yaml').touch()
        (directory/'summary.json').write_text(json.dumps(dict(right_wall=dict(loop_completed=complete, route_m=travel))))
    world = select_world(None, tmp_path)
    assert world == tmp_path/'20260101/map.yaml'
    assert select_world(str(tmp_path/'20260103'),tmp_path).parent.name == '20260103'
    (world.parent/'sensor_tf.csv').write_text('kind,frame,source_frame,status,age_sec,x,y,yaw_rad\n'
        'tf,map,base_link,missing,,,,\ntf,map,base_link,ok,1.8,8,8,0\n'
        'tf,map,base_link,ok,.03,2,1,.5\ntf,map,base_link,ok,.03,7,5,2\n')
    assert first_pose(world.parent) == (2.,1.,.5)


def test_legacy_lap_reason_selects_completed_world_unless_explicitly_incomplete(tmp_path):
    for name, extra in [('20261212-000207', {}), ('20261212-001000', {'loop_completed': False})]:
        directory = tmp_path/name
        directory.mkdir()
        (directory/'map.yaml').touch()
        summary = dict(reason='right_wall_loop_complete', right_wall=dict(route_m=48.12, **extra))
        (directory/'summary.json').write_text(json.dumps(summary))
    assert select_world(None, tmp_path) == tmp_path/'20261212-000207/map.yaml'


def test_simulated_camera_preserves_recorded_field_of_view(tmp_path):
    snapshots = tmp_path/'marker_snapshots'
    snapshots.mkdir()
    calibration = dict(image_width=1280, image_height=960, camera_k=[992,0,639.5,0,991,479.5,0,0,1],
                       camera_distortion_model='plumb_bob', camera_d=[0.]*5, accepted_ids=[817])
    (snapshots/'0001.json').write_text(json.dumps(calibration))
    width, height, intrinsics, model, distortion = camera_calibration(tmp_path)
    assert (width, height, model) == (320, 240, 'plumb_bob')
    assert intrinsics == pytest.approx([248,0,159.5,0,247.75,119.5,0,0,1])
    assert distortion == [0.]*5


def test_saved_lap_map_remains_the_online_map_at_handoff(tmp_path):
    from unittest.mock import Mock
    pytest.importorskip('rclpy')
    from nav_msgs.msg import OccupancyGrid
    from std_msgs.msg import String
    from sim_display import SimulationDisplay
    from tb4_mission.map_io import load_map_yaml

    display = SimulationDisplay(Mock(), tmp_path)
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    msg.info.width, msg.info.height, msg.info.resolution = 3, 1, .05
    msg.info.origin.position.x = -2.
    msg.info.origin.orientation.w = 1.
    msg.data = [100, 0, -1]
    display.map_received(msg)
    assert not (tmp_path/'lap-map.yaml').exists()
    with np.load(next((tmp_path/'slam_frames').glob('*.npz'))) as frame:
        assert frame['cells'].tolist() == [[100, 0, -1]]
        assert frame['origin'].tolist() == [-2., 0., 0.]
    display.state(String(data=json.dumps({'right_wall': {'loop_completed': True}})))
    msg.data = [100, 0, 0]
    display.map_received(msg)
    assert list(load_map_yaml(tmp_path/'lap-map.yaml').data) == [100, 0, -1]


def test_portable_layout_reconstructs_recording_and_moves_only_labeled_pixels(tmp_path):
    from sim_scene import BUNDLED, compose, layers
    original, labels, fixed = layers()
    baseline, start, objects, tags = compose(BUNDLED/'layout.yaml')
    assert np.array_equal(original.data, baseline.data)
    assert len(objects) == len(set(labels.ravel()))-1
    layout = yaml.safe_load((BUNDLED/'layout.yaml').read_text())
    box = layout['objects'][0]
    box.update(x=-3., y=.5, yaw_deg=90)
    custom = tmp_path/'changed.yaml'
    custom.write_text(yaml.safe_dump(layout))
    changed, _, poses, moved_tags = compose(custom)
    old_box = (labels==1).ravel()
    assert np.all(changed.data[old_box]==0)
    assert np.all(changed.data[fixed.data!=0]==fixed.data[fixed.data!=0])
    assert not np.array_equal(changed.data,baseline.data)
    assert poses['box-1'][:2] == pytest.approx((-3.,.5),abs=.026)
    tag = next(t for t in moved_tags if t['id']==42)
    assert (tag['x'],tag['y']) == pytest.approx((-3.,.5+layout['markers'][1]['x']),abs=.026)
    assert tag['normal_rad'] == pytest.approx(1.5*math.pi)
    box.update(x=-90.,y=0.)
    custom.write_text(yaml.safe_dump(layout))
    with pytest.raises(ValueError,match='map edge'):
        compose(custom)


def test_synthetic_marker_decodes_only_from_visible_side_with_clear_los():
    from sim_scene import BUNDLED, compose
    from sim_camera import MarkerCamera
    from tb4_mission.marker_geometry import detect_original_markers
    grid, start, _, tags = compose(BUNDLED/'layout.yaml')
    world = RecordedWorld(grid,start)
    width,height,k,_,_ = camera_calibration(BUNDLED,640)
    assert (width,height)==(640,480) and k[0]==pytest.approx(494.878125)
    def ids(markers):
        image = MarkerCamera(world,markers,width,height,k).image()
        return [i for i,_ in detect_original_markers(image)]
    assert ids(tags)==[817]
    assert ids([dict(tags[0],normal_rad=0.)])==[]
    world.odom[2] = math.pi
    assert ids(tags)==[]
    world.odom[2] = 0.
    x,y = grid.world_to_cell(1.,0.)
    world.cells[y-6:y+7,x]=100
    assert ids(tags)==[]


def test_truth_metrics_use_initial_frame_alignment():
    from sim_scene import BUNDLED, compose
    from sim_evaluation import alignment, map_scores
    g,_,_,_ = compose(BUNDLED/'layout.yaml')
    trace=np.array([[1.,2.,3.,.8],[2.,2.,3.,.8]])
    axes,offset=alignment(trace,np.array([[1.5,0.,0.,0.]]))
    assert offset==pytest.approx([2.,3.])
    assert axes[0,0]==pytest.approx(math.cos(.8))
    scores=map_scores(g,g,(np.eye(2),np.zeros(2)))
    assert scores['known_fraction']==scores['occupied_iou']==1.
