"""Use ROS launch itself to verify vendor activation never starts exploration."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip('yaml')
pytest.importorskip('launch_ros')
from launch import LaunchDescription, LaunchService
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mission_launch', ROOT / 'src/tb4_mission/launch/mission.launch.py')
mission_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mission_launch)


@pytest.mark.parametrize('name', ['slam.launch.py', 'nav2.launch.py', 'localization.launch.py'])
def test_vendor_autostart_is_true_and_parent_mission_stays_false(tmp_path, name):
    (tmp_path / 'launch').mkdir()
    receipt = tmp_path / 'vendor_autostart.txt'
    (tmp_path / 'launch' / name).write_text('''
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration

def record(context):
    Path(%r).write_text(LaunchConfiguration('autostart').perform(context))
    return []

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('autostart', default_value='false'),
        OpaqueFunction(function=record),
    ])
''' % str(receipt))
    parent_values = []
    def record_parent(context):
        parent_values.append(LaunchConfiguration('autostart').perform(context))
        return []
    service = LaunchService(argv=[])
    service.include_launch_description(LaunchDescription([
        DeclareLaunchArgument('autostart', default_value='false'),
        mission_launch.include_vendor(tmp_path, name, {}),
        OpaqueFunction(function=record_parent),
    ]))
    assert service.run() == 0
    assert receipt.read_text() == 'true'
    assert parent_values == ['false']


def test_mapping_launch_writes_profile_without_starting_ros_processes(tmp_path, monkeypatch):
    import math
    import yaml
    from launch import LaunchContext
    from launch.utilities import perform_substitutions
    monkeypatch.setenv('ROS_DISTRO', 'jazzy')
    installed_share = mission_launch.get_package_share_directory
    monkeypatch.setattr(mission_launch, 'get_package_share_directory',
                        lambda name: str(ROOT/'src/tb4_mission') if name == 'tb4_mission'
                        else installed_share(name))
    context = LaunchContext()
    description = mission_launch.generate_launch_description()
    for action in description.entities:
        if isinstance(action, DeclareLaunchArgument):
            context.launch_configurations[action.name] = perform_substitutions(context, action.default_value)
    context.launch_configurations.update(mode='explore', mapping_only='true',
                                         rviz='false', output_dir=str(tmp_path))
    # Construct launch actions only; no LaunchService.run(), sensors or robot.
    actions = mission_launch.launch_setup(context)
    assert actions
    nav = yaml.safe_load((tmp_path/'config/nav2.yaml').read_text())
    controller = nav['controller_server']['ros__parameters']
    assert controller['general_goal_checker']['yaw_goal_tolerance'] == math.pi
    assert not controller['FollowPath']['GoalAngleCritic']['enabled']
    assert not nav['planner_server']['ros__parameters']['GridBased']['allow_unknown']

    # Use the actual installed vendor tree; preserve all recovery/control nodes.
    import xml.etree.ElementTree as ET
    tree_path = Path(nav['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml'])
    assert tree_path == tmp_path/'config/navigation.xml'
    actual = ET.parse(tree_path).getroot()
    original = ET.parse(tmp_path/'config/navigation-original.xml').getroot()
    assert actual.find('.//BackUp') is None
    for parent in original.iter():
        for child in list(parent):
            if child.tag == 'BackUp':
                parent.remove(child)
    assert float(actual.find('.//RateController').get('hz')) == pytest.approx(1./3.)
    actual.find('.//RateController').set('hz', original.find('.//RateController').get('hz'))
    assert ET.tostring(actual) == ET.tostring(original)
    assert controller['controller_frequency'] == 20.0
    assert nav['collision_monitor']['ros__parameters']['FootprintApproach']['enabled']


@pytest.mark.parametrize('mode,mapping,markers,rviz,camera,expected', [
    ('slam','false','true','true','true',True),
    ('slam','false','true','true','false',False),
    ('explore','false','false','true','false',False),
    ('explore','false','false','true','true',True),
    ('explore','true','false','true','true',False),
    ('explore','false','false','false','true',False),
    ('slam','false','false','true','true',False),
])
def test_single_optional_rviz_camera_and_no_separate_rqt_process(
        tmp_path, monkeypatch, mode, mapping, markers, rviz, camera, expected):
    import yaml
    from launch import LaunchContext
    from launch.utilities import perform_substitutions
    from launch_ros.actions import Node
    monkeypatch.setenv('ROS_DISTRO', 'jazzy')
    installed_share = mission_launch.get_package_share_directory
    monkeypatch.setattr(mission_launch, 'get_package_share_directory',
                        lambda name: str(ROOT/'src/tb4_mission') if name == 'tb4_mission'
                        else installed_share(name))
    context = LaunchContext()
    for action in mission_launch.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            context.launch_configurations[action.name] = perform_substitutions(context, action.default_value)
    context.launch_configurations.update(mode=mode, mapping_only=mapping,
        marker_detection=markers, rviz=rviz, camera_view=camera,
        output_dir=str(tmp_path), image_topic='custom/image', map_frame='custom_map', scan_topic='custom/scan')
    actions = mission_launch.launch_setup(context)
    viewers = [a for a in actions if isinstance(a, Node) and a.node_package == 'rqt_image_view']
    assert not viewers
    if rviz == 'true':
        manager = yaml.safe_load((tmp_path/'config/mission.rviz').read_text())['Visualization Manager']
        pins = next(d for d in manager['Displays'] if d['Class'] == 'rviz_default_plugins/MarkerArray')
        assert pins['Enabled'] and pins['Topic']['Value'] == '/mission/markers'
        images = [d for d in manager['Displays'] if d['Class'] == 'rviz_default_plugins/Image']
        assert sum(d['Enabled'] for d in images) == int(expected)
        assert manager['Global Options']['Frame Rate'] == (30 if expected else 10)
        raw = next(d for d in images if d['Name'] == 'Camera Raw')
        assert not raw['Enabled'] and raw['Topic']['Value'] == '/custom/image'
        assert manager['Global Options']['Fixed Frame'] == 'custom_map'
        assert next(d for d in manager['Displays'] if d['Name'] == 'LiDAR')['Topic']['Value'] == '/custom/scan'
    else:
        assert not [a for a in actions if isinstance(a, Node) and a.node_package == 'rviz2']


def test_surface_profile_adds_a_wave_controller_to_nav2(tmp_path, monkeypatch):
    import yaml
    from launch import LaunchContext
    from launch.events.process import ProcessExited
    from launch.utilities import perform_substitutions
    from launch_ros.actions import Node

    monkeypatch.setenv('ROS_DISTRO', 'jazzy')
    share = mission_launch.get_package_share_directory
    monkeypatch.setattr(mission_launch, 'get_package_share_directory',
                        lambda name: str(ROOT/'src/tb4_mission') if name == 'tb4_mission' else share(name))
    nodes = {}

    def capture_node(**kwargs):
        nodes[kwargs['name']] = kwargs
        return Node(**kwargs)

    monkeypatch.setattr(mission_launch, 'Node', capture_node)
    context = LaunchContext()
    for action in mission_launch.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            context.launch_configurations[action.name] = perform_substitutions(context, action.default_value)
    context.launch_configurations.update(mode='explore', rviz='true', surface_view='true',
                                         output_dir=str(tmp_path/'surface'))
    mission_launch.launch_setup(context)
    profile = tmp_path/'surface/config/surface_nav.yaml'
    assert str(profile) in nodes['explorer']['parameters']
    assert nodes['explorer']['parameters'][-1]['approach_markers'] is False
    assert nodes['marker_detector']['parameters'][-1]['verify_on_arrival'] is False
    params = yaml.safe_load(profile.read_text())['explorer']['ros__parameters']
    assert params['surface_view'] and params['preferred_goal_distance'] == 1.75
    context.launch_configurations.update(surface_view='false', output_dir=str(tmp_path/'baseline'))
    mission_launch.launch_setup(context)
    assert not (tmp_path/'baseline/config/surface_nav.yaml').exists()
    assert str(profile) not in nodes['explorer']['parameters']
    assert nodes['explorer']['parameters'][-1]['approach_markers'] is False
    assert nodes['marker_detector']['parameters'][-1]['verify_on_arrival'] is False
    for path, enabled in [('baseline', False), ('surface', True)]:
        rviz = yaml.safe_load((tmp_path/path/'config/mission.rviz').read_text())
        wave = next(d for d in rviz['Visualization Manager']['Displays'] if d['Name'] == 'Surface Exploration Path')
        assert wave['Enabled'] == enabled and wave['Topic']['Value'] == '/mission/wave_path'
    def nav2(path):
        config = yaml.safe_load((tmp_path/path/'config/nav2.yaml').read_text())
        config['bt_navigator']['ros__parameters'].pop('default_nav_to_pose_bt_xml')
        return config
    surface = nav2('surface')
    controllers = surface['controller_server']['ros__parameters']
    assert controllers['controller_plugins'].pop() == 'SurfaceWave'
    wave_controller = controllers.pop('SurfaceWave')
    assert wave_controller['use_collision_detection'] and not wave_controller['allow_reversing']
    assert nav2('baseline') == surface
    context.launch_configurations.update(visual_coverage='true', target_count='32',
                                         output_dir=str(tmp_path/'visual'))
    mission_launch.launch_setup(context)
    assert nodes['explorer']['parameters'][-1]['visual_coverage'] is True
    assert {'target_count': 32} in nodes['explorer']['parameters']
    assert nodes['marker_detector']['parameters'][-1]['verify_on_arrival'] is False
    assert nav2('baseline') == nav2('visual')
    rviz = yaml.safe_load((tmp_path/'visual/config/mission.rviz').read_text())
    displays = {d['Name']: d for d in rviz['Visualization Manager']['Displays']}
    assert displays['Visual Coverage']['Enabled']
    assert not displays['Surface Exploration Path']['Enabled']
    context.launch_configurations['visual_coverage'] = 'false'
    context.launch_configurations.update(right_wall='true', camera_view='true', camera_calibration_scale='0.96',
                                         output_dir=str(tmp_path/'right_wall'))
    actions = mission_launch.launch_setup(context)
    assert nodes['explorer']['parameters'][-1]['right_wall'] is True
    assert nodes['explorer']['parameters'][-1]['camera_calibration_scale'] == .96
    assert nodes['marker_detector']['parameters'][-1]['camera_calibration_scale'] == .96
    profile = tmp_path/'right_wall/config/right_wall.yaml'
    assert str(profile) in nodes['explorer']['parameters']
    wall_profile = yaml.safe_load(profile.read_text())['explorer']['ros__parameters']
    assert wall_profile['stop_on_target_count'] is False
    assert wall_profile['wall_approach_distance_m'] == 1.05
    assert wall_profile['wall_follow_speed_m_s'] == .18
    assert wall_profile['wall_straight_follow_speed_m_s'] == .23
    assert wall_profile['wall_max_turn_rad_s'] == .34
    assert wall_profile['wall_inspection_turn_rad_s'] == .46
    assert wall_profile['wall_min_distance_m'] == .80
    assert wall_profile['wall_max_distance_m'] == .92
    assert wall_profile['wall_target_distance_m'] == .86
    assert wall_profile['wall_corner_standoff_m'] == .68
    assert wall_profile['wall_protrusion_standoff_m'] == .78
    assert wall_profile['wall_outside_min_distance_m'] == .58
    assert wall_profile['wall_outside_max_distance_m'] == .66
    assert wall_profile['wall_corner_distance_m'] == .92
    assert wall_profile['wall_front_arc_start_distance_m'] == .96
    assert wall_profile['wall_search_max_deg'] == 110.
    assert nodes['marker_detector']['parameters'][-1]['verify_on_arrival'] is False
    assert nodes['marker_camera']['arguments'] == ['/mission/marker_image']
    viewer = next(a for a in actions if isinstance(a, Node) and a.node_package == 'rqt_image_view')
    handler = actions[0].event_handler
    closed = ProcessExited(action=viewer, name='marker_camera', cmd=[], cwd=None, env=None, pid=123, returncode=0)
    assert not handler.handle(closed, context)
    assert not (tmp_path/'right_wall/failure.json').exists()
    rviz = yaml.safe_load((tmp_path/'right_wall/config/mission.rviz').read_text())
    detection = next(d for d in rviz['Visualization Manager']['Displays'] if d['Name'] == 'ArUco Detection')
    assert not detection['Enabled']
    assert nav2('right_wall') == nav2('baseline')
    context.launch_configurations.update(rviz='false', output_dir=str(tmp_path/'right_wall_headless'))
    actions = mission_launch.launch_setup(context)
    assert not [a for a in actions if isinstance(a, Node) and a.node_package == 'rqt_image_view']
    context.launch_configurations.update(right_wall='false', straight_wall='true', output_dir=str(tmp_path/'straight'))
    mission_launch.launch_setup(context)
    parameters = nodes['explorer']['parameters']
    profiles = [str(tmp_path/'straight/config'/name) for name in ('right_wall.yaml', 'right_wall_1m.yaml')]
    assert parameters.index(profiles[0]) < parameters.index(profiles[1])
    overlay = yaml.safe_load(Path(profiles[1]).read_text())['explorer']['ros__parameters']
    assert overlay['straight_wall']
    assert overlay['wall_min_distance_m'] == .90
    assert overlay['wall_target_distance_m'] == .95
    assert overlay['wall_detection_range_m'] == 2.50
    assert overlay['box_wall_range_m'] == 8.
    assert overlay['wall_max_distance_m'] == 1.
    assert parameters[-1]['right_wall']
    context.launch_configurations.update(straight_wall='false', right_wall='false')
    context.launch_configurations.update(approach_markers='true', output_dir=str(tmp_path/'approach'))
    mission_launch.launch_setup(context)
    assert nodes['explorer']['parameters'][-1]['approach_markers'] is True
    assert nodes['marker_detector']['parameters'][-1]['verify_on_arrival'] is True


@pytest.mark.parametrize('simulated,path_only,marker_mode', [
    (True, False, None), (False, False, None), (True, True, None), (False, True, None),
    (True, True, 'marker'), (True, True, 'marker-paired'), (True, True, 'marker-look'),
    (True, True, 'slam-tour')])
def test_saved_world_starts_fresh_slam_and_routes_final_velocity(
        tmp_path, monkeypatch, simulated, path_only, marker_mode):
    import yaml
    from launch import LaunchContext
    from launch.actions import GroupAction
    from launch.utilities import perform_substitutions
    from launch_ros.actions import Node, SetRemap

    monkeypatch.setenv('ROS_DISTRO', 'jazzy')
    vendor_share = mission_launch.get_package_share_directory
    monkeypatch.setattr(mission_launch, 'get_package_share_directory',
                        lambda name: str(ROOT/'src/tb4_mission') if name == 'tb4_mission' else vendor_share(name))
    context = LaunchContext()
    for action in mission_launch.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            context.launch_configurations[action.name] = perform_substitutions(context, action.default_value)
    context.launch_configurations.update(mode='explore', straight_wall='true', output_dir=str(tmp_path),
                                         simulated_base=str(simulated).lower(), rviz='true',
                                         use_sim_time=str(path_only).lower(),
                                         path_only=str(path_only).lower(),
                                         survey_min_deg='85' if path_only else '45')
    if marker_mode:
        context.launch_configurations.update(diagonal_tour='true', marker_cost='true',
                                             box_evidence=str(marker_mode in ('marker-look', 'slam-tour')).lower(),
                                             box_wall_fallback=str(marker_mode in ('marker-look', 'slam-tour')).lower(),
                                             slam_tour=str(marker_mode == 'slam-tour').lower(),
                                             route_look=str(marker_mode == 'marker-look').lower(),
                                             marker_keep_near=str(marker_mode == 'marker-paired').lower())
    if path_only and not simulated:
        with pytest.raises(ValueError, match='path_only'):
            mission_launch.launch_setup(context)
        return
    context.launch_configurations['wall_faces'] = 'true'
    if marker_mode != 'slam-tour':
        with pytest.raises(ValueError, match='wall_faces'):
            mission_launch.launch_setup(context)
    else:
        mission_launch.launch_setup(context)
        context.launch_configurations['compact_survey'] = 'true'
        with pytest.raises(ValueError, match='wall_faces'):
            mission_launch.launch_setup(context)
    context.launch_configurations['wall_faces'] = 'false'
    context.launch_configurations['compact_survey'] = 'true'
    if marker_mode != 'slam-tour':
        with pytest.raises(ValueError, match='compact_survey'):
            mission_launch.launch_setup(context)
        context.launch_configurations['compact_survey'] = 'false'
    if not path_only:
        context.launch_configurations['box_wall_fallback'] = 'true'
        with pytest.raises(ValueError, match='box_wall_fallback requires box_evidence'):
            mission_launch.launch_setup(context)
        context.launch_configurations['box_wall_fallback'] = 'false'
        context.launch_configurations['box_evidence'] = 'true'
        with pytest.raises(ValueError, match='box_evidence requires path_only'):
            mission_launch.launch_setup(context)
        context.launch_configurations['box_evidence'] = 'false'
    actions = mission_launch.launch_setup(context)
    has_detector = any(isinstance(a, Node) and a.node_package == 'tb4_mission'
                       and 'marker_detector' in str(a.node_executable) for a in actions)
    assert has_detector == (not path_only)
    config = tmp_path/'config'
    slam = yaml.safe_load((config/'slam.yaml').read_text())['slam_toolbox']['ros__parameters']
    assert slam['mode'] == 'mapping' and not slam['map_file_name']
    # The installed vendor launch overwrites map_name. Verify the remaps that
    # actually reach its group and that simulated scans still use pose-graph SLAM.
    assert slam['use_scan_matching'] and slam['do_loop_closing']
    for group in (a for a in actions if isinstance(a, GroupAction)):
        for action in group.get_sub_entities():
            if isinstance(action, SetRemap):
                action.execute(context)
    remaps = context.launch_configurations.get('ros_remaps', [])
    assert (('/map', '/karto_map') in remaps) == simulated
    assert (('/map_metadata', '/karto_map_metadata') in remaps) == simulated
    params = yaml.safe_load((config/'nav2.yaml').read_text())
    global_map = params['global_costmap']['global_costmap']['ros__parameters']
    assert (global_map.get('initial_transform_timeout') == 12.) == (simulated and path_only)
    nav = params['collision_monitor']['ros__parameters']
    assert nav['cmd_vel_out_topic'] == ('/tb4_sim/base_command' if simulated else 'cmd_vel')
    displays = yaml.safe_load((config/'mission.rviz').read_text())['Visualization Manager']['Displays']
    assert any(d.get('Topic', {}).get('Value') == '/tb4_sim/estimates' for d in displays) == simulated
    if simulated:
        assert not any(isinstance(a, Node) and a.node_package == 'rqt_image_view' for a in actions)
    if not path_only:
        context.launch_configurations['match_robot'] = 'true'
        if not simulated:
            with pytest.raises(ValueError, match='match_robot requires simulated_base'):
                mission_launch.launch_setup(context)
            return
        node_options = {}
        def capture_node(**kwargs):
            node_options[kwargs['name']] = kwargs
            return Node(**kwargs)
        monkeypatch.setattr(mission_launch, 'Node', capture_node)
        mission_launch.launch_setup(context)
        assert 'karto_grid' not in node_options
        flags = node_options['explorer']['parameters'][-1]
        assert flags['right_wall'] and not flags['survey_wall_on_lap'] and not flags['box_require_four_faces']
        slam = yaml.safe_load((config/'slam.yaml').read_text())['slam_toolbox']['ros__parameters']
        assert slam['use_scan_barycenter'] and slam['minimum_time_interval'] == .5
        nav = yaml.safe_load((config/'nav2.yaml').read_text())['collision_monitor']['ros__parameters']
        assert nav['cmd_vel_out_topic'] == '/tb4_sim/base_command'


def test_robot_wall_faces_cli_keeps_live_topics_and_camera_frames(tmp_path, monkeypatch):
    import shlex
    import subprocess
    import yaml
    from launch import LaunchContext
    from launch.utilities import perform_substitutions
    from launch_ros.actions import Node

    monkeypatch.setenv('ROS_DISTRO', 'jazzy')
    monkeypatch.setenv('TB4_CONFIG', str(ROOT/'config/robot.env.example'))
    dry = subprocess.check_output([str(ROOT/'start.sh'), 'explore', '--wall-faces', '--no-rviz',
                                   '--dry-run'], cwd=tmp_path, text=True)
    command = shlex.split(dry.splitlines()[-1])
    assert command[:4] == ['ros2', 'launch', 'tb4_mission', 'mission.launch.py']
    context = LaunchContext()
    for action in mission_launch.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument):
            context.launch_configurations[action.name] = perform_substitutions(context, action.default_value)
    context.launch_configurations.update(dict(arg.split(':=',1) for arg in command[4:]))
    context.launch_configurations.update(output_dir=str(tmp_path), image_topic='robot/rgb',
                                         camera_info_topic='robot/info', scan_topic='robot/scan')
    share = mission_launch.get_package_share_directory
    monkeypatch.setattr(mission_launch, 'get_package_share_directory',
                        lambda name: str(ROOT/'src/tb4_mission') if name == 'tb4_mission' else share(name))
    nodes = {}

    def capture(**kwargs):
        nodes[kwargs['name']] = kwargs['parameters']
        return Node(**kwargs)

    monkeypatch.setattr(mission_launch, 'Node', capture)
    mission_launch.launch_setup(context)
    assert 'karto_grid' not in nodes
    assert nodes['marker_detector'][-1]['image_topic'] == 'robot/rgb'
    assert nodes['marker_detector'][-1]['verify_on_arrival'] is False
    params = {}
    for overlay in nodes['explorer']:
        if isinstance(overlay, str):
            overlay = yaml.safe_load(Path(overlay).read_text())['explorer']['ros__parameters']
        params.update(overlay)
    for name in ('autostart', 'right_wall', 'straight_wall', 'inspect_boxes_beside_wall',
                 'survey_wall_on_lap', 'wall_faces', 'box_require_four_faces', 'box_evidence',
                 'box_wall_fallback', 'diagonal_tour', 'marker_cost', 'slam_tour'):
        assert params[name] is True, name
    assert not any(params[k] for k in ('use_sim_time', 'path_only', 'stop_on_target_count'))
    assert params.get('simulation_clock', False) is False
    assert params['camera_info_topic'] == 'robot/info'
    assert params['scan_topic'] == '/robot/scan'
    assert '/tb4_sim/' not in (tmp_path/'config/nav2.yaml').read_text()
    for key, value in [('use_sim_time','true'), ('resume_boxes',str(tmp_path)), ('simulated_base','true')]:
        with monkeypatch.context() as check:
            check.setitem(context.launch_configurations, key, value)
            with pytest.raises(ValueError, match='wall_faces'):
                mission_launch.launch_setup(context)
