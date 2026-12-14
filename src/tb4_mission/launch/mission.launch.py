"""TurtleBot4 Jazzy: installed vendor stack plus assignment mission nodes."""
from datetime import datetime
import json
import math
import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import get_logger
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap
from tb4_mission.launch_config import nav2_parameters, replace_frames, slam_parameters, replanning_tree


def include_vendor(vendor, name, arguments):
    # The mission's autostart controls exploration only. Each vendor lifecycle stack
    # must activate independently, including when mission autostart is false.
    vendor_arguments = dict(arguments, autostart='true')
    return GroupAction(scoped=True, actions=[
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(vendor / 'launch' / name)),
                                 launch_arguments=vendor_arguments.items()),
    ])


def launch_setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)
    if os.environ.get('ROS_DISTRO') != 'jazzy':
        raise RuntimeError('This project requires ROS 2 Jazzy (Ubuntu 24.04)')
    logger = get_logger('tb4_mission')
    mode = value('mode')
    mapping_only = value('mapping_only') == 'true'
    surface_view = value('surface_view') == 'true'
    visual_coverage = value('visual_coverage') == 'true'
    straight_wall = LaunchConfiguration('straight_wall', default='false').perform(context) == 'true'
    resume = LaunchConfiguration('resume_boxes', default='').perform(context)
    initial = LaunchConfiguration('initial_pose', default='').perform(context)
    if initial and not resume:
        raise ValueError('An explicit initial pose requires a saved box inspection map')
    restart = LaunchConfiguration('restart_boxes', default='false').perform(context) == 'true'
    if restart and not resume:
        raise ValueError('Restarting box inspection requires a saved run directory')
    straight_wall = straight_wall or bool(resume)
    right_wall = straight_wall or value('right_wall') == 'true'
    target_count_override = value('target_count')
    target_profile = {}
    if target_count_override:
        try:
            target_count = int(target_count_override)
        except ValueError as exc:
            raise ValueError('target_count must be an integer from 1 to 1024') from exc
        if mode != 'explore' or mapping_only or not 1 <= target_count <= 1024:
            raise ValueError('target_count requires explore with markers and an integer from 1 to 1024')
        target_profile['target_count'] = target_count
    approach_markers = mode == 'explore' and not mapping_only and value('approach_markers') == 'true'
    if surface_view and (mode != 'explore' or mapping_only):
        raise ValueError('surface_view requires explore with marker detection')
    if visual_coverage and (mode != 'explore' or mapping_only or surface_view or approach_markers):
        raise ValueError('visual_coverage requires explore with passive marker detection and standard Nav2')
    if right_wall and (mode != 'explore' or mapping_only or surface_view or visual_coverage or approach_markers):
        raise ValueError('right_wall requires explore with passive marker detection')
    simulated = value('use_sim_time') == 'true'
    simulated_base = LaunchConfiguration('simulated_base', default='false').perform(context) == 'true'
    match_robot = LaunchConfiguration('match_robot', default='false').perform(context) == 'true'
    if match_robot and not simulated_base:
        raise ValueError('match_robot requires simulated_base')
    path_only = LaunchConfiguration('path_only', default='false').perform(context) == 'true'
    diagonal_tour = LaunchConfiguration('diagonal_tour', default='false').perform(context) == 'true'
    marker_cost = LaunchConfiguration('marker_cost', default='false').perform(context) == 'true'
    marker_keep_near = LaunchConfiguration('marker_keep_near', default='false').perform(context) == 'true'
    route_look = LaunchConfiguration('route_look', default='false').perform(context) == 'true'
    slam_tour = LaunchConfiguration('slam_tour', default='false').perform(context) == 'true'
    compact_survey = LaunchConfiguration('compact_survey', default='false').perform(context) == 'true'
    wall_faces = LaunchConfiguration('wall_faces', default='false').perform(context) == 'true'
    # The physical profile keeps the detector, camera timestamps and normal Nav2 topics.
    robot_survey = (wall_faces and straight_wall and not (simulated_base or simulated or path_only or
                    resume or route_look or marker_keep_near or target_count_override))
    if wall_faces and (not (path_only or robot_survey) or not slam_tour or compact_survey):
        raise ValueError('wall_faces requires a fresh straight-wall SLAM tour without compact_survey')
    if compact_survey and not (path_only and slam_tour):
        raise ValueError('compact_survey requires a path-only SLAM tour')
    if slam_tour and not marker_cost:
        raise ValueError('slam_tour requires marker_cost')
    box_evidence = value('box_evidence') == 'true'
    box_wall_fallback = value('box_wall_fallback') == 'true'
    if box_wall_fallback and not box_evidence:
        raise ValueError('box_wall_fallback requires box_evidence')
    if box_evidence and not (path_only or robot_survey):
        raise ValueError('box_evidence requires path_only')
    if route_look and not marker_cost:
        raise ValueError('route_look requires marker_cost')
    if marker_keep_near and not marker_cost:
        raise ValueError('marker_keep_near requires marker_cost')
    if marker_cost and not diagonal_tour:
        raise ValueError('marker_cost requires diagonal_tour')
    if diagonal_tour and not (path_only or robot_survey):
        raise ValueError('diagonal_tour requires path_only')
    if path_only and not (simulated_base and straight_wall and not resume):
        raise ValueError('path_only requires a fresh simulated straight-wall mission')
    survey_min_deg = int(LaunchConfiguration('survey_min_deg', default='45').perform(context))
    if survey_min_deg not in (45, 65, 85, 105) or (not path_only and survey_min_deg != 45):
        raise ValueError('custom survey_min_deg requires path_only and a supported angle')
    package = Path(get_package_share_directory('tb4_mission'))
    vendor = Path(get_package_share_directory('turtlebot4_navigation'))
    output = Path(value('output_dir')).expanduser().resolve()
    resume_params = {}
    if resume:
        from tb4_mission.box_resume import saved_boxes
        source = Path(resume).expanduser().resolve()
        if source == output:
            raise ValueError('Resume output must differ from the source run')
        saved_boxes(source, value('map_frame'), restart=restart, require_four_faces=simulated_base)
        resume_params['resume_boxes'] = str(source)
    config_dir = output / 'config'
    config_dir.mkdir(parents=True, exist_ok=True)
    frames = dict(map_frame=value('map_frame'), odom_frame=value('odom_frame'), base_frame=value('base_frame'))
    scan = '/' + value('scan_topic').lstrip('/')
    shared = dict(use_sim_time=simulated, output_dir=str(output), scan_topic=scan, **frames)
    if simulated and simulated_base:
        shared['simulation_clock'] = True
    calibration_scale = float(value('camera_calibration_scale'))
    if not math.isfinite(calibration_scale) or calibration_scale <= 0.0:
        raise ValueError('camera_calibration_scale must be finite and positive')
    camera = dict(camera_info_topic=value('camera_info_topic'), camera_calibration_scale=calibration_scale)
    actions = []

    def read_config(name):
        with (vendor / 'config' / name).open() as stream:
            return yaml.safe_load(stream)

    def save_config(name, data):
        target = config_dir / name
        target.write_text(yaml.safe_dump(data, sort_keys=False))
        return str(target)

    def include(name, arguments):
        return include_vendor(vendor, name, arguments)

    if mode in ('slam', 'explore') and not resume:
        slam = slam_parameters(read_config('slam.yaml'), odom_frame=value('slam_odom_frame'),
                               map_frame=frames['map_frame'], base_frame=frames['base_frame'],
                               scan_topic=scan)
        slam_remaps = [SetRemap(src='/scan', dst=scan)]
        if simulated_base and not match_robot:
            # The planar simulator reports wheel odometry without slip. Retain scan
            # matching, with a narrow local search prior for these synchronized scans.
            slam['slam_toolbox']['ros__parameters'].update(
                minimum_time_interval=.2, correlation_search_space_dimension=.1,
                correlation_search_space_resolution=.025,
                correlation_search_space_smear_deviation=.05, coarse_search_angle_offset=.08,
                coarse_angle_resolution=.04, fine_search_angle_offset=.02,
                use_scan_barycenter=False, link_scan_maximum_distance=.75,
                loop_search_space_dimension=.4, distance_variance_penalty=.0001,
                angle_variance_penalty=.0001, minimum_distance_penalty=.1,
                minimum_angle_penalty=.1, use_response_expansion=False)
            actions.append(Node(package='tb4_mission', executable='karto_grid', name='karto_grid',
                                parameters=[{'use_sim_time': simulated}], output='screen'))
            # turtlebot4_navigation rewrites map_name inside its included launch.
            slam_remaps.extend([SetRemap(src='/map', dst='/karto_map'),
                                SetRemap(src='/map_metadata', dst='/karto_map_metadata')])
        actions.extend([
            Node(package='tb4_mission', executable='origin_anchor', name='origin_anchor',
                 parameters=[{'use_sim_time': simulated, 'odom_frame': frames['odom_frame'],
                              'base_frame': frames['base_frame'], 'anchor_frame': value('slam_odom_frame')}], output='screen'),
            GroupAction([*slam_remaps,
                         include('slam.launch.py', {'sync': 'false', 'params': save_config('slam.yaml', slam),
                                                   'use_sim_time': value('use_sim_time')})]),
        ])
    else:
        map_path = source / 'map.yaml' if resume else Path(value('map')).expanduser()
        if not map_path.is_absolute() or not map_path.is_file():
            raise ValueError('navigate requires map:=/absolute/path/to/map.yaml')
        localization = read_config('localization.yaml')
        replace_frames(localization, **frames)
        localization['amcl']['ros__parameters']['scan_topic'] = scan
        if resume:
            from tb4_mission.box_resume import saved_robot_pose
            manual = LaunchConfiguration('manual_pose', default='false').perform(context) == 'true'
            if initial:
                coordinates = [float(v) for v in initial.split(',')]
                if manual or len(coordinates) != 3 or not all(map(math.isfinite, coordinates)):
                    raise ValueError('Specify either manual_pose or a finite initial_pose x,y,yaw')
                pose = dict(zip(('x', 'y', 'yaw'), coordinates))
            else:
                pose = None if manual else saved_robot_pose(source, frames['map_frame'], frames['base_frame'])
            amcl = localization['amcl']['ros__parameters']
            amcl.update(set_initial_pose=pose is not None, always_reset_initial_pose=True, update_min_d=.04)
            if pose is not None:
                amcl['initial_pose'] = dict(**pose, z=0.)
                logger.info(f"Initial robot pose x={pose['x']:.2f}, y={pose['y']:.2f}, yaw={pose['yaw']:.3f}")
            else:
                logger.info('Set the robot position and heading with 2D Pose Estimate in RViz.')
        localization.setdefault('map_server', {}).setdefault('ros__parameters', {})['frame_id'] = frames['map_frame']
        actions.append(include('localization.launch.py', {'map': str(map_path),
                       'params': save_config('localization.yaml', localization), 'use_sim_time': value('use_sim_time')}))

    if mode in ('explore', 'navigate'):
        nav = nav2_parameters(read_config('nav2.yaml'), linear=float(value('max_linear_speed')),
                              angular=float(value('max_angular_speed')), radius=float(value('robot_radius')),
                              inflation=float(value('inflation_radius')), scan_topic=scan,
                              mapping_only=mapping_only, surface_view=surface_view, **frames)
        if simulated_base:
            nav['collision_monitor']['ros__parameters']['cmd_vel_out_topic'] = '/tb4_sim/base_command'
            if simulated:
                # The first SLAM transform can arrive after Nav2's 3 s
                # activation timeout when multiple VM jobs are starting.
                nav['global_costmap']['global_costmap']['ros__parameters']['initial_transform_timeout'] = 12.0
                # Jazzy velocity_smoother uses a wall timer. The virtual simulator
                # supplies its time-stepped ramp to the same collision monitor.
                nav['collision_monitor']['ros__parameters']['cmd_vel_in_topic'] = '/tb4_sim/smoothed'
        if resume:
            # The resume localization probe returns along its short approach.
            nav['velocity_smoother']['ros__parameters']['min_velocity'][0] = -.05
        navigator = nav.setdefault('bt_navigator', {}).setdefault('ros__parameters', {})
        tree_name = 'default_nav_to_pose_bt_xml'
        original_tree = navigator.get(tree_name)
        if not original_tree:
            original_tree = str(Path(get_package_share_directory('nav2_bt_navigator')) /
                                'behavior_trees/navigate_to_pose_w_replanning_and_recovery.xml')
        original_xml = Path(original_tree).read_text()
        (config_dir / 'navigation-original.xml').write_text(original_xml)
        tree_path = config_dir / 'navigation.xml'
        tree_path.write_text(replanning_tree(original_xml, float(value('path_replan_interval_sec')),
                                             forward_only=True))
        navigator[tree_name] = str(tree_path)
        actions.append(Node(package='tb4_mission', executable='velocity_logger',
                            remappings=[('cmd_vel', '/tb4_sim/base_command')] if simulated_base else [],
                            name='velocity_logger', parameters=[{
                                'use_sim_time': simulated, 'simulation_clock': simulated and simulated_base,
                                'output_dir': str(output),
                                'scan_topic': scan, **frames}],
                            output='screen'))
        actions.append(include('nav2.launch.py', {'params_file': save_config('nav2.yaml', nav),
                                                  'use_sim_time': value('use_sim_time')}))
    markers_enabled = (mode == 'explore' and not mapping_only) or value('marker_detection') == 'true'
    marker_window = None
    markers_enabled = markers_enabled and not path_only
    if markers_enabled:
        actions.append(Node(package='tb4_mission', executable='marker_detector', name='marker_detector',
                            parameters=[str(package / 'config' / 'mission.yaml'), shared,
                                        {**camera, **({} if restart else resume_params), 'image_topic': value('image_topic'),
                                         'verify_on_arrival': approach_markers}],
                            output='screen'))
    if mode == 'explore':
        explorer_config = [str(package / 'config' / 'mission.yaml')]
        if surface_view or right_wall:
            profile = package / 'config' / ('right_wall.yaml' if right_wall else 'surface_nav.yaml')
            applied_profile = config_dir / profile.name
            applied_profile.write_text(profile.read_text())
            explorer_config.append(str(applied_profile))
        if straight_wall:
            profile = package / 'config' / 'right_wall_1m.yaml'
            applied_profile = config_dir / profile.name
            applied_profile.write_text(profile.read_text())
            explorer_config.append(str(applied_profile))
        mapping_profile = ({'planning_interval_sec': 0.4, 'progress_timeout_sec': 15.0,
                            'blacklist_ttl_sec': 12.0, 'scan_after_goal': False,
                            'mapping_linear_speed': float(value('max_linear_speed')),
                            'mapping_angular_speed': float(value('max_angular_speed'))}
                           if mapping_only else {})
        # Explorer waits for live map, scan, TF, perception heartbeat and Nav2 lifecycle.
        actions.append(Node(package='tb4_mission', executable='explorer', name='explorer',
                            parameters=[*explorer_config, shared,
                                        mapping_profile, target_profile,
                                        {'autostart': value('autostart') == 'true',
                                         'box_require_four_faces': (simulated_base and not match_robot) or robot_survey, 'box_evidence': box_evidence,
                                         'box_wall_fallback': box_wall_fallback,
                                         'compact_survey': compact_survey, 'wall_faces': wall_faces,
                                         'path_only': path_only, 'diagonal_tour': diagonal_tour, 'marker_cost': marker_cost,
                                         'slam_tour': slam_tour, 'route_look': route_look, 'marker_keep_near': marker_keep_near, 'survey_min_deg': survey_min_deg,
                                         'survey_wall_on_lap': ((simulated_base and not match_robot) or robot_survey) and straight_wall,
                                         'mapping_only': mapping_only,
                                         'visual_coverage': visual_coverage,
                                         'right_wall': right_wall,
                                         'restart_boxes': restart,
                                         **camera, **resume_params,
                                         'approach_markers': approach_markers,
                                         'mapping_linear_speed': float(value('max_linear_speed')),
                                         'mapping_angular_speed': float(value('max_angular_speed')),
                                         'robot_radius': float(value('robot_radius'))}], output='screen'))
    if value('rviz') == 'true':
        if right_wall and not simulated_base:
            try:
                get_package_share_directory('rqt_image_view')
            except PackageNotFoundError:
                logger.warning('ArUco camera window requires ros-jazzy-rqt-image-view.')
            else:
                marker_window = Node(package='rqt_image_view', executable='rqt_image_view', name='marker_camera',
                                     arguments=['/mission/marker_image'], output='screen')
                actions.append(marker_window)
        rviz_config = yaml.safe_load((package / 'config' / 'mission.rviz').read_text())
        manager = rviz_config['Visualization Manager']
        manager['Global Options']['Fixed Frame'] = frames['map_frame']
        if simulated_base:
            manager['Displays'].append({'Class': 'rviz_default_plugins/MarkerArray',
                                        'Name': 'Simulated robot, path and box estimates', 'Enabled': True,
                                        'Topic': {'Value': '/tb4_sim/estimates', 'Depth': 1,
                                                  'Reliability Policy': 'Reliable', 'Durability Policy': 'Transient Local'}})
        for display in manager['Displays']:
            if display['Name'] == 'Camera Raw':
                display['Enabled'] = False
                display['Topic']['Value'] = '/' + value('image_topic').lstrip('/').removesuffix('/compressed')
            elif display['Name'] == 'ArUco Detection':
                display['Enabled'] = markers_enabled and marker_window is None and value('camera_view') == 'true'
                if display['Enabled']:
                    manager['Global Options']['Frame Rate'] = 30
            elif display['Name'] == 'Navigation Path' and straight_wall:
                display['Topic']['Value'] = '/mission/box_path'
            elif display['Name'] == 'Surface Exploration Path':
                display['Enabled'] = surface_view
            elif display['Name'] == 'Visual Coverage':
                display['Enabled'] = visual_coverage or right_wall
            elif display['Name'] == 'LiDAR':
                display['Topic']['Value'] = scan
        rviz_path = config_dir / 'mission.rviz'
        rviz_path.write_text(yaml.safe_dump(rviz_config, sort_keys=False))
        actions.append(Node(package='rviz2', executable='rviz2', name='mission_rviz',
                            arguments=['-d', str(rviz_path)], parameters=[{'use_sim_time': simulated}], output='screen'))

    def process_exit(event, _context):
        if _context.is_shutdown:
            return []
        if event.action is marker_window:
            if event.returncode:
                logger.warning(f'ArUco camera window exited ({event.returncode}).')
            return []
        (output / 'failure.json').write_text(json.dumps({'returncode': event.returncode, 'reason': 'A ROS process exited unexpectedly'}))
        return [EmitEvent(event=Shutdown(reason=f'Process exited ({event.returncode}); shutting down whole mission'))]
    # Includes vendor nodes: a crash/normal unexpected exit cannot leave navigation running.
    return [RegisterEventHandler(OnProcessExit(on_exit=process_exit)), *actions]


def generate_launch_description():
    defaults = {
        'mode': 'explore', 'map': '', 'resume_boxes': '', 'restart_boxes': 'false', 'manual_pose': 'false', 'initial_pose': '',
        'output_dir': str(Path.home() / 'tb4-runs' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')),
        'autostart': 'false', 'rviz': 'true', 'use_sim_time': 'false', 'marker_detection': 'false',
        'mapping_only': 'false', 'camera_view': 'false', 'surface_view': 'false', 'simulated_base': 'false', 'match_robot': 'false', 'path_only': 'false', 'diagonal_tour': 'false', 'marker_cost': 'false',
        'wall_faces': 'false', 'compact_survey': 'false', 'box_wall_fallback': 'false', 'box_evidence': 'false', 'slam_tour': 'false', 'route_look': 'false', 'marker_keep_near': 'false', 'survey_min_deg': '45',
        'visual_coverage': 'false', 'right_wall': 'false', 'straight_wall': 'false', 'approach_markers': 'false', 'target_count': '',
        'image_topic': 'oakd/rgb/preview/image_raw', 'camera_info_topic': 'oakd/rgb/preview/camera_info',
        'camera_calibration_scale': '1.0',
        'scan_topic': 'scan', 'map_frame': 'map', 'odom_frame': 'odom', 'base_frame': 'base_link',
        'slam_odom_frame': 'mission_odom', 'max_linear_speed': '0.20', 'max_angular_speed': '0.60',
        'path_replan_interval_sec': '3.0',
        'robot_radius': '0.22', 'inflation_radius': '0.45',
    }
    arguments = []
    for name, default in defaults.items():
        choices = ['slam', 'explore', 'navigate'] if name == 'mode' else None
        if name in ('autostart', 'rviz', 'use_sim_time', 'marker_detection', 'mapping_only', 'camera_view',
                    'surface_view', 'visual_coverage', 'right_wall', 'straight_wall', 'approach_markers', 'manual_pose',
                    'restart_boxes', 'simulated_base', 'match_robot', 'path_only', 'diagonal_tour', 'marker_cost', 'marker_keep_near',
                    'slam_tour', 'route_look', 'box_evidence', 'box_wall_fallback', 'compact_survey', 'wall_faces'):
            choices = ['true', 'false']
        arguments.append(DeclareLaunchArgument(name, default_value=default, choices=choices))
    return LaunchDescription([*arguments, OpaqueFunction(function=launch_setup)])
