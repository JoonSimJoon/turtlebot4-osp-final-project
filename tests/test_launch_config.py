from copy import deepcopy
import ast
import math
import pytest
from tb4_mission.launch_config import nav2_parameters


def vendor_config():
    return {
        'controller_server': {'ros__parameters': {'enable_stamped_cmd_vel': True, 'FollowPath': {
            'plugin': 'nav2_mppi_controller::MPPIController', 'critics': ['CostCritic']}}},
        'velocity_smoother': {'ros__parameters': {}},
        'behavior_server': {'ros__parameters': {'global_frame': 'map', 'local_frame': 'odom'}},
        'planner_server': {'ros__parameters': {'GridBased': {'allow_unknown': True}}},
        'collision_monitor': {'ros__parameters': {'cmd_vel_out_topic': 'cmd_vel', 'base_frame_id': 'base_link',
                                                   'observation_sources': ['scan'], 'scan': {'type': 'scan', 'topic': 'scan'}}},
        **{name: {name: {'ros__parameters': {'footprint': '[test]', 'inflation_layer': {},
                                          'obstacle_layer': {'scan': {'topic': 'scan'}}}}}
           for name in ('local_costmap', 'global_costmap')},
    }


def test_tuning_preserves_collision_pipeline_and_matches_speed_limits():
    source = vendor_config()
    before = deepcopy(source)
    result = nav2_parameters(source, linear=.18, angular=.5, radius=.22, scan_topic='/laser')
    assert source == before
    assert result['collision_monitor']['ros__parameters']['cmd_vel_out_topic'] == 'cmd_vel'
    assert result['collision_monitor']['ros__parameters']['scan']['topic'] == '/laser'
    follow = result['controller_server']['ros__parameters']['FollowPath']
    assert follow['plugin'] == 'nav2_rotation_shim_controller::RotationShimController'
    assert follow['primary_controller'] == 'nav2_mppi_controller::MPPIController'
    assert follow['vx_min'] == 0.
    assert follow['rotate_to_heading_once'] is True
    smoother = result['velocity_smoother']['ros__parameters']
    assert smoother['max_velocity'] == [follow['vx_max'], 0.0, follow['wz_max']]
    assert smoother['min_velocity'][0] == 0.
    assert follow['critics'] == ['CostCritic']
    for name in ('local_costmap', 'global_costmap'):
        config = result[name][name]['ros__parameters']
        polygon = ast.literal_eval(config['footprint'])
        assert len(polygon) == 8
        # Every edge encloses the configured robot radius.
        for a, b in zip(polygon, polygon[1:]+polygon[:1]):
            distance = abs(a[0]*b[1]-a[1]*b[0])/math.hypot(b[0]-a[0], b[1]-a[1])
            assert distance >= .22-1e-9
        assert config['robot_radius'] == .22
        assert config['obstacle_layer']['scan']['topic'] == '/laser'
    assert result['planner_server']['ros__parameters']['GridBased']['allow_unknown'] is False


@pytest.mark.parametrize('overrides', [{'linear': -1}, {'linear': float('nan')}, {'linear': 2},
                                       {'angular': 5}, {'radius': .5, 'inflation': .2}])
def test_unsafe_limits_rejected(overrides):
    with pytest.raises(ValueError):
        nav2_parameters(vendor_config(), **overrides)


def test_other_nav2_controller_not_silently_modified():
    source = vendor_config()
    source['controller_server']['ros__parameters']['FollowPath']['plugin'] = 'dwb_core::DWBLocalPlanner'
    with pytest.raises(ValueError, match='Jazzy'):
        nav2_parameters(source)


def test_mapping_profile_skips_final_rotation_and_keeps_collision_checks():
    result = nav2_parameters(vendor_config(), mapping_only=True)
    params = result['controller_server']['ros__parameters']
    assert params['general_goal_checker']['yaw_goal_tolerance'] == math.pi
    assert params['FollowPath']['GoalAngleCritic']['enabled'] is False
    assert params['FollowPath']['critics'] == ['CostCritic']
    assert result['collision_monitor']['ros__parameters']['cmd_vel_out_topic'] == 'cmd_vel'


@pytest.mark.parametrize('mapping_only', [False, True])
def test_cautious_driving_profile_preserves_safety_and_speed(mapping_only):
    source = vendor_config()
    source['controller_server']['ros__parameters']['progress_checker'] = {
        'plugin': 'nav2_controller::SimpleProgressChecker',
        'required_movement_radius': 0.5, 'movement_time_allowance': 10.0}
    source['controller_server']['ros__parameters']['FollowPath']['regenerate_noises'] = True
    monitor = source['collision_monitor']['ros__parameters']
    monitor.update(source_timeout=1.0, transform_tolerance=0.2,
                   polygons=['FootprintApproach'],
                   FootprintApproach={'action_type': 'approach', 'enabled': True})
    result = nav2_parameters(source, linear=.2, angular=.6, mapping_only=mapping_only)
    params = result['controller_server']['ros__parameters']
    assert params['progress_checker'] == {
        'plugin': 'nav2_controller::SimpleProgressChecker',
        'required_movement_radius': .15, 'movement_time_allowance': 12.0 if mapping_only else 30.0}
    assert params['FollowPath']['regenerate_noises'] is False
    assert params['FollowPath']['vx_max'] == .2
    assert params['FollowPath']['wz_max'] == .6
    expected_monitor = deepcopy(monitor)
    expected_monitor['scan']['topic'] = '/scan'
    assert result['collision_monitor']['ros__parameters'] == expected_monitor
    assert source['controller_server']['ros__parameters']['FollowPath']['regenerate_noises'] is True


def test_async_slam_profile_preserves_matching_and_limits_scan_backlog():
    from tb4_mission.launch_config import slam_parameters
    source = {'slam_toolbox': {'ros__parameters': {
        'use_scan_matching': True, 'do_loop_closing': True,
        'transform_timeout': .2, 'scan_queue_size': 10}}}
    before = deepcopy(source)
    result = slam_parameters(source, map_frame='world', odom_frame='anchor',
                             base_frame='robot', scan_topic='/laser')
    p = result['slam_toolbox']['ros__parameters']
    assert source == before
    assert p['use_scan_matching'] and p['do_loop_closing']
    assert p['scan_queue_size'] == 1 and p['transform_timeout'] == .5
    assert (p['map_frame'], p['odom_frame'], p['base_frame'], p['scan_topic']) == (
        'world', 'anchor', 'robot', '/laser')
    assert p['resolution'] == .05


def test_replanning_interval_changes_only_planner_rate():
    import xml.etree.ElementTree as ET
    from tb4_mission.launch_config import replanning_tree
    original = '''<root BTCPP_format="4"><BehaviorTree ID="MainTree">
      <RecoveryNode number_of_retries="6"><PipelineSequence>
        <RateController hz="1.0"><RecoveryNode number_of_retries="1">
          <ComputePathToPose goal="{goal}" path="{path}"/>
          <ClearEntireCostmap service_name="global_costmap/clear_entirely_global_costmap"/>
        </RecoveryNode></RateController>
        <FollowPath path="{path}"/>
      </PipelineSequence><Spin spin_dist="1.57"/></RecoveryNode>
    </BehaviorTree></root>'''
    changed = ET.fromstring(replanning_tree(original, 3.0))
    rate = changed.find('.//RateController')
    assert float(rate.get('hz')) == pytest.approx(1./3.)
    rate.set('hz', '1.0')
    assert ET.tostring(changed) == ET.tostring(ET.fromstring(original))
    restored = ET.fromstring(replanning_tree(original, 1.0))
    assert restored.find('.//RateController').get('hz') == '1.0'


@pytest.mark.parametrize('interval', [0., -1., float('nan'), float('inf'), .1, 6.])
def test_invalid_replanning_interval_rejected(interval):
    from tb4_mission.launch_config import replanning_tree
    with pytest.raises(ValueError, match='interval'):
        replanning_tree('<root/>', interval)


def test_unrecognized_vendor_tree_is_not_silently_modified():
    from tb4_mission.launch_config import replanning_tree
    with pytest.raises(ValueError, match='one rate-controlled'):
        replanning_tree('<root><ComputePathToPose/></root>')


def test_forward_navigation_omits_only_backup_recovery():
    import xml.etree.ElementTree as ET
    from tb4_mission.launch_config import replanning_tree
    source = '<root><RateController hz="1"><ComputePathToPose/></RateController><RoundRobin><Spin/><Wait/><BackUp backup_dist="0.30"/></RoundRobin></root>'
    tree = ET.fromstring(replanning_tree(source, forward_only=True))
    assert tree.find('.//BackUp') is None
    assert tree.find('.//Spin') is not None and tree.find('.//Wait') is not None


def test_velocity_interpolation_softens_acceleration_without_weakening_braking():
    cfg = nav2_parameters(vendor_config())
    c = cfg['controller_server']['ros__parameters']['FollowPath']
    s = cfg['velocity_smoother']['ros__parameters']
    assert s['smoothing_frequency'] == 50.
    assert s['scale_velocities'] is True
    assert s['max_accel'] == [.25, 0., .6]
    assert (c['ax_max'], c['ax_min'], c['az_max']) == (3., -3., 3.5)
    assert s['max_accel'][0] / s['smoothing_frequency'] == .005
    assert s['max_accel'][2] / s['smoothing_frequency'] == .012
    assert s['max_decel'] == [-.5, 0., -1.]
    assert s['max_decel'][0] == -.5
    assert c['vx_max'] == .2 and c['wz_max'] == .6
    assert cfg['behavior_server']['ros__parameters']['rotational_acc_lim'] == .6


@pytest.mark.parametrize('linear,steps,dt', [(.2,56,.05),(.18,40,.05),(.3,60,.04)])
def test_mppi_handoff_matches_prediction_horizon_and_planner_is_precise(linear, steps, dt):
    source = vendor_config()
    source['controller_server']['ros__parameters']['FollowPath'].update(time_steps=steps, model_dt=dt)
    cfg = nav2_parameters(source, linear=linear)
    params = cfg['controller_server']['ros__parameters']
    for critic in ['GoalCritic', 'PathFollowCritic']:
        assert params['FollowPath'][critic]['threshold_to_consider'] == pytest.approx(linear*steps*dt)
    assert params['general_goal_checker']['xy_goal_tolerance'] == .15
    planner = cfg['planner_server']['ros__parameters']['GridBased']
    assert planner['tolerance'] == .1 and not planner['allow_unknown']


def test_vendor_prediction_dynamics_are_preserved_independently_of_output_ramps():
    source = vendor_config()
    source['controller_server']['ros__parameters']['FollowPath'].update(
        ax_max=2., ax_min=-2., az_max=2.5)
    result = nav2_parameters(source)
    c = result['controller_server']['ros__parameters']['FollowPath']
    assert (c['ax_max'], c['ax_min'], c['az_max']) == (2., -2., 2.5)
    s = result['velocity_smoother']['ros__parameters']
    assert s['max_accel'] == [.25, 0., .6]
    assert s['max_decel'] == [-.5, 0., -1.]


def test_voxel_height_tolerates_negative_lidar_z_without_losing_upper_range():
    source = vendor_config()
    local = source['local_costmap']['local_costmap']['ros__parameters']
    local['voxel_layer'] = {'origin_z': 0., 'z_resolution': .05, 'z_voxels': 16,
                            'scan': {'topic': 'scan', 'marking': True, 'clearing': True}}
    result = nav2_parameters(source)
    voxel = result['local_costmap']['local_costmap']['ros__parameters']['voxel_layer']
    assert voxel['origin_z'] == -.1
    assert voxel['z_voxels'] == 16
    assert voxel['origin_z'] + voxel['z_resolution']*15.5 == pytest.approx(.775)
    assert voxel['origin_z'] + voxel['z_resolution']*16 >= .8
    assert voxel['origin_z'] < -1e-6 < voxel['origin_z'] + voxel['z_resolution']*16
    assert voxel['min_obstacle_height'] == -.1
    assert voxel['scan']['min_obstacle_height'] == -.1
    assert voxel['scan']['marking'] and voxel['scan']['clearing']
    assert local['voxel_layer']['origin_z'] == 0.  # vendor source unchanged
