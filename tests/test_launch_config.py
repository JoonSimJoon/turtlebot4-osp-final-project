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
    smoother = result['velocity_smoother']['ros__parameters']
    assert smoother['max_velocity'] == [follow['vx_max'], 0.0, follow['wz_max']]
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
        'required_movement_radius': .15, 'movement_time_allowance': 12.0}
    assert params['FollowPath']['regenerate_noises'] is False
    assert params['FollowPath']['vx_max'] == .2
    assert params['FollowPath']['wz_max'] == .6
    expected_monitor = deepcopy(monitor)
    expected_monitor['scan']['topic'] = '/scan'
    assert result['collision_monitor']['ros__parameters'] == expected_monitor
    assert source['controller_server']['ros__parameters']['FollowPath']['regenerate_noises'] is True
