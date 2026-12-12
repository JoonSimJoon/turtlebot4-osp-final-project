"""Small pure helpers for tuning the installed Jazzy TurtleBot4 configuration."""
from copy import deepcopy
import math
import xml.etree.ElementTree as ET


NAV_GOAL_XY_TOLERANCE = .15


def replanning_tree(source_xml, interval_sec=3.0, *, forward_only=False):
    """Adjust periodic replanning and optionally omit reverse recovery motions."""
    if not math.isfinite(interval_sec) or not 0.5 <= interval_sec <= 5.0:
        raise ValueError('Path replanning interval must be between 0.5 and 5 seconds')
    root = ET.fromstring(source_xml)
    planners = [node for node in root.iter('RateController')
                if node.find('.//ComputePathToPose') is not None]
    if len(planners) != 1:
        raise ValueError('Expected one rate-controlled ComputePathToPose in installed Nav2 tree')
    planners[0].set('hz', str(1.0 / interval_sec))
    if forward_only:
        for parent in root.iter():
            for child in list(parent):
                if child.tag == 'BackUp':
                    parent.remove(child)
    return ET.tostring(root, encoding='unicode')


def slam_parameters(source, *, map_frame='map', odom_frame='mission_odom',
                    base_frame='base_link', scan_topic='/scan'):
    """Keep vendor matching/loop closure while tolerating delayed sensor TF."""
    result = deepcopy(source)
    params = result['slam_toolbox']['ros__parameters']
    params.update(mode='mapping', odom_frame=odom_frame, map_frame=map_frame,
                  base_frame=base_frame, scan_topic=scan_topic, map_file_name='',
                  map_start_pose=[0.0, 0.0, 0.0], map_update_interval=1.0,
                  resolution=0.05, minimum_travel_distance=0.10,
                  minimum_travel_heading=0.10, enable_interactive_mode=False,
                  transform_timeout=0.5, scan_queue_size=1)
    return result


def smoothing_limits(linear, angular):
    """Share the Nav2 actuator limits with the simulated-time command ramp."""
    return dict(max_velocity=[linear, 0.0, angular],
                min_velocity=[0.0, 0.0, -angular],
                smoothing_frequency=50.0, scale_velocities=True,
                max_accel=[0.25, 0.0, 0.6], max_decel=[-0.5, 0.0, -1.0])


def nav2_parameters(source, *, linear=0.2, angular=0.6, radius=0.2,
                    inflation=0.45, scan_topic='/scan', map_frame='map',
                    odom_frame='odom', base_frame='base_link', mapping_only=False, surface_view=False):
    if not all(math.isfinite(x) and x > 0 for x in (linear, angular, radius, inflation)):
        raise ValueError('speed, radius and inflation must be finite and positive')
    if linear > 0.5 or angular > 1.9 or inflation < radius:
        raise ValueError('Speed exceeds TB4 defaults or inflation radius is smaller than robot radius')
    result = deepcopy(source)
    controller = result['controller_server']['ros__parameters']['FollowPath']
    if controller.get('plugin') != 'nav2_mppi_controller::MPPIController':
        raise ValueError('Expected official Jazzy MPPI configuration; update turtlebot4_navigation')
    controller.update(plugin='nav2_rotation_shim_controller::RotationShimController',
                      primary_controller='nav2_mppi_controller::MPPIController',
                      vx_max=linear, vx_min=0.0, vy_max=0.0, wz_max=angular, visualize=False,
                      angular_dist_threshold=0.75, angular_disengage_threshold=0.35,
                      forward_sampling_distance=0.3, rotate_to_heading_angular_vel=angular,
                      max_angular_accel=0.6, simulate_ahead_time=1.0,
                      rotate_to_goal_heading=not mapping_only, rotate_to_heading_once=True,
                      closed_loop=True, use_path_orientations=False)
    # Keep the vendor's prediction dynamics. Applying the actuator's gentle
    # ramp limits here clips MPPI samples so severely that forward optimization
    # can stagnate even in free space. Limit physical command ramps below.
    controller.setdefault('ax_max', 3.0)
    controller.setdefault('ax_min', -3.0)
    controller.setdefault('az_max', 3.5)
    # Reuse MPPI's sampled noise distribution to avoid resampling thread jitter.
    # This changes computation timing, not the commanded speed limits.
    controller['regenerate_noises'] = False
    # The vendor's 1.4 m hand-off assumes a faster robot. At 0.2 m/s,
    # 56 steps * 0.05 s predicts only 0.56 m of forward travel.
    horizon = float(controller.get('time_steps', 56)) * float(controller.get('model_dt', .05)) * linear
    for critic in ('GoalCritic', 'PathFollowCritic'):
        controller.setdefault(critic, {})['threshold_to_consider'] = horizon
    result['controller_server']['ros__parameters'].setdefault('general_goal_checker', {}).update(
        xy_goal_tolerance=NAV_GOAL_XY_TOLERANCE)
    # Allow the bounded initial heading grace + translation watchdog to run
    # before Nav2's own progress checker aborts a legitimate initial turn.
    result['controller_server']['ros__parameters'].setdefault('progress_checker', {}).update(
        required_movement_radius=0.15, movement_time_allowance=12.0 if mapping_only else 30.0)
    smoother = result['velocity_smoother']['ros__parameters']
    smoother.update(smoothing_limits(linear, angular))
    behavior = result['behavior_server']['ros__parameters']
    behavior.update(max_rotational_vel=angular, min_rotational_vel=min(0.15, angular),
                    rotational_acc_lim=0.6)
    # MPPI's footprint collision check requires a polygon. Enclose the radius
    # with an octagon so the diagonal edges preserve the configured clearance.
    corner = radius * (math.sqrt(2) - 1)
    footprint = str([[radius, corner], [corner, radius], [-corner, radius], [-radius, corner],
                     [-radius, -corner], [-corner, -radius], [corner, -radius], [radius, -corner]])
    for name in ('local_costmap', 'global_costmap'):
        params = result[name][name]['ros__parameters']
        params['footprint'] = footprint
        params['robot_radius'] = radius
        params['inflation_layer']['inflation_radius'] = inflation
        for layer_name in ('voxel_layer', 'obstacle_layer'):
            if layer_name in params:
                layer = params[layer_name]
                layer['scan']['topic'] = scan_topic
                # Odom's Z origin need not be the floor. The lidar plane can
                # cross slightly below zero during motion; retain those rays.
                layer['scan']['min_obstacle_height'] = min(
                    float(layer['scan'].get('min_obstacle_height', 0.0)), -0.10)
                layer['min_obstacle_height'] = min(
                    float(layer.get('min_obstacle_height', 0.0)), -0.10)
                if layer_name == 'voxel_layer':
                    origin = float(layer.get('origin_z', 0.0))
                    step = float(layer.get('z_resolution', .05))
                    levels = int(layer.get('z_voxels', 16))
                    if not 1 <= levels <= 16 or not math.isfinite(step) or step <= 0:
                        raise ValueError('Invalid voxel grid height configuration')
                    lower = min(origin, -.10)
                    layer['origin_z'] = lower
                    # Preserve the original upper coverage within the 16-bit
                    # voxel grid rather than losing height at its top.
                    # Nav2's reported raytrace extent ends at the last cell
                    # center: (z_voxels - 0.5) * z_resolution.
                    layer['z_resolution'] = step + (origin-lower)/(levels-.5)
    monitor = result['collision_monitor']['ros__parameters']
    for source_name in monitor.get('observation_sources', ['scan']):
        if source_name in monitor and monitor[source_name].get('type') == 'scan':
            monitor[source_name]['topic'] = scan_topic
    result['planner_server']['ros__parameters']['GridBased'].update(
        allow_unknown=False, tolerance=0.10)
    if mapping_only:
        params = result['controller_server']['ros__parameters']
        # Mapping with a 360-degree LiDAR does not require a final camera bearing.
        params.setdefault('general_goal_checker', {}).update(
            xy_goal_tolerance=0.20, yaw_goal_tolerance=math.pi)
        controller.setdefault('GoalAngleCritic', {})['enabled'] = False
        controller['transform_tolerance'] = 1.0
        behavior['transform_tolerance'] = 1.0
    if surface_view:
        params = result['controller_server']['ros__parameters']
        plugins = params.setdefault('controller_plugins', ['FollowPath'])
        plugins.append('SurfaceWave')
        local = result['local_costmap']['local_costmap']['ros__parameters']
        params['SurfaceWave'] = {
            'plugin': 'nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController',
            'desired_linear_vel': linear,
            'lookahead_dist': .24,
            'use_velocity_scaled_lookahead_dist': False,
            'use_regulated_linear_velocity_scaling': True,
            'regulated_linear_scaling_min_radius': .6,
            'regulated_linear_scaling_min_speed': min(linear, .05),
            'min_approach_linear_velocity': min(linear, .06),
            'approach_velocity_scaling_dist': .28,
            'use_cost_regulated_linear_velocity_scaling': True,
            'cost_scaling_dist': inflation,
            'inflation_cost_scaling_factor': float(local['inflation_layer'].get('cost_scaling_factor', 10.)),
            'use_collision_detection': True,
            'max_allowed_time_to_collision_up_to_carrot': 1.,
            'allow_reversing': False,
            'use_rotate_to_heading': True,
            'rotate_to_heading_min_angle': .65,
            'rotate_to_heading_angular_vel': angular,
            'max_angular_accel': .6,
        }
    replace_frames(result, map_frame=map_frame, odom_frame=odom_frame, base_frame=base_frame)
    return result


def replace_frames(tree, *, map_frame, odom_frame, base_frame):
    values = {'map': map_frame, 'odom': odom_frame, 'base_link': base_frame}
    frame_keys = {'global_frame', 'local_frame', 'robot_base_frame', 'base_frame_id',
                  'odom_frame', 'odom_frame_id', 'base_frame', 'map_frame', 'global_frame_id', 'fixed_frame'}
    if isinstance(tree, dict):
        for key, value in tree.items():
            if key in frame_keys and isinstance(value, str) and value in values:
                tree[key] = values[value]
            elif isinstance(value, (dict, list)):
                replace_frames(value, map_frame=map_frame, odom_frame=odom_frame, base_frame=base_frame)
    elif isinstance(tree, list):
        for item in tree:
            replace_frames(item, map_frame=map_frame, odom_frame=odom_frame, base_frame=base_frame)
