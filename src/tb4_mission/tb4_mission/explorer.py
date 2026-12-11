"""TurtleBot4 mission orchestration with Nav2 and scan-based wall following."""

import json
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import signal
import time

import numpy as np
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import FollowPath, NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavigationPath
import rclpy
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .corner_inspection import CornerGoal, NEARBY_CORNER_ROUTE_M, corner_visible, right_angle_corners
from .frontier import FrontierGoal, GridMap, find_coverage_goal, find_frontiers, planning_context, find_marker_approach
from .fast_frontier import plan_mapping, frontier_near, StartPositionBlocked
from .map_io import save_map, save_wall_coverage_map, write_json
from .marker_geometry import rotate_vector, scale_camera_intrinsics, transform_point
from .right_wall import RecessInspection, RightWallFollower, WallSettings, observe_walls
from .surface_navigation import SurfaceNavigation, surface_path_clear
from .visual_coverage import VisualCoverage, return_arc_poses, straight_poses
from .mission_logic import (GoalBlacklist, GoalFailureCounts, confirmed_target_ids,
                            exploration_exhaustion_reason, terminal_reason, exploration_utility)


class Explorer(Node):
    def __init__(self):
        super().__init__('explorer')
        wall_defaults = vars(WallSettings())
        defaults = {
            'output_dir': str(Path.home() / 'tb4_results'),
            'map_frame': 'map', 'base_frame': 'base_link', 'odom_frame': 'odom',
            'map_topic': 'map', 'scan_topic': 'scan',
            'camera_info_topic': 'oakd/rgb/preview/camera_info',
            'camera_calibration_scale': 1.0,
            'autostart': False, 'time_limit_sec': 600.0, 'target_count': 3,
            'mapping_only': False, 'surface_view': False, 'visual_coverage': False, 'approach_markers': False,
            'right_wall': False,
            **{f'wall_{name}': value for name, value in wall_defaults.items()},
            'mapping_linear_speed': 0.20, 'mapping_angular_speed': 0.60,
            'mapping_sensor_range': 3.0,
            'robot_radius': 0.22, 'frontier_min_cells': 4,
            'frontier_standoff': 0.35, 'min_goal_distance': 0.35,
            'preferred_goal_distance': 1.0, 'observation_move_distance': 3.0,
            'marker_verify_sec': 3.0, 'marker_retry_sec': 30.0,
            'max_search_cells': 200000, 'planning_interval_sec': 2.0,
            'goal_timeout_sec': 70.0, 'progress_timeout_sec': 25.0,
            'translation_stall_timeout_sec': 10.0, 'translation_progress_m': 0.08,
            'initial_alignment_timeout_sec': 15.0, 'alignment_tolerance_rad': 0.6,
            'max_consecutive_stalls': 3,
            'scan_timeout_sec': 3.0, 'map_timeout_sec': 15.0,
            'perception_timeout_sec': 3.0, 'tf_timeout_sec': 3.0,
            'sensor_recovery_timeout_sec': 10.0, 'sensor_recovery_stable_sec': 2.0,
            'cancel_timeout_sec': 8.0, 'goal_response_timeout_sec': 10.0,
            'blacklist_ttl_sec': 180.0, 'blacklist_radius': 0.65,
            'spin_angle': 2.0 * math.pi, 'spin_timeout_sec': 40.0,
            'initial_spin': False, 'scan_after_goal': True,
            'spin_retry_distance': 0.5, 'no_goal_timeout_sec': 20.0,
            'no_goal_min_map_updates': 3,
            'coverage_spacing': 1.0, 'coverage_observation_radius': 1.2,
            'navigator_lifecycle_service': 'bt_navigator/get_state',
            'behavior_lifecycle_service': 'behavior_server/get_state',
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.p = {key: self.get_parameter(key).value for key in defaults}
        self.wall_follower = None
        if self.p['right_wall']:
            settings = WallSettings(**{name: self.p[f'wall_{name}'] for name in wall_defaults})
            if min(settings.corner_standoff_m, settings.outside_min_distance_m) <= self.p['robot_radius']+.06:
                raise ValueError('Corner standoff must exceed the LiDAR rotation clearance')
            self.wall_follower = RightWallFollower(settings)
        if self.p['visual_coverage'] and any(self.p[key] for key in ('mapping_only', 'surface_view', 'approach_markers')):
            raise ValueError('Visual coverage requires standard exploration with passive marker detection')
        if self.p['right_wall'] and any(self.p[k] for k in ('mapping_only', 'visual_coverage', 'surface_view',
                                                           'approach_markers')):
            raise ValueError('Right-wall exploration requires passive marker detection')
        for key in ('time_limit_sec', 'target_count', 'robot_radius',
                    'goal_timeout_sec', 'progress_timeout_sec', 'scan_timeout_sec',
                    'map_timeout_sec', 'perception_timeout_sec', 'cancel_timeout_sec',
                    'spin_timeout_sec', 'max_search_cells', 'planning_interval_sec',
                    'sensor_recovery_timeout_sec', 'sensor_recovery_stable_sec',
                    'mapping_linear_speed', 'mapping_angular_speed', 'mapping_sensor_range',
                    'coverage_spacing', 'coverage_observation_radius',
                    'marker_verify_sec', 'marker_retry_sec',
                    'translation_stall_timeout_sec', 'translation_progress_m',
                    'initial_alignment_timeout_sec', 'alignment_tolerance_rad', 'max_consecutive_stalls',
                    'spin_retry_distance', 'no_goal_timeout_sec', 'no_goal_min_map_updates'):
            if self.p[key] <= 0:
                raise ValueError(f'{key} must be positive')
        if self.p['sensor_recovery_stable_sec'] >= self.p['sensor_recovery_timeout_sec']:
            raise ValueError('Recovery stability window must be shorter than recovery timeout')
        if (self.p['preferred_goal_distance'] <= 0 or
                not math.isfinite(self.p['preferred_goal_distance']) or
                not math.isfinite(self.p['observation_move_distance']) or
                self.p['observation_move_distance'] <= 0):
            raise ValueError('Invalid preferred goal or observation movement distance')
        self.output_dir = Path(self.p['output_dir']).expanduser()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, 'mission/state', latched)
        self.create_subscription(OccupancyGrid, self.p['map_topic'], self._map, latched)
        self.create_subscription(NavigationPath, 'plan', self._path, qos_profile_sensor_data)
        self.create_subscription(LaserScan, self.p['scan_topic'], self._scan,
                                 qos_profile_sensor_data)
        self.create_subscription(String, 'mission/targets', self._targets, latched)
        self.approach_markers = self.p['approach_markers'] and not self.p['mapping_only']
        if self.approach_markers:
            self.create_subscription(String, 'mission/marker_candidates', self._marker_candidates, latched)
        self.create_subscription(Bool, 'mission/perception_ready', self._perception, 10)
        self.visual_coverage = (VisualCoverage(defer_reprojection=self.p['right_wall'])
                                if self.p['visual_coverage'] or self.p['right_wall'] else None)
        self.surface_navigation = self.visual_coverage
        self.visual_plans = []
        self.visual_target_times = {}
        self.visual_unproductive_views = []
        self.visual_goal_start = None
        self.visual_arrived = None
        self.visual_camera_frame = None
        self.next_visual_publish = 0.
        self.camera_view_pose = None
        self.last_surface_observation = 0.0
        self.navigation_surface_view = False
        self.navigation_surface_path = None
        self.surface_path_progress = 0
        self.surface_path_checked_map = 0
        self.surface_path_retry_after = 0.
        self.surface_path_client = None
        if self.p['surface_view'] and not self.p['mapping_only']:
            self.surface_navigation = SurfaceNavigation()
            self.surface_path_client = ActionClient(self, FollowPath, 'follow_path')
            self.surface_path_pub = self.create_publisher(NavigationPath, 'mission/wave_path', 1)
        if self.visual_coverage is not None:
            self.visual_coverage_pub = self.create_publisher(MarkerArray, 'mission/visual_coverage', latched)
            self.create_subscription(CameraInfo, self.p['camera_info_topic'], self._visual_camera_info,
                                     qos_profile_sensor_data)
        if self.surface_navigation is not None:
            self.create_subscription(PoseStamped, 'mission/camera_view_pose', self._camera_view_pose,
                                     qos_profile_sensor_data)
        self.create_service(Trigger, 'mission/start', self._start_service)
        self.create_service(Trigger, 'mission/stop', self._stop_service)
        self.reset_client = self.create_client(Trigger, 'mission/reset_targets')
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.spin = ActionClient(self, Spin, 'spin')
        lifecycles = [self.p['navigator_lifecycle_service'], self.p['behavior_lifecycle_service']]
        if self.p['right_wall']:
            lifecycles.extend(('velocity_smoother/get_state', 'collision_monitor/get_state'))
            self.wall_velocity_pub = self.create_publisher(TwistStamped, 'cmd_vel_nav', 1)
            self.create_subscription(Odometry, 'odom', self._wall_odometry, qos_profile_sensor_data)
        self.lifecycle_clients = [self.create_client(GetState, name) for name in lifecycles]
        self.lifecycle_active = [False]*len(lifecycles)
        self.lifecycle_updated = [0.0]*len(lifecycles)
        self.lifecycle_futures = [None]*len(lifecycles)
        self.lifecycle_requested = [0.0]*len(lifecycles)
        self.reported_readiness = None
        self.tf = Buffer(cache_time=RclpyDuration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf, self)
        self.grid = None
        self.map_seen = self.scan_seen = self.perception_seen = 0.0
        self.perception_ready = False
        self.phase, self.reason = 'waiting', 'waiting_for_sensors_and_nav2'
        self.target_ids = set()
        self.marker_candidates = []
        self.marker_candidates_seen = 0.0
        self.marker_approach_attempts = {}
        self.marker_interrupts = {}
        self.marker_priority = None
        self.navigation_marker_id = None
        self.marker_verify_id = None
        self.marker_verify_until = 0.0
        self.marker_verify_stamp = 0.0
        self.started = None
        self.finished_at = None
        self.saved = False
        self.goal_handle = self.pending_goal = self.reset_future = None
        self.action_kind = None
        self.action_goal = None
        self.action_token = 0
        self.action_started = self.last_progress = self.cancel_started = 0.0
        self.best_remaining = math.inf
        self.cancel_requested = False
        self.cancel_future = None
        self.action_cancel_reason = None
        self.next_plan = self.last_lifecycle_poll = self.last_state = 0.0
        self.map_updates = 0
        self.empty_since = None
        self.empty_map_updates = 0
        self.failure_counts = GoalFailureCounts(radius=self.p['blacklist_radius'])
        self.mapping_observation = None
        self.mapping_corner = None
        self.corner_arrival = None
        self.inspected_corners = []
        self.mapping_plan = None
        self.planning_future = None
        self.planning_started = 0.0
        self.mapping_blocked_since = None
        self.planning_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frontier')
        self.wall_start = None
        self.wall_odom = None
        self.wall_odom_received = -math.inf
        self.wall_last_position = None
        self.wall_progress_checkpoint = None
        self.wall_motion_sent = False
        self.wall_scan = None
        self.wall_travel = 0.
        self.wall_virtual_links_max = 0
        self.wall_corner_checked_at = 0.
        self.wall_corner_map_updates = -1
        self.wall_corner_candidates = []
        self.wall_detected_corners = []
        self.wall_corner_exit = None
        self.wall_camera_view = None
        self.wall_view_checked_at = -math.inf
        self.wall_view_spent = 0.
        self.wall_camera_seconds = 0.
        self.wall_views_completed = 0
        self.wall_views_aborted = 0
        self.last_frontier_check = 0.0
        self.action_map_updates = 0
        self.mapping_metrics = {}
        self.observed_positions = []
        self.observation_anchor = None
        self.navigation_is_coverage = False
        self.navigation_start_position = None
        self.navigation_start_area = None
        self.translation_checkpoint = None
        self.translation_checkpoint_time = 0.0
        self.navigation_path = None
        self.navigation_plan_stamp = 0
        self.initial_heading_aligned = False
        self.consecutive_stalls = 0
        self.sensor_recovery_started = 0.0
        self.sensor_ready_since = None
        self.sensor_recovery_count = 0
        self.sensor_recovery_seconds = 0.
        self.spin_blocked_positions = []
        self.spin_origin = None
        self.successful_navigation_goals = 0
        self.exploration_metrics = {}
        self.last_action_result = None
        self.last_action_error = None
        self.last_no_goal_report = 0.0
        self.last_state_export = 0.0
        self.last_state_signature = None
        self.last_export_warning = 0.0
        # A 360-degree LiDAR already observes every bearing. Camera missions
        # still need panoramic rotations, mapping alone does not.
        self.need_spin = self.p['initial_spin'] and not self.p['mapping_only'] and self.visual_coverage is None
        self.blacklist = GoalBlacklist(self.p['blacklist_ttl_sec'], self.p['blacklist_radius'])
        self.last_readiness = 'No map yet'
        # A steady timer keeps the 600-second limit and sensor watchdog alive even
        # if simulated /clock is paused or a bag stops publishing.
        self.timer = self.create_timer(0.2, self._tick,
                                      clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info('Mission waiting. Use mission/start, or enable autostart.')

    def _map(self, msg):
        if msg.header.frame_id.lstrip('/') != self.p['map_frame'].lstrip('/'):
            return
        q, origin = msg.info.origin.orientation, msg.info.origin.position
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        try:
            self.grid = GridMap(msg.info.width, msg.info.height, msg.info.resolution,
                                origin.x, origin.y, yaw, tuple(msg.data))
            self.map_seen = time.monotonic()
            self.map_updates += 1
        except ValueError as error:
            self.get_logger().warning(f'Ignoring invalid map: {error}')

    def _scan(self, msg):
        if msg.ranges and msg.header.frame_id and msg.range_max > msg.range_min:
            self.scan_seen = time.monotonic()
            if self.p['right_wall']:
                self.wall_scan = msg

    def _wall_odometry(self, msg):
        self.wall_odom = msg
        self.wall_odom_received = time.monotonic()

    def _targets(self, msg):
        if self.phase != 'running':
            return
        try:
            self.target_ids = confirmed_target_ids(json.loads(msg.data))
            if self.visual_coverage is not None and self.started is not None:
                for marker_id in self.target_ids:
                    self.visual_target_times.setdefault(marker_id, round(time.monotonic()-self.started, 2))
        except (ValueError, TypeError):
            self.get_logger().warning('Ignoring invalid mission/targets message')

    def _marker_candidates(self, msg):
        try:
            payload = json.loads(msg.data)
            if payload.get('frame_id') != self.p['map_frame']:
                return
            valid = confirmed_target_ids(payload)
            self.marker_candidates = [t for t in payload.get('targets', []) if isinstance(t, dict)
                                      and t.get('id') in valid and t.get('observations', 0) >= 1]
            self.marker_candidates_seen = time.monotonic()
        except (ValueError, TypeError, AttributeError):
            self.get_logger().warning('Ignoring invalid marker candidate message')

    def _perception(self, msg):
        self.perception_seen, self.perception_ready = time.monotonic(), bool(msg.data)

    def _camera_view_pose(self, msg):
        if msg.header.frame_id == self.p['odom_frame']:
            self.camera_view_pose = msg

    def _visual_camera_info(self, msg):
        scale_camera_intrinsics(msg, self.p['camera_calibration_scale'])
        self.visual_coverage.set_camera_info(msg)
        if self.visual_camera_frame == msg.header.frame_id or not msg.header.frame_id:
            return
        try:
            mount = self.tf.lookup_transform(self.p['base_frame'], msg.header.frame_id, Time()).transform
            t, q = mount.translation, mount.rotation
            dx, dy, _ = rotate_vector((0., 0., 1.), (q.x, q.y, q.z, q.w))
            if math.hypot(dx, dy) > .1:
                self.visual_coverage.camera_mount = (t.x, t.y, math.atan2(dy, dx))
                self.visual_camera_frame = msg.header.frame_id
        except (TransformException, ValueError):
            return

    def _record_visible_surfaces(self, now):
        if self.camera_view_pose is None or now-self.last_surface_observation < .18:
            return
        self.last_surface_observation = now
        message, self.camera_view_pose = self.camera_view_pose, None
        age = (self.get_clock().now()-Time.from_msg(message.header.stamp)).nanoseconds * 1e-9
        if not 0 <= age <= 1.5:
            return
        try:
            tf = self.tf.lookup_transform(self.p['map_frame'], self.p['odom_frame'], Time()).transform
            p, q = message.pose.position, message.pose.orientation
            t, r = tf.translation, tf.rotation
            rotation = (r.x, r.y, r.z, r.w)
            point = (p.x, p.y, p.z)
            translation = (t.x, t.y, t.z)
            forward = rotate_vector((0., 0., 1.), (q.x, q.y, q.z, q.w))
            if self.visual_coverage is not None:
                if self.visual_coverage.camera_signature is not None:
                    self.visual_coverage.record_frame(self.grid, point, forward, translation, rotation)
                    if self.wall_camera_view is not None and math.hypot(*forward[:2]) >= .1:
                        stamp = Time.from_msg(message.header.stamp).nanoseconds*1e-9
                        yaw = math.atan2(forward[1], forward[0])-self.visual_coverage.camera_mount[2]
                        self.wall_camera_view.record_frame(stamp, yaw)
                return
            x, y, _ = transform_point(point, translation, rotation)
            dx, dy, _ = rotate_vector(forward, rotation)
            if math.hypot(dx, dy) > 0.1:
                self.surface_navigation.observe(self.grid, x, y, math.atan2(dy, dx))
        except (TransformException, ValueError):
            return

    def _publish_visual_coverage(self, now):
        if self.phase == 'running' and (
                now < self.next_visual_publish or not self.visual_coverage_pub.get_subscription_count()):
            return
        self.next_visual_publish = now + 2.
        coverage = self.visual_coverage
        markers = []
        layers = coverage.layers(self.grid, coverage.patch_states(self.grid))
        for marker_id, (_, rgb, segments) in enumerate(layers):
            marker = Marker()
            marker.header.frame_id = self.p['map_frame']
            marker.ns, marker.id = 'wall_coverage', marker_id
            marker.type, marker.action = Marker.LINE_LIST, Marker.ADD if segments else Marker.DELETE
            marker.pose.orientation.w = 1.
            marker.scale.x = .045
            marker.color.r, marker.color.g, marker.color.b = (channel/255. for channel in rgb)
            marker.color.a = 1.
            marker.points = [Point(x=x, y=y, z=.08) for segment in segments for x, y in segment]
            markers.append(marker)
        self.visual_coverage_pub.publish(MarkerArray(markers=markers))

    def _available_markers(self, now):
        candidates = self.marker_candidates if now-self.marker_candidates_seen <= 3.0 else []
        if self.marker_priority is not None:
            candidate, seen = self.marker_priority
            if now-seen <= 15.0:
                newer = next((c for c in candidates if c['id'] == candidate['id']), candidate)
                candidates = [newer] + [c for c in candidates if c['id'] != candidate['id']]
        available = []
        for candidate in candidates:
            marker_id = candidate['id']
            attempted_at, attempted_stamp = self.marker_approach_attempts.get(marker_id, (-math.inf, None))
            if marker_id in self.target_ids or now-attempted_at < self.p['marker_retry_sec']:
                continue
            if attempted_stamp is not None and candidate.get('stamp', -math.inf) <= attempted_stamp:
                continue
            available.append(candidate)
        return available

    def _interrupt_for_marker(self, now):
        if not self.approach_markers or self.navigation_marker_id is not None:
            return False
        for candidate in self._available_markers(now):
            marker_id = candidate['id']
            if now-self.marker_interrupts.get(marker_id, -math.inf) < self.p['marker_retry_sec']:
                continue
            self.marker_interrupts[marker_id] = now
            self.marker_priority = (dict(candidate), now)
            self.need_spin = False
            self.get_logger().info(
                f'Marker candidate ID {marker_id} detected during {self.action_kind}; '
                'cancelling the current action before planning a safe approach.')
            self._cancel_action('marker_candidate')
            return True
        return False

    def _poll_lifecycle(self, now):
        if now - self.last_lifecycle_poll < 1.0:
            return
        self.last_lifecycle_poll = now
        for index, client in enumerate(self.lifecycle_clients):
            pending = self.lifecycle_futures[index]
            if pending is not None and not pending.done():
                if now - self.lifecycle_requested[index] < 3.0:
                    continue
                client.remove_pending_request(pending)
                self.lifecycle_active[index] = False
                self.get_logger().warning(f'Nav2 state query timed out: {client.srv_name}; retrying')
            if not client.service_is_ready():
                self.lifecycle_active[index] = False
                continue
            future = client.call_async(GetState.Request())
            self.lifecycle_futures[index] = future
            self.lifecycle_requested[index] = now
            future.add_done_callback(lambda f, i=index: self._lifecycle_result(f, i))

    def _lifecycle_result(self, future, index):
        try:
            self.lifecycle_active[index] = (
                future.result().current_state.id == State.PRIMARY_STATE_ACTIVE)
            self.lifecycle_updated[index] = time.monotonic()
        except Exception as error:
            self.lifecycle_active[index] = False
            self.get_logger().warning(f'Nav2 lifecycle query failed: {error}')

    def _robot_pose(self):
        transform = self.tf.lookup_transform(self.p['map_frame'], self.p['base_frame'], Time())
        stamp = Time.from_msg(transform.header.stamp)
        # A zero stamp denotes a static transform. Live map/base must not be static.
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        if stamp.nanoseconds == 0 or age < -0.2 or age > self.p['tf_timeout_sec']:
            raise ValueError(f'map -> base TF is stale ({age:.1f}s)')
        translation, q = transform.transform.translation, transform.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        return translation.x, translation.y, yaw

    def _readiness(self, now):
        if self.grid is None or now - self.map_seen > self.p['map_timeout_sec']:
            return False, 'map_missing_or_stale'
        if now - self.scan_seen > self.p['scan_timeout_sec']:
            return False, 'scan_missing_or_stale'
        if not self.p['mapping_only'] and not self.p['right_wall'] and (not self.perception_ready or
                now - self.perception_seen > self.p['perception_timeout_sec']):
            return False, 'camera_lidar_perception_not_ready'
        if not all(self.lifecycle_active) or any(now - updated > 4.0 for updated in self.lifecycle_updated):
            return False, 'nav2_lifecycle_not_active'
        if self.p['right_wall']:
            if now-self.scan_seen > .5 or not self._wall_stamp_recent(self.wall_scan):
                return False, 'wall_follow_scan_stale'
            if now-self.wall_odom_received > .5 or not self._wall_stamp_recent(self.wall_odom):
                return False, 'wall_follow_odom_stale'
        elif not self.nav.server_is_ready() or not self.spin.server_is_ready():
            return False, 'nav2_action_servers_not_ready'
        if not self.p['mapping_only'] and not self.reset_client.service_is_ready():
            return False, 'marker_reset_service_not_ready'
        try:
            self._robot_pose()
        except (TransformException, ValueError) as error:
            return False, f'tf_not_ready: {error}'
        return True, 'ready'

    def _start_service(self, _request, response):
        response.success, response.message = self._start()
        return response

    def _start(self):
        if self.phase != 'waiting':
            return False, 'A mission already started. Relaunch for a fresh map and output directory.'
        ready, detail = self._readiness(time.monotonic())
        if not ready:
            return False, detail
        self.started = time.monotonic()
        if self.p['mapping_only']:
            self.phase, self.reason = 'running', 'planning_mapping'
            self.get_logger().info('Mapping started; Nav2 controls all movement.')
            return True, 'Mapping started'
        self.phase, self.reason = 'starting', 'resetting_targets'
        self.target_ids.clear()
        self.reset_future = self.reset_client.call_async(Trigger.Request())
        self.reset_future.add_done_callback(self._reset_done)
        self._publish_state()
        return True, 'Start accepted; clearing targets before autonomous motion.'

    def _reset_done(self, future):
        if self.phase != 'starting':
            return
        try:
            result = future.result()
            if not result.success:
                self._finish('target_reset_failed: ' + result.message)
                return
        except Exception as error:
            self._finish(f'target_reset_failed: {error}')
            return
        self.phase, self.reason = 'running', 'planning_exploration'
        self.target_ids.clear()
        self.get_logger().info('Mission started; driving straight to a wall.' if self.p['right_wall'] else
                               'Mission started; Nav2 controls all movement.')

    def _stop_service(self, _request, response):
        if self.phase in ('finished', 'error'):
            response.success, response.message = True, self.reason
        else:
            self._finish('operator_stop')
            response.success = True
            response.message = 'Cancellation requested; check mission/state for terminal confirmation.'
        return response

    def _tick(self):
        now = time.monotonic()
        self._poll_lifecycle(now)
        if now - self.last_state >= 1.0:
            self._publish_state()
            self.last_state = now
        if self.phase == 'waiting':
            ready, self.last_readiness = self._readiness(now)
            if self.last_readiness != self.reported_readiness:
                self.get_logger().info(f'Mission readiness: {self.last_readiness}')
                self.reported_readiness = self.last_readiness
            if self.p['autostart'] and ready:
                self._start()
            return
        if (self.phase in ('starting', 'running', 'recovering') and not self.p['mapping_only']
                and (self.visual_coverage is None or self.p['right_wall'])):
            reason = terminal_reason(now - self.started, self.target_ids,
                                     self.p['time_limit_sec'], self.p['target_count'])
            if reason:
                self._finish(reason)
                return
        if self.phase == 'starting':
            if now - self.started > 5.0:
                self._finish('target_reset_timeout')
            return
        if self.phase == 'stopping':
            self._stop_wall_motion()
            if self._motion_stop_confirmed(now):
                self._save_and_complete()
            elif now - self.cancel_started > self.p['cancel_timeout_sec']:
                self.phase = 'error'
                self.reason += ':cancel_unconfirmed'
                self.get_logger().error('Robot stop could not be confirmed.')
                self._save_and_complete(error=True)
            return
        if self.phase == 'recovering':
            self._recovery_tick(now)
            return
        if self.phase != 'running':
            return
        ready, detail = self._readiness(now)
        self.last_readiness = detail
        if not ready:
            self._begin_sensor_recovery(now, detail)
            return
        if self.surface_navigation is not None:
            self._record_visible_surfaces(now)
        if self.visual_coverage is not None:
            self._publish_visual_coverage(now)
        if self.p['right_wall'] and now - self.wall_corner_checked_at >= 1.:
            self._record_wall_corners(now)
        if self.pending_goal is not None or self.goal_handle is not None:
            if self.cancel_requested:
                if now - self.cancel_started > self.p['cancel_timeout_sec']:
                    self._finish('action_cancel_timeout')
                return
            if (self.navigation_marker_id in self.target_ids and self.action_kind == 'navigate'):
                self._cancel_action('marker_confirmed')
                return
            if self._interrupt_for_marker(now):
                return
            if self.navigation_surface_path is not None and self.map_updates != self.surface_path_checked_map:
                self.surface_path_checked_map = self.map_updates
                if not self._remaining_surface_path_clear():
                    self.get_logger().info('Surface exploration path no longer clear on the current map; requesting cancellation.')
                    self._cancel_action('surface_path_blocked')
                    return
            if self.pending_goal is not None and now - self.action_started > self.p['goal_response_timeout_sec']:
                self._finish('goal_acceptance_timeout')
            elif now - self.action_started > (self.p['spin_timeout_sec'] + 5.0
                                             if self.action_kind == 'spin' else self.p['goal_timeout_sec']):
                self._cancel_action('goal_timeout')
            elif (self.action_kind == 'navigate' and self.goal_handle is not None and
                  self._translation_stalled(now)):
                self._cancel_action('no_translation_progress')
            elif self.action_kind == 'navigate' and now - self.last_progress > self.p['progress_timeout_sec']:
                self._cancel_action('no_progress')
            elif (self.p['mapping_only'] and self.mapping_corner is None and self.action_kind == 'navigate' and
                  self.goal_handle is not None and self.action_goal is not None and
                  now - self.action_started >= 3.0 and
                  self.map_updates >= self.action_map_updates + 2 and
                  now - self.last_frontier_check >= 1.0):
                self.last_frontier_check = now
                # Avoid completing an approach to a boundary SLAM has already
                # observed on the way. Never overlap old/new actions.
                if not frontier_near(self.grid, *self.action_goal,
                                     radius=self.p['frontier_standoff'] + 0.5):
                    self._cancel_action('frontier_observed')
            return
        if self.marker_verify_id is not None:
            if self.marker_verify_id not in self.target_ids and now < self.marker_verify_until:
                self.reason = f'verifying_marker:{self.marker_verify_id}'
                return
            self.get_logger().info(
                f'Marker ID {self.marker_verify_id} verification ended; '
                f'confirmed={self.marker_verify_id in self.target_ids}. Resuming exploration.')
            self.marker_verify_id = None
            self.next_plan = now
            self.reason = 'planning_exploration'
            self._publish_state()
        if self.p['mapping_only']:
            self._mapping_tick(now)
            return
        if self.p['right_wall']:
            self._right_wall_tick(now)
            return
        self._exploration_tick(now)

    def _begin_sensor_recovery(self, now, detail):
        self._stop_wall_motion()
        self.wall_last_position = None
        self.marker_verify_id = None
        self.phase, self.reason = 'recovering', 'sensor_recovery:' + detail
        self.sensor_recovery_started = now
        self.sensor_ready_since = None
        self.sensor_recovery_count += 1
        if self.pending_goal is not None or self.goal_handle is not None:
            self._cancel_action('sensor_recovery')
        self.get_logger().warning(
            f'Readiness lost ({detail}); cancelling motion and waiting up to '
            f'{self.p["sensor_recovery_timeout_sec"]:.1f}s for stable recovery.')
        if self.wall_camera_view is not None:
            self.get_logger().info(f'Right-wall recess inspection paused during {self.wall_camera_view.phase}.')
        self._publish_state()

    def _recovery_tick(self, now):
        active = self.pending_goal is not None or self.goal_handle is not None
        if active and now-self.cancel_started > self.p['cancel_timeout_sec']:
            self.phase, self.reason = 'error', 'sensor_recovery_cancel_unconfirmed'
            self._save_and_complete(error=True)
            return
        ready, self.last_readiness = self._readiness(now)
        if not ready or active:
            self.sensor_ready_since = None
        elif self.sensor_ready_since is None:
            self.sensor_ready_since = now
        if now-self.sensor_recovery_started >= self.p['sensor_recovery_timeout_sec']:
            self._finish('sensor_recovery_timeout:' + self.last_readiness)
            return
        if (self.sensor_ready_since is not None and
                now-self.sensor_ready_since >= self.p['sensor_recovery_stable_sec']):
            duration = now-self.sensor_recovery_started
            self.sensor_recovery_seconds += duration
            if self.wall_camera_view is not None:
                self.wall_camera_view.resume(now, self.sensor_recovery_started,
                                             self.get_clock().now().nanoseconds*1e-9)
                self.get_logger().info(f'Right-wall recess inspection resuming at {self.wall_camera_view.phase}.')
            self.phase, self.reason = 'running', 'sensor_recovered_replanning'
            self.empty_since = None
            self.need_spin = False
            self.mapping_observation = None
            self.next_plan = now
            self.get_logger().info(f'Sensors and Nav2 stable after {duration:.1f} s. Resuming exploration.')
            self._publish_state()

    def _exploration_tick(self, now):
        if now < self.next_plan:
            return
        self.next_plan = now + self.p['planning_interval_sec']
        surface_gain = 0
        plan_start = time.perf_counter()
        visual_score_ms = 0.
        visual_phase = 'waiting'
        try:
            x, y, yaw = self._robot_pose()
            context = planning_context(self.grid, x, y, robot_radius=self.p['robot_radius'],
                                       max_cells=self.p['max_search_cells'])
            self.exploration_metrics = dict(context.diagnostics)
            self.exploration_metrics.update(frontier_goals=0, coverage_goal=False)
            exclusions = self.blacklist.active(now) + self.failure_counts.blocked()
            goal = None
            if self.visual_coverage is not None:
                score_start = time.perf_counter()
                goal, surface_gain, visual_phase = self._next_wall_goal(context, x, y, yaw, exclusions)
                visual_score_ms = (time.perf_counter()-score_start)*1000
            if self.approach_markers and context.diagnostics['reason'] == 'ready':
                for candidate in self._available_markers(now):
                    marker_id = candidate['id']
                    approach = find_marker_approach(self.grid, x, y, float(candidate['x']),
                        float(candidate['y']), context=context, robot_radius=self.p['robot_radius'],
                        blacklist=exclusions, surface_normal=candidate.get('normal'))
                    self.marker_approach_attempts[marker_id] = now, candidate.get('stamp')
                    if approach is not None:
                        self.marker_priority = None
                        self.need_spin = False
                        self.empty_since = None
                        self.exploration_metrics['marker_approach_id'] = marker_id
                        self.get_logger().info(f'Approaching marker candidate ID {marker_id}: '
                            f'goal ({approach.x:.2f}, {approach.y:.2f}), heading '
                            f'{math.degrees(approach.yaw):.0f} deg for frontal verification')
                        self._send_navigation(approach, marker_id=marker_id)
                        return
                    self.get_logger().info(f'Marker candidate ID {marker_id}: no reachable frontal view.')
            if self.need_spin:
                self.need_spin = False
                if context.diagnostics['reason'] == 'ready' and self._spin_allowed(x, y):
                    self._send_spin()
                    return
                self.get_logger().info('Skipping observation spin at this blocked/uncertified position.')
            # Apply distance preference during candidate selection, not after
            # ranking: a cluster may contain both near and farther viewpoints.
            goals = []
            preferred_distance = max(self.p['preferred_goal_distance'], self.p['min_goal_distance'])
            distances = dict.fromkeys((preferred_distance, self.p['min_goal_distance']))
            for distance in distances if goal is None else ():
                goals = find_frontiers(
                    self.grid, x, y, robot_radius=self.p['robot_radius'],
                    min_cluster_cells=self.p['frontier_min_cells'],
                    standoff=self.p['frontier_standoff'], min_goal_distance=distance,
                    max_cells=self.p['max_search_cells'], blacklist=exclusions, context=context)
                if goals:
                    break
            self.exploration_metrics['near_goal_fallback'] = bool(
                goals and distance < preferred_distance)
            self.exploration_metrics['frontier_goals'] = len(goals)
            def utility(g):
                bearing = math.atan2(g.y-y, g.x-x)
                turn = math.atan2(math.sin(bearing-yaw), math.cos(bearing-yaw))
                return exploration_utility(g.score*(.5+g.path_distance), g.path_distance,
                    turn, g.x, g.y, linear=self.p['mapping_linear_speed'],
                    angular=self.p['mapping_angular_speed'], failures=self.failure_counts.entries,
                    failure_radius=self.p['blacklist_radius'])
            goals = sorted(goals, key=utility, reverse=True)
            if goals:
                goal = goals[0]
                visual_phase = 'frontier'
            if (self.surface_path_client is not None and now >= self.surface_path_retry_after
                    and self.surface_path_client.server_is_ready()):
                route = self.surface_navigation.select_route(
                    context, goals, x, y, yaw, robot_radius=self.p['robot_radius'],
                    exclusions=exclusions, linear=self.p['mapping_linear_speed'],
                    angular=self.p['mapping_angular_speed'], sensor_range=self.p['mapping_sensor_range'],
                    failures=self.failure_counts.entries, failure_radius=self.p['blacklist_radius'])
                if route is not None:
                    self.empty_since = None
                    self.exploration_metrics.update(
                        surface_path=route.path.kind, surface_poses=len(route.path.poses),
                        surface_map_gain_m2=round(route.map_area, 2),
                        surface_wall_gain_m=round(route.wall_length, 2),
                        surface_utility=round(route.score, 3),
                        observed_surface_patches=len(self.surface_navigation.observed),
                        goal_yaw_deg=round(math.degrees(route.goal.yaw), 1),
                        goal_distance_m=round(route.goal.path_distance, 3))
                    wave_detail = ''
                    if route.path.cycles:
                        wavelength = route.path.wavelength
                        self.exploration_metrics.update(wave_cycles=route.path.cycles,
                                                        wave_wavelength_m=round(wavelength, 2))
                        wave_detail = f' Wave: {route.path.cycles} cycles at {wavelength:.2f} m per cycle.'
                    if route.path.wall is not None:
                        self.exploration_metrics['wall_side'] = 'right'
                    self.get_logger().info(
                        f'Surface exploration: {route.path.kind} route {route.goal.path_distance:.2f} m '
                        f'to ({route.goal.x:.2f}, {route.goal.y:.2f}), estimated new map '
                        f'{route.map_area:.2f} m² and weighted wall view {route.wall_length:.2f} m.{wave_detail}')
                    self._send_navigation(route.goal, surface_path=route.path)
                    return
            if goals and self.surface_navigation is not None:
                score_start = time.perf_counter()
                goal, surface_gain = self.surface_navigation.select(
                    context.grid, goals, x, y, yaw, baseline=utility,
                    linear=self.p['mapping_linear_speed'], angular=self.p['mapping_angular_speed'],
                    failures=self.failure_counts.entries, failure_radius=self.p['blacklist_radius'])
                visual_score_ms += (time.perf_counter()-score_start)*1000
                self.exploration_metrics.update(surface_view_gain=surface_gain,
                                                observed_surface_patches=len(self.surface_navigation.observed),
                                                goal_yaw_deg=round(math.degrees(goal.yaw), 1))
            if goal is None and self.visual_coverage is None:
                for distance in dict.fromkeys((preferred_distance, self.p['min_goal_distance'])):
                    goal = find_coverage_goal(
                        self.grid, x, y, observed=self.observed_positions,
                        robot_radius=self.p['robot_radius'], spacing=self.p['coverage_spacing'],
                        observation_radius=self.p['coverage_observation_radius'],
                        min_goal_distance=distance, max_cells=self.p['max_search_cells'],
                        blacklist=exclusions, context=context, robot_yaw=yaw,
                        linear_speed=self.p['mapping_linear_speed'],
                        angular_speed=self.p['mapping_angular_speed'],
                        failures=self.failure_counts.entries, failure_radius=self.p['blacklist_radius'])
                    if goal is not None:
                        self.exploration_metrics['near_goal_fallback'] = distance < preferred_distance
                        break
            self.exploration_metrics['coverage_goal'] = not goals and goal is not None and visual_phase != 'forward_search'
        except (TransformException, ValueError) as error:
            self._finish(f'planning_failed:{error}')
            return
        if self.visual_coverage is not None:
            coverage = self.visual_coverage
            row = dict(phase=visual_phase,
                       planning_ms=round((time.perf_counter()-plan_start)*1000, 2),
                       visual_score_ms=round(visual_score_ms, 2),
                       predicted_new_patches=surface_gain, observed_patches=len(coverage.observed),
                       wall_bias_changed_goal=bool(goals and goal != goals[0]))
            if goal is not None:
                row.update(x=goal.x, y=goal.y, yaw_rad=goal.yaw, estimated_path_m=goal.path_distance)
                self.get_logger().info(
                    f'Visual coverage {row["phase"]}: {surface_gain} predicted new patches, '
                    f'{len(coverage.observed)} observed, planning {row["planning_ms"]:.1f} ms.')
                if visual_phase in ('nearest_wall', 'unseen_wall'):
                    self.visual_goal_start = (goal.x, goal.y, goal.yaw, frozenset(coverage.observed))
            self.visual_plans.append(row)
            self.exploration_metrics.update(visual_coverage=row)
        if goal is not None:
            self.empty_since = None
            self.exploration_metrics['no_goal_wait_sec'] = 0.0
            straight_distance = math.hypot(goal.x-x, goal.y-y)
            self.exploration_metrics['goal_distance_m'] = round(straight_distance, 3)
            self.get_logger().info(
                f'Exploration: {len(goals)} frontier goals, '
                f'{context.diagnostics["reachable_cells"]} reachable cells; '
                f'next ({goal.x:.2f}, {goal.y:.2f}), distance {straight_distance:.2f} m, '
                f'route {goal.path_distance:.2f} m, '
                f'near fallback={self.exploration_metrics["near_goal_fallback"]}')
            self._send_navigation(goal)
            self.navigation_surface_view = surface_gain > 0
            return
        # SLAM can publish a valid first map before the area under/around the
        # robot has settled. Keep sensor/stop callbacks running while waiting.
        # Repeating a panorama here cannot fix a collision-blocked footprint.
        now = time.monotonic()
        if self.empty_since is None:
            self.empty_since, self.empty_map_updates = now, self.map_updates
            self.last_no_goal_report = 0.0
        elapsed = now - self.empty_since
        updates = self.map_updates - self.empty_map_updates
        retry_after = min((entry[2] for entry in self.blacklist.entries), default=self.empty_since)
        wait_limit = max(self.p['no_goal_timeout_sec'], retry_after - self.empty_since + 0.2)
        self.exploration_metrics.update(no_goal_wait_sec=round(elapsed, 2),
                                        no_goal_map_updates=updates,
                                        no_goal_wait_limit_sec=round(wait_limit, 2),
                                        blacklisted_goals=len(exclusions))
        self.reason = 'waiting_for_exploration_goal:' + context.diagnostics['reason']
        if now - self.last_no_goal_report >= 5.0:
            self.get_logger().warning(
                f'No safe exploration goal yet: {json.dumps(self.exploration_metrics)}. '
                'Waiting for map updates; collision checking stays enabled. '
                'If the start is blocked, stop and check nearby obstacles, '
                'the robot footprint, and map/TF alignment before restarting.')
            self.last_no_goal_report = now
        if elapsed < wait_limit:
            return
        if updates < self.p['no_goal_min_map_updates']:
            # Planning can briefly occupy the callback thread. Give fresh map
            # messages a bounded chance to arrive before calling it a failure.
            if elapsed < wait_limit + 5.0:
                return
            self._finish('exploration_map_not_updating')
            return
        reason = exploration_exhaustion_reason(
            context.diagnostics, successful_moves=self.successful_navigation_goals,
            observations=(len(self.visual_coverage.observed) if self.visual_coverage is not None
                          else len(self.observed_positions)),
            spin_blocked=self.visual_coverage is None and not self._spin_allowed(x, y))
        if self.visual_coverage is not None and context.diagnostics['reason'] == 'ready':
            faces = self.visual_coverage.surface_patches(self.grid)
            if faces and not faces.difference(self.visual_coverage.observed) and context.diagnostics['frontier_cells'] == 0:
                reason = 'visual_coverage_complete'
            else:
                reason = 'visual_coverage_incomplete'
        self._finish(reason)

    def _next_wall_goal(self, context, x, y, yaw, exclusions):
        coverage = self.visual_coverage
        if self.visual_arrived is not None:
            gx, gy, heading, previously_observed = self.visual_arrived
            if not coverage.observed.difference(previously_observed):
                self.visual_unproductive_views.append((gx, gy, heading))
            self.visual_arrived = None
        if coverage.search_heading is None:
            coverage.search_heading = yaw
        options = dict(exclusions=exclusions, robot_radius=self.p['robot_radius'],
                       linear=self.p['mapping_linear_speed'], angular=self.p['mapping_angular_speed'],
                       failures=self.failure_counts.entries, failure_radius=self.p['blacklist_radius'],
                       tried_views=self.visual_unproductive_views)
        if not coverage.wall_started:
            goal, gain = coverage.find_viewpoint(context, x, y, yaw,
                acquisition_range=self.p['mapping_sensor_range'], **options)
            if goal is not None:
                coverage.wall_started = True
                return goal, gain, 'nearest_wall'
            goal = coverage.forward_viewpoint(context, x, y, yaw, exclusions=exclusions,
                                              robot_radius=self.p['robot_radius'])
            if goal is not None:
                return goal, 0, 'forward_search'
        goal, gain = coverage.find_viewpoint(context, x, y, yaw, **options)
        if goal is not None:
            coverage.wall_started = True
            return goal, gain, 'unseen_wall'
        return None, 0, 'waiting'

    def _remaining_surface_path_clear(self):
        try:
            x, y, _ = self._robot_pose()
        except (TransformException, ValueError):
            return False
        poses = self.navigation_surface_path.poses
        self.surface_path_progress = min(range(self.surface_path_progress, len(poses)),
                                 key=lambda i: math.hypot(poses[i][0]-x, poses[i][1]-y))
        px, py, _ = poses[self.surface_path_progress]
        if math.hypot(px-x, py-y) > .3:
            return False
        remaining = poses[self.surface_path_progress:]
        return surface_path_clear(self.grid, remaining, self.p['robot_radius'])

    def _record_wall_corners(self, now):
        self.wall_corner_checked_at = now
        try:
            xy = self._robot_pose()[:2]
        except (TransformException, ValueError):
            return
        if self.wall_corner_map_updates != self.map_updates:
            occupied = np.asarray(self.grid.data).reshape(self.grid.height, self.grid.width) >= 65
            self.wall_corner_candidates = right_angle_corners(self.grid, occupied, ())
            self.wall_corner_map_updates = self.map_updates
        for corner in self.wall_corner_candidates:
            if not corner_visible(self.grid, xy, corner, max_distance=1.8):
                continue
            if any(math.dist(corner, (seen['x'], seen['y'])) <= .20
                   for seen in self.wall_detected_corners):
                continue
            x, y = corner
            self.wall_detected_corners.append(dict(x=x, y=y, first_seen_sec=round(now-self.started, 2)))
            self.get_logger().info(f'Right-angle corner observed at ({x:.2f}, {y:.2f}) in {self.p["map_frame"]}.')

    def _wall_stamp_recent(self, message):
        if message is None:
            return False
        stamp = Time.from_msg(message.header.stamp)
        age = (self.get_clock().now()-stamp).nanoseconds*1e-9
        return stamp.nanoseconds != 0 and -.1 <= age <= .5

    def _publish_wall_velocity(self, linear, angular):
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = self.p['base_frame']
        command.twist.linear.x = min(linear, self.p['mapping_linear_speed'])
        limit = self.p['mapping_angular_speed']
        command.twist.angular.z = max(-limit, min(limit, angular))
        self.wall_velocity_pub.publish(command)
        self.wall_motion_sent |= bool(linear or angular)

    def _stop_wall_motion(self):
        self.wall_progress_checkpoint = None
        if self.wall_follower is not None:
            self._publish_wall_velocity(0., 0.)

    def _motion_stop_confirmed(self, now):
        if self.pending_goal is not None or self.goal_handle is not None:
            return False
        if not self.wall_motion_sent:
            return True
        if (self.wall_odom_received <= self.cancel_started+.20 or now-self.wall_odom_received > .5 or
                not self._wall_stamp_recent(self.wall_odom)):
            return False
        measured = self.wall_odom.twist.twist
        return abs(measured.linear.x) < .02 and abs(measured.angular.z) < .06

    def _start_corner_camera_view(self, pose, xy, yaw, now, observation):
        if self.wall_corner_exit is None:
            return False
        exit_position, exited_at = self.wall_corner_exit
        distance = math.dist(exit_position, xy)
        if distance > 1.8 or now-exited_at > 22.:
            self.wall_corner_exit = None
            return False
        if (now-self.wall_view_checked_at < .4 or not observation.rotation_clear
                or self.visual_camera_frame is None):
            return False
        self.wall_view_checked_at = now
        settings = self.wall_follower.settings
        remaining = settings.corner_view_budget_sec-self.wall_view_spent
        mission_remaining = self.p['time_limit_sec']-(now-self.started)
        rate = min(settings.max_turn_rad_s, self.p['mapping_angular_speed'])
        speed = min(.12, settings.follow_speed_m_s, self.p['mapping_linear_speed'])
        selection = self.visual_coverage.right_corner_view(
            self.grid, *pose, robot_radius=self.p['robot_radius'],
            speed=speed, rate=rate, time_budget=min(remaining, mission_remaining))
        if selection is None:
            return False
        self.wall_corner_exit = None
        self.wall_camera_view = RecessInspection(xy, yaw, selection.lead,
                                                 selection.angle, rate, speed, now, patches=selection.patches)
        self.reason = 'right_wall_corner_view_lead_in'
        self.wall_progress_checkpoint = None
        self.get_logger().info(f'Right-wall camera check at ({pose[0]:.2f}, {pose[1]:.2f}): '
                               f'advance {selection.lead:.2f} m to the mouth, '
                               f'look right {math.degrees(selection.angle):.0f} degrees and rejoin on a forward arc '
                               f'for {len(selection.patches)} wall patches '
                               f'(estimated {selection.estimated_seconds(speed, rate):.1f} s).')
        return True

    def _end_corner_camera_view(self, now, failure=None):
        view = self.wall_camera_view
        if view is None:
            return
        camera = view.camera
        frames = camera.frames if camera is not None else 0
        elapsed = view.elapsed(now)
        self.wall_view_spent += elapsed
        self.wall_camera_seconds += (elapsed-(camera.started-view.started)
                                     if view.phase == 'photographing' else view.camera_seconds)
        failure = failure or view.failure
        detail = (f'{frames} synchronized frames, {elapsed:.1f} s active, '
                  f'{view.paused_seconds:.1f} s paused for sensor recovery.')
        if failure:
            self.wall_views_aborted += 1
            self.get_logger().warning(f'Right-wall camera check aborted ({failure}): {detail}')
        else:
            self.wall_views_completed += 1
            self.get_logger().info(f'Right-wall camera check finished: {detail}')
        self.wall_camera_view = None

    def _corner_camera_tick(self, now, pose, xy, yaw, observation):
        view = self.wall_camera_view
        measured = self.wall_odom.twist.twist
        linear_stopped = abs(measured.linear.x) < .02
        stopped = linear_stopped and abs(measured.angular.z) < .06
        distance = view.remaining_drive(xy)
        drive_clear = observation.rotation_clear and observation.front_distance > max(.42, self.p['robot_radius']+.18)
        if drive_clear and distance > 0.:
            drive_clear = surface_path_clear(
                self.grid, straight_poses(*pose, distance), self.p['robot_radius'])
        if view.phase == 'lead_in' and distance <= .035 and stopped:
            heading = pose[2]+math.remainder(view.heading-yaw, math.tau)
            if not observation.rotation_clear or not surface_path_clear(self.grid, [pose], self.p['robot_radius']):
                self._stop_wall_motion()
                self._end_corner_camera_view(now, failure='mouth_rotation_obstructed')
                return
            budget = min(self.wall_follower.settings.corner_view_budget_sec-self.wall_view_spent-view.elapsed(now),
                         self.p['time_limit_sec']-(now-self.started))
            # Prefer a view from here. Allow one short, verified step only if it
            # restores sight of the same face. The return arc is checked when used.
            for step in ((0.,) if view.adjusted_entry else (0., .15)):
                approach = straight_poses(*pose[:2], heading, step)
                if step and (not drive_clear or not surface_path_clear(self.grid, approach, self.p['robot_radius'])):
                    break
                aim = self.visual_coverage.aim_at_recess(
                    self.grid, *approach[-1][:2], heading, view.angle, view.patches, view.rate, budget-step/view.speed)
                if aim is None:
                    continue
                view.angle = aim.angle
                if step:
                    view.lead += step-distance
                    view.adjusted_entry = True
                self.get_logger().info(f'Right-wall camera aim: {math.degrees(aim.angle):.0f} degrees, '
                                       f'{len(aim.patches)}/{len(view.patches)} planned patches, extra lead {step:.2f} m.')
                break
            if aim is None:
                self._stop_wall_motion()
                self._end_corner_camera_view(now, failure='mouth_target_not_reacquired_within_budget')
                return
        if drive_clear and view.phase == 'rejoining':
            angle = math.remainder(view.heading-yaw, math.tau)
            drive_clear = angle > 0. and surface_path_clear(
                self.grid, return_arc_poses(*pose, angle, view.return_radius), self.p['robot_radius'])
        ros_time = self.get_clock().now().nanoseconds*1e-9
        previous = view.phase
        linear, turn = view.command(xy, yaw, now, ros_time, linear_stopped=linear_stopped, stopped=stopped,
                                    rotation_clear=observation.rotation_clear, drive_clear=drive_clear)
        self.reason = 'right_wall_corner_view_' + view.phase
        if previous != view.phase:
            self.get_logger().info(f'Right-wall recess inspection: {previous} -> {view.phase}.')
        if self.wall_last_position is not None:
            progress = math.dist(self.wall_last_position, xy)
            if .002 <= progress <= .25:
                self.wall_travel += progress
        self.wall_last_position = xy
        self._publish_wall_velocity(linear, turn)
        if view.phase in ('complete', 'blocked'):
            self._end_corner_camera_view(now)
            if view.phase == 'blocked':
                self._finish('right_wall_corner_view_return_timeout')

    def _right_wall_tick(self, now):
        scan = self.wall_scan
        settings = self.wall_follower.settings
        try:
            pose = self._robot_pose()
            tf = self.tf.lookup_transform(self.p['base_frame'], scan.header.frame_id, Time()).transform
            t, q = tf.translation, tf.rotation
            observation = observe_walls(scan, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w), self.p['robot_radius'],
                                        settings.target_distance_m, settings.leg_gap_m)
        except (TransformException, ValueError):
            observation = None
        if observation is None:
            self._stop_wall_motion()
            if self.empty_since is None:
                self.empty_since = now
                self.get_logger().warning('Waiting for valid forward LiDAR readings and their base transform.')
            elif now-self.empty_since >= self.p['no_goal_timeout_sec']:
                self._finish('right_wall_scan_sectors_unavailable')
            return
        self.empty_since = None
        self.wall_virtual_links_max = max(self.wall_virtual_links_max, observation.virtual_links)
        follower = self.wall_follower
        previous = follower.state
        odom_pose = self.wall_odom.pose.pose
        q = odom_pose.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        xy = odom_pose.position.x, odom_pose.position.y
        if self.wall_camera_view is not None:
            self._corner_camera_tick(now, pose, xy, yaw, observation)
            return
        if (previous == 'following' and observation.right_wall is not None
                and abs(observation.right_wall.heading) <= math.radians(20.)
                and observation.front_distance > settings.corner_distance_m
                and self._start_corner_camera_view(pose, xy, yaw, now, observation)):
            self._corner_camera_tick(now, pose, xy, yaw, observation)
            return
        angles = self.visual_coverage.camera_angles
        linear, angular = follower.command(observation, yaw, now, position=xy, grid=self.grid,
                                           map_pose=pose, robot_radius=self.p['robot_radius'],
                                           camera_half_fov=min(-angles[0], angles[-1]))
        self.reason = 'right_wall_' + follower.state
        if previous != follower.state:
            self.get_logger().info(f'Right-wall scan control: {previous} -> {follower.state}.')
            if previous == 'approaching_protrusion' and follower.state == 'viewing_protrusion':
                self.wall_corner_exit = xy, now
            elif previous in ('approaching_protrusion', 'viewing_protrusion') and not follower.pass_completed:
                self.wall_corner_exit = None
                self.get_logger().info('Protrusion pass interrupted before rejoining the outgoing face.')
            elif previous == 'rounding_corner' and follower.state in ('following', 'searching_right_wall'):
                self.wall_corner_exit = xy, now
            elif follower.state not in ('following', 'searching_right_wall'):
                self.wall_corner_exit = None
        if follower.state == 'blocked':
            wall_gap = observation.right_wall.distance if observation.right_wall is not None else math.inf
            self.get_logger().warning(f'Right-wall stop: {follower.failure}; front {observation.front_distance:.2f} m, '
                                      f'right wall {wall_gap:.2f} m.')
            self._finish('right_wall_' + follower.failure)
            return
        if not linear:
            self.wall_progress_checkpoint = None
        else:
            checkpoint = self.wall_progress_checkpoint
            if checkpoint is None or math.dist(xy, checkpoint[0]) >= self.p['translation_progress_m']:
                self.wall_progress_checkpoint = xy, now
            elif now-checkpoint[1] >= self.p['translation_stall_timeout_sec']:
                self._finish('right_wall_no_translation_progress')
                return
        if self.wall_last_position is not None:
            distance = math.dist(xy, self.wall_last_position)
            if .002 <= distance <= .25 and follower.state in (
                    'following', 'rounding_corner', 'approaching_protrusion', 'viewing_protrusion'):
                self.wall_travel += distance
        self.wall_last_position = xy
        if self.wall_start is None and follower.state == 'following':
            self.wall_start = pose
        if (self.wall_start is not None and self.wall_travel >= 3. and
                math.dist(pose[:2], self.wall_start[:2]) <= .45 and
                abs(math.remainder(pose[2]-self.wall_start[2], math.tau)) <= .7):
            self._finish('right_wall_loop_complete')
            return
        self._publish_wall_velocity(linear, angular)

    def _spin_allowed(self, x, y):
        return not any(math.hypot(x - sx, y - sy) < self.p['spin_retry_distance']
                       for sx, sy in self.spin_blocked_positions)

    def _mapping_tick(self, now):
        """Plan off the ROS callback thread so sensor/stop watchdogs stay live."""
        if self.corner_arrival is not None:
            corner, arrived_at = self.corner_arrival
            if self.scan_seen <= arrived_at:
                return
            self.corner_arrival = None
            self.inspected_corners.append(corner)
            self.get_logger().info(f'Corner inspected at ({corner[0]:.2f}, {corner[1]:.2f}).')
        if self.planning_future is not None:
            if not self.planning_future.done():
                if now - self.planning_started > 8.0:
                    self._finish('mapping_planner_timeout')
                return
            future, self.planning_future = self.planning_future, None
            try:
                plan = future.result()
                self.mapping_blocked_since = None
                x, y, _ = self._robot_pose()
                self.mapping_metrics = dict(
                    planning_sec=round(now-self.planning_started, 3),
                    frontier_cells=plan.frontier_cells,
                    reachable_cells=plan.reachable_cells,
                    candidates=plan.candidate_count,
                    corner_viewpoints=len(plan.corner_goals),
                    uninspected_corners=plan.uninspected_corners)
                self.mapping_plan = plan
                # Snapshot planning may span a SLAM correction. Recheck the
                # footprint and boundary against the newest map.
                goal = next((g for g in plan.corner_goals if
                             (not plan.goals or g.path_distance <= NEARBY_CORNER_ROUTE_M)
                             and self._mapping_goal_valid(g, x, y)), None)
                if goal is None:
                    goal = next((g for g in plan.goals if self._mapping_goal_valid(g, x, y)), None)
            except StartPositionBlocked as error:
                # Initial SLAM cells can settle after readiness. Stay stationary
                # and retry briefly; never bypass the footprint clearance check.
                if self.mapping_blocked_since is None:
                    self.mapping_blocked_since = now
                    self.get_logger().warning(
                        f'Mapping blocked: {error}. No movement requested; '
                        'waiting up to 10s for map updates. If persistent, stop '
                        'the session and check the start area and map/TF alignment.')
                if now - self.mapping_blocked_since >= 10.0:
                    self._finish(f'start_position_blocked:{error}')
                else:
                    self.reason = f'waiting_for_start_clearance:{error}'
                    self.next_plan = now + 1.0
                return
            except Exception as error:
                self._finish(f'planning_failed:{error}')
                return
            if goal is not None:
                self.empty_since = None
                if isinstance(goal, CornerGoal):
                    self.get_logger().info(
                        f'Inspecting right-angle corner ({goal.corner[0]:.2f}, {goal.corner[1]:.2f}) '
                        f'from ({goal.x:.2f}, {goal.y:.2f}), route {goal.path_distance:.2f} m.')
                else:
                    self.get_logger().info(
                        f'Fast mapping: {len(plan.goals)} viewpoints, '
                        f'next ({goal.x:.2f}, {goal.y:.2f}), '
                        f'route {goal.path_distance:.2f} m, gain/time {goal.score:.3f}')
                self._send_navigation(goal)
                return
            if plan.goals or plan.corner_goals:
                # Changed geometry: recompute rather than issue a stale goal.
                self.next_plan = now + self.p['planning_interval_sec']
                return
            if (plan.frontier_cells or plan.uninspected_corners) and self.blacklist.active(now):
                self.reason = 'waiting_for_mapping_goal_retry'
                self.empty_since = None
                self.next_plan = now + 1.0
                return
            if self.empty_since is None:
                self.empty_since, self.empty_map_updates = now, self.map_updates
            self.reason = 'checking_frontier_completion'
            if now-self.empty_since >= 5.0 and self.map_updates-self.empty_map_updates >= 3:
                # No reachable boundary certifies only this known-free component.
                # Blacklisting or narrow unapproachable openings is not completion.
                reason = ('reachable_frontiers_exhausted' if plan.frontier_cells == 0
                          else 'no_safe_frontier_viewpoint')
                self._finish(reason)
                return
            self.next_plan = now + self.p['planning_interval_sec']
        if now < self.next_plan:
            return
        try:
            x, y, yaw = self._robot_pose()
            exclusions = self.blacklist.active(now) + self.failure_counts.blocked()
            self.planning_started = now
            self.planning_future = self.planning_pool.submit(
                plan_mapping, self.grid, x, y, robot_yaw=yaw,
                robot_radius=self.p['robot_radius'],
                standoff=self.p['frontier_standoff'],
                min_cluster_cells=self.p['frontier_min_cells'],
                min_goal_distance=self.p['min_goal_distance'],
                max_cells=self.p['max_search_cells'], blacklist=exclusions,
                linear_speed=self.p['mapping_linear_speed'],
                angular_speed=self.p['mapping_angular_speed'],
                sensor_range=self.p['mapping_sensor_range'],
                inspected_corners=tuple(self.inspected_corners))
        except (TransformException, ValueError) as error:
            self._finish(f'planning_failed:{error}')

    def _mapping_goal_valid(self, goal, robot_x, robot_y):
        # Local clearance revalidation; Nav2 checks the entire current route.
        grid = self.grid
        cx, cy = grid.world_to_cell(goal.x, goal.y)
        radius = math.ceil(self.p['robot_radius']/grid.resolution) + 1
        for dy in range(-radius, radius+1):
            for dx in range(-radius, radius+1):
                if math.hypot(dx, dy)*grid.resolution > self.p['robot_radius'] + math.sqrt(0.5)*grid.resolution:
                    continue
                x, y = cx+dx, cy+dy
                if not grid.inside(x, y) or not 0 <= grid.data[y*grid.width+x] <= 25:
                    return False
        if math.hypot(goal.x-robot_x, goal.y-robot_y) < self.p['min_goal_distance']:
            return False
        if isinstance(goal, CornerGoal):
            return corner_visible(grid, (goal.x, goal.y), goal.corner)
        return frontier_near(grid, goal.x, goal.y, self.p['frontier_standoff']+0.5)

    def _dispatch(self, client, goal, kind, position=None):
        if self.phase != 'running' or self.pending_goal is not None or self.goal_handle is not None:
            return
        self.action_token += 1
        token = self.action_token
        self.action_kind, self.action_goal = kind, position
        self.action_started = self.last_progress = time.monotonic()
        self.action_map_updates = self.map_updates
        self.best_remaining = math.inf
        self.cancel_requested, self.action_cancel_reason = False, None
        self.reason = kind
        try:
            self.pending_goal = client.send_goal_async(
                goal, feedback_callback=lambda feedback: self._feedback(feedback, token))
            self.pending_goal.add_done_callback(lambda future: self._goal_response(future, token))
        except Exception as error:
            self.pending_goal = None
            self._finish(f'goal_send_failed:{error}')

    def _send_navigation(self, frontier, marker_id=None, *, surface_path=None):
        self.navigation_marker_id = marker_id
        self.navigation_surface_view = surface_path is not None
        self.navigation_surface_path = surface_path
        self.navigation_path = None
        self.navigation_plan_stamp = self.get_clock().now().nanoseconds
        self.initial_heading_aligned = False
        self.navigation_start_position = self._motion_position()
        self.translation_checkpoint = self.navigation_start_position
        self.translation_checkpoint_time = time.monotonic()
        self.navigation_start_area = sum(v >= 0 for v in self.grid.data)*self.grid.resolution**2
        self.navigation_is_coverage = frontier.frontier_size == 0 and marker_id is None
        if not self.p['mapping_only'] and self.observation_anchor is None:
            try:
                self.observation_anchor = self._robot_pose()[:2]
            except TransformException as error:
                self._finish(f'navigation_pose_unavailable:{error}')
                return
        if self.p['mapping_only']:
            self.mapping_corner = frontier.corner if isinstance(frontier, CornerGoal) else None
            self.mapping_observation = (None if self.mapping_corner is not None else
                                        (frontier.x, frontier.y, self.navigation_start_area))
        if surface_path is not None:
            self.surface_path_checked_map, self.surface_path_progress = self.map_updates, 0
            path = NavigationPath()
            path.header.frame_id = self.p['map_frame']
            path.header.stamp = self.get_clock().now().to_msg()
            for x, y, yaw in surface_path.poses:
                pose = PoseStamped()
                pose.header = path.header
                pose.pose.position.x, pose.pose.position.y = x, y
                pose.pose.orientation.z = math.sin(yaw/2)
                pose.pose.orientation.w = math.cos(yaw/2)
                path.poses.append(pose)
            self.navigation_path = path
            self.surface_path_pub.publish(path)
            goal = FollowPath.Goal(path=path, controller_id='SurfaceWave')
            self._dispatch(self.surface_path_client, goal, 'navigate', (frontier.x, frontier.y))
            return
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.p['map_frame']
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = frontier.x, frontier.y
        goal.pose.pose.orientation.z = math.sin(frontier.yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(frontier.yaw / 2.0)
        self._dispatch(self.nav, goal, 'navigate', (frontier.x, frontier.y))

    def _motion_position(self):
        """Measure physical translation in odom, independent of SLAM corrections."""
        try:
            tf = self.tf.lookup_transform(self.p['odom_frame'], self.p['base_frame'], Time())
            stamp = Time.from_msg(tf.header.stamp)
            age = (self.get_clock().now()-stamp).nanoseconds*1e-9
            if stamp.nanoseconds == 0 or not -.2 <= age <= self.p['tf_timeout_sec']:
                return None
            return tf.transform.translation.x, tf.transform.translation.y
        except TransformException:
            return None

    def _translation_stalled(self, now):
        position = self._motion_position()
        if position is None:
            # Do not infer lack of movement from missing/stale odometry.
            self.translation_checkpoint = None
            self.translation_checkpoint_time = now
            return False
        error = self._path_heading_error()
        if not self.initial_heading_aligned and error is not None:
            if abs(error) <= self.p['alignment_tolerance_rad']:
                self.initial_heading_aligned = True
                self.get_logger().info('Initial path heading aligned; checking translation progress.')
                self.translation_checkpoint, self.translation_checkpoint_time = position, now
                # Feedback-distance progress must start at the same point as
                # translation monitoring, excluding the initial turning time.
                self.last_progress = now
            elif now-self.action_started < self.p['initial_alignment_timeout_sec']:
                # Bounded grace only at the beginning of this navigation action.
                self.translation_checkpoint, self.translation_checkpoint_time = position, now
                return False
        previous = self.translation_checkpoint
        if previous is None or math.hypot(position[0]-previous[0], position[1]-previous[1]) >= self.p['translation_progress_m']:
            self.translation_checkpoint, self.translation_checkpoint_time = position, now
            self.last_progress = now
        stalled = now-self.translation_checkpoint_time >= self.p['translation_stall_timeout_sec']
        if stalled:
            self.get_logger().warning('No odom translation progress; cancelling the goal and replanning.')
        return stalled

    def _path(self, message):
        if (self.action_kind != 'navigate' or self.navigation_surface_path is not None or
                self.action_goal is None or not message.poses or
                message.header.frame_id.lstrip('/') != self.p['map_frame'].lstrip('/') or
                Time.from_msg(message.header.stamp).nanoseconds < self.navigation_plan_stamp):
            return
        end = message.poses[-1].pose.position
        if math.hypot(end.x-self.action_goal[0], end.y-self.action_goal[1]) <= .25:
            self.navigation_path = message

    def _path_heading_error(self):
        if self.navigation_path is None:
            return None
        try:
            x, y, yaw = self._robot_pose()
        except TransformException:
            return None
        points = [p.pose.position for p in self.navigation_path.poses]
        nearest = min(range(len(points)), key=lambda i: math.hypot(points[i].x-x, points[i].y-y))
        target = points[-1]
        for point in points[nearest:]:
            if math.hypot(point.x-x, point.y-y) >= .3:
                target = point
                break
        if math.hypot(target.x-x, target.y-y) < .05:
            return None
        bearing = math.atan2(target.y-y, target.x-x)
        return math.atan2(math.sin(bearing-yaw), math.cos(bearing-yaw))

    def _send_spin(self):
        try:
            self.spin_origin = self._robot_pose()[:2]
        except (TransformException, ValueError) as error:
            self._finish(f'spin_pose_unavailable:{error}')
            return
        goal = Spin.Goal()
        goal.target_yaw = float(self.p['spin_angle'])
        goal.time_allowance = Duration(sec=int(self.p['spin_timeout_sec']))
        self._dispatch(self.spin, goal, 'spin')

    def _feedback(self, message, token):
        if token != self.action_token or self.action_kind != 'navigate':
            return
        remaining = (message.feedback.distance_to_goal if self.navigation_surface_path is not None
                     else message.feedback.distance_remaining)
        # Nav2 may send zero before a usable global path exists. Do not let that
        # initial value permanently pin the minimum while the robot is moving.
        if math.isfinite(remaining) and remaining > 0.05 and remaining < self.best_remaining - 0.05:
            self.best_remaining, self.last_progress = remaining, time.monotonic()

    def _goal_response(self, future, token):
        if token != self.action_token:
            # Never leave a delayed accepted action running after a newer session.
            try:
                handle = future.result()
                if handle.accepted:
                    handle.cancel_goal_async()
            except Exception:
                pass
            return
        self.pending_goal = None
        try:
            handle = future.result()
        except Exception as error:
            self._finish(f'goal_response_failed:{error}')
            return
        if not handle.accepted:
            self.last_action_result = dict(action=self.action_kind, accepted=False,
                                           error_msg='Nav2 rejected the goal')
            if self.phase == 'running':
                self.last_action_error = dict(self.last_action_result)
            self.get_logger().warning(f'{self.action_kind} goal was rejected; replanning')
            self._action_complete(False)
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self._action_result(f, token))
        if self.phase != 'running' or self.cancel_requested:
            self._request_cancel()

    def _action_result(self, future, token):
        if token != self.action_token:
            return
        try:
            result = future.result()
            success = (result.status == GoalStatus.STATUS_SUCCEEDED and
                       getattr(result.result, 'error_code', 0) == 0)
            code = getattr(result.result, 'error_code', 0)
            detail = getattr(result.result, 'error_msg', '')
            if self.action_kind == 'spin' and code == getattr(Spin.Result, 'COLLISION_AHEAD', 703):
                detail = detail or 'COLLISION_AHEAD: rotation footprint could not be certified clear'
            self.last_action_result = dict(action=self.action_kind, status=int(result.status),
                                           error_code=int(code), error_msg=detail)
            if not success and self.action_cancel_reason is None and self.phase == 'running':
                self.last_action_error = dict(self.last_action_result)
            if not success and self.action_cancel_reason != 'frontier_observed':
                self.get_logger().warning(f'{self.action_kind} failed: status={result.status}, '
                                          f'error_code={code}, error_msg={detail}')
        except Exception as error:
            self.get_logger().warning(f'Action result unavailable: {error}')
            self._finish('action_result_unavailable')
            return
        self.goal_handle = None
        if self.p['mapping_only'] and self.phase == 'running' and not success:
            if self.action_kind == 'spin':
                self._finish('observation_rotation_failed')
                return
            if getattr(result.result, 'error_code', 0) == 102:
                self._finish('navigation_tf_error')
                return
        self._action_complete(success)

    def _action_complete(self, success):
        stop_for_stalls = False
        corner, self.mapping_corner = self.mapping_corner, None
        marker_redirect = self.action_cancel_reason in ('marker_candidate', 'marker_confirmed')
        surface_path_failed = False
        if self.visual_goal_start is not None:
            if success and self.phase == 'running' and not self.cancel_requested:
                # Let delayed camera frames from the final heading arrive
                # during the normal planning interval before judging the view.
                self.visual_arrived = self.visual_goal_start
            self.visual_goal_start = None
        if self.navigation_surface_path is not None:
            empty = NavigationPath()
            empty.header = self.navigation_path.header
            self.surface_path_pub.publish(empty)
            self.navigation_surface_path = None
            surface_path_failed = not success and self.phase == 'running' and not marker_redirect
            if surface_path_failed:
                self.surface_path_retry_after = time.monotonic() + 20.
                self.get_logger().info('Surface exploration path ended early; resuming normal Nav2 route planning.')
        if self.phase == 'running' and self.action_kind == 'navigate' and not self.p['mapping_only']:
            position, start = self._motion_position(), self.navigation_start_position
            moved = (math.hypot(position[0]-start[0], position[1]-start[1])
                     if position is not None and start is not None else 0.)
            if self.action_cancel_reason == 'no_translation_progress':
                self.consecutive_stalls = 0 if moved >= .3 else self.consecutive_stalls + 1
                stop_for_stalls = self.consecutive_stalls >= self.p['max_consecutive_stalls']
        if self.phase == 'running' and self.action_kind == 'spin' and not success and not marker_redirect:
            if self.spin_origin is not None and self._spin_allowed(*self.spin_origin):
                self.spin_blocked_positions.append(self.spin_origin)
                self.spin_blocked_positions = self.spin_blocked_positions[-50:]
            self.need_spin = False
            self.reason = 'spin_failed_replanning_translation'
            self.get_logger().warning(
                'Observation spin failed; keeping collision checks and searching for a '
                'safe Nav2 translation. No more spin attempts at this position.')
        observed = self.action_cancel_reason == 'frontier_observed'
        if (not success and not observed and not marker_redirect and not surface_path_failed and
                self.action_goal is not None and self.phase == 'running'):
            self.blacklist.add(*self.action_goal, time.monotonic())
            self.failure_counts.add(*self.action_goal)
            if self.p['mapping_only']:
                self.mapping_observation = None
        if self.phase == 'running' and self.action_kind == 'navigate' and success:
            position = self._motion_position()
            start = self.navigation_start_position
            area = (sum(v >= 0 for v in self.grid.data)*self.grid.resolution**2
                    if self.grid is not None else None)
            no_effect = (start is not None and position is not None and
                         self.navigation_start_area is not None and area is not None and
                         math.hypot(position[0]-start[0], position[1]-start[1]) < self.p['translation_progress_m'] and
                         area <= self.navigation_start_area + .05)
            if no_effect and self.action_goal is not None:
                self.blacklist.add(*self.action_goal, time.monotonic())
                self.failure_counts.add(*self.action_goal)
                self.get_logger().warning(
                    'Nav2 succeeded without translation or map growth; excluding this goal temporarily.')
            else:
                self.successful_navigation_goals += 1
                self.consecutive_stalls = 0
                if corner is not None and not self.cancel_requested:
                    try:
                        viewpoint = self._robot_pose()[:2]
                    except (TransformException, ValueError):
                        viewpoint = None
                    if viewpoint is not None and corner_visible(self.grid, viewpoint, corner):
                        self.corner_arrival = (corner, time.monotonic())
                        self.reason = 'waiting_for_corner_scan'
                    else:
                        self.blacklist.add(*self.action_goal, time.monotonic())
                        self.failure_counts.add(*self.action_goal)
                        self.get_logger().warning('The reached pose has no clear view of the corner.')
            self.need_spin = (self.p['scan_after_goal'] and not self.p['mapping_only'] and self.visual_coverage is None and
                              not no_effect and not self.navigation_surface_view)
            if self.navigation_marker_id is not None and not self.cancel_requested:
                self.need_spin = False
                self.marker_verify_id = self.navigation_marker_id
                self.marker_verify_until = time.monotonic() + self.p['marker_verify_sec']
                self.marker_verify_stamp = self.get_clock().now().nanoseconds * 1e-9
                self.reason = f'verifying_marker:{self.marker_verify_id}'
                self.get_logger().info(f'Frontal view reached for marker ID {self.marker_verify_id}; '
                                       f'checking fresh frames for {self.p["marker_verify_sec"]:.1f}s.')
            if self.need_spin and not self.navigation_is_coverage:
                try:
                    x, y, _ = self._robot_pose()
                    anchor = self.observation_anchor
                    self.need_spin = anchor is None or math.hypot(
                        x-anchor[0], y-anchor[1]) >= self.p['observation_move_distance']
                    if not self.need_spin:
                        self.get_logger().info(
                            'Short frontier approach completed; continuing translation '
                            'before the next panoramic observation.')
                except TransformException:
                    self.need_spin = False
            if self.p['mapping_only'] and self.mapping_observation is not None:
                gx, gy, previous_area = self.mapping_observation
                known_area = sum(value >= 0 for value in self.grid.data)*self.grid.resolution**2
                # A successful pose with no map growth is not a productive view.
                # Brief cooldown permits later revisits after geometry changes.
                if known_area <= previous_area + 0.05:
                    self.blacklist.add(gx, gy, time.monotonic())
                    self.failure_counts.add(gx, gy)
                self.mapping_observation = None
        if observed:
            self.mapping_observation = None
        if self.phase == 'running' and self.action_kind == 'spin' and success:
            try:
                x, y, _ = self._robot_pose()
                self.observed_positions.append((x, y))
                self.observation_anchor = (x, y)
            except (TransformException, ValueError):
                pass
        self.action_kind = self.action_goal = None
        self.cancel_requested = False
        self.cancel_future = None
        self.action_cancel_reason = None
        self.next_plan = time.monotonic() + self.p['planning_interval_sec']
        self.navigation_marker_id = None
        if marker_redirect or surface_path_failed:
            self.next_plan = time.monotonic()
        if self.phase == 'running' and self.marker_verify_id is not None:
            self._publish_state()
        if stop_for_stalls:
            self._finish('repeated_navigation_stall')
            return
        if self.phase == 'stopping':
            self._save_and_complete()

    def _cancel_action(self, reason):
        if self.cancel_requested:
            return
        self.cancel_requested, self.action_cancel_reason = True, reason
        self.cancel_started = time.monotonic()
        self._request_cancel()

    def _request_cancel(self):
        if self.goal_handle is not None and self.cancel_future is None:
            try:
                self.cancel_future = self.goal_handle.cancel_goal_async()
                self.cancel_future.add_done_callback(self._cancel_response)
            except Exception as error:
                self.get_logger().error(f'Cancellation send failed: {error}')

    def _cancel_response(self, future):
        try:
            result = future.result()
            if not result.goals_canceling:
                self.get_logger().warning('Nav2 cancellation not acknowledged; waiting for terminal result.')
        except Exception as error:
            self.get_logger().warning(f'Cancellation response failed: {error}')
        # An acknowledgement is not termination. Keep the handle until its result.

    def _finish(self, reason):
        if self.phase in ('stopping', 'finished', 'error'):
            return
        now = time.monotonic()
        if self.phase == 'recovering':
            self.sensor_recovery_seconds += now-self.sensor_recovery_started
            self._end_corner_camera_view(self.sensor_recovery_started, reason)
        else:
            self._end_corner_camera_view(now, reason)
        self.phase, self.reason = 'stopping', reason
        self.cancel_started = now
        self.cancel_requested = True
        self._stop_wall_motion()
        self._request_cancel()
        self._publish_state()
        if self._motion_stop_confirmed(self.cancel_started):
            self._save_and_complete()

    def _save_visual_coverage(self):
        coverage = self.visual_coverage
        coverage.advance_reprojection(self.grid)
        states = coverage.patch_states(self.grid)
        observed, partial, unseen = (states[key] for key in ('observed', 'partial', 'unseen'))
        total = len(observed)+len(partial)+len(unseen)
        durations = sorted(row['planning_ms'] for row in self.visual_plans)
        scoring = sorted(row['visual_score_ms'] for row in self.visual_plans)
        metrics = dict(
            patch_size_m=coverage.patch_size, surface_patches=total,
            observed_patches=len(observed), unobserved_patches=len(partial)+len(unseen),
            partial_patches=len(partial), unseen_patches=len(unseen),
            observed_fraction=round(len(observed)/total, 3) if total else None,
            effective_camera_fov_deg=round(math.degrees(coverage.camera_angles[-1]-coverage.camera_angles[0]), 1),
            camera_fov_calibrated=coverage.camera_signature is not None,
            known_map_area_m2=round(sum(value >= 0 for value in self.grid.data)*self.grid.resolution**2, 2),
            processed_camera_poses=coverage.frames, coverage_reprojections=coverage.reprojections,
            marker_first_confirmed_sec=self.visual_target_times,
            planning_samples=len(durations),
            planning_p95_ms=durations[math.ceil(.95*len(durations))-1] if durations else None,
            visual_scoring_p95_ms=scoring[math.ceil(.95*len(scoring))-1] if scoring else None,
            wall_bias_goal_changes=sum(row['wall_bias_changed_goal'] for row in self.visual_plans),
            unseen_wall_goals=sum(row['phase'] in ('nearest_wall', 'unseen_wall') for row in self.visual_plans))
        overlay = self.output_dir/'wall-coverage.png'
        try:
            save_wall_coverage_map(self.grid, overlay, coverage.layers(self.grid, states))
            metrics['overlay_file'] = overlay.name
        except (OSError, ValueError) as error:
            self.get_logger().warning(f'Wall coverage PNG could not be saved: {error}')
        try:
            write_json(self.output_dir/'visual_coverage.json', dict(
                frame_id=self.p['map_frame'], metrics=metrics, plans=self.visual_plans,
                observed=sorted(observed), unobserved=sorted(partial | unseen),
                partial=sorted(partial), unseen=sorted(unseen)))
        except OSError as error:
            self.get_logger().warning(f'Visual coverage report could not be saved: {error}')
            metrics['report_error'] = str(error)
        return metrics

    def _save_and_complete(self, error=False):
        if self.saved:
            return
        stop_confirmed = not error and self._motion_stop_confirmed(time.monotonic())
        self.saved = True
        self.finished_at = time.monotonic()
        exported, failures = [], []
        if self.grid is not None:
            try:
                exported = [str(path) for path in save_map(self.grid, self.output_dir)]
            except (OSError, ValueError) as exception:
                failures.append(str(exception))
        else:
            failures.append('No map was received; map files could not be saved.')
        final_phase = 'error' if error or failures else 'finished'
        summary = self._state()
        if self.visual_coverage is not None and self.grid is not None:
            summary['visual_coverage'] = self._save_visual_coverage()
            self._publish_visual_coverage(time.monotonic())
        summary.update(state=final_phase, map_files=exported, export_errors=failures,
                       stop_confirmed=stop_confirmed)
        try:
            write_json(self.output_dir / 'summary.json', summary)
            # A terminal state promises that its atomic export is available.
            self.phase = final_phase
        except (OSError, ValueError) as exception:
            self.phase = 'error'
            self.get_logger().error(f'Could not save summary: {exception}')
        self.get_logger().info(f'Mission {self.phase}: {self.reason}; output {self.output_dir}')
        for failure in failures:
            self.get_logger().error(failure)
        self._publish_state()

    def _state(self):
        return {
            'state': self.phase, 'reason': self.reason,
            'mapping_only': self.p['mapping_only'],
            'visual_coverage_enabled': self.p['visual_coverage'],
            'right_wall': (dict(following=self.wall_start is not None,
                                control_state=self.wall_follower.state,
                                camera_view_phase=(self.wall_camera_view.phase if self.wall_camera_view else None),
                                camera_view_sec=round(self.wall_camera_seconds, 2),
                                recess_inspection_sec=round(self.wall_view_spent, 2),
                                recess_inspections_completed=self.wall_views_completed,
                                recess_inspections_aborted=self.wall_views_aborted,
                                route_m=round(self.wall_travel, 2), virtual_links_max=self.wall_virtual_links_max,
                                corner_frame=self.p['map_frame'],
                                detected_corners=self.wall_detected_corners)
                           if self.p['right_wall'] else None),
            'consecutive_stalls': self.consecutive_stalls,
            'permanently_excluded_regions': len(self.failure_counts.blocked()),
            'initial_heading_aligned': self.initial_heading_aligned,
            'sensor_recovery_count': self.sensor_recovery_count,
            'sensor_recovery_sec': round(self.sensor_recovery_seconds, 2),
            'mapping_metrics': (dict(self.mapping_metrics, inspected_corners=list(self.inspected_corners))
                                if self.p['mapping_only'] else self.mapping_metrics),
            'exploration_metrics': self.exploration_metrics,
            'last_action_result': self.last_action_result,
            'last_action_error': self.last_action_error,
            'successful_navigation_goals': self.successful_navigation_goals,
            'blocked_spin_positions': len(self.spin_blocked_positions),
            'elapsed_sec': 0.0 if self.started is None else round(
                (self.finished_at if self.finished_at is not None else time.monotonic()) - self.started, 2),
            'time_limit_sec': 0.0 if self.p['mapping_only'] or self.p['visual_coverage'] else self.p['time_limit_sec'],
            'target_ids': sorted(self.target_ids), 'target_count': len(self.target_ids),
            'target_goal': 0 if self.p['mapping_only'] or self.p['visual_coverage'] else self.p['target_count'],
            'readiness': self.last_readiness,
            'output_dir': str(self.output_dir), 'action': self.action_kind,
            'marker_verify_id': self.marker_verify_id,
            'marker_verify_stamp': self.marker_verify_stamp,
        }

    def _publish_state(self):
        state = self._state()
        msg = String()
        msg.data = json.dumps(state, ensure_ascii=False)
        self.state_pub.publish(msg)
        # Persist field diagnostics even if a launch/process failure prevents a
        # final summary. Avoid fsync on each steady-clock watchdog callback.
        signature = (state['state'], state['reason'], state['action'],
                     json.dumps(state['last_action_result'], sort_keys=True), len(self.wall_detected_corners))
        now = time.monotonic()
        if signature != self.last_state_signature or now - self.last_state_export >= 5.0:
            try:
                write_json(self.output_dir / 'state.json', state)
                self.last_state_signature, self.last_state_export = signature, now
            except (OSError, ValueError) as error:
                if now - self.last_export_warning >= 10.0:
                    self.get_logger().warning(f'Could not persist state diagnostics: {error}')
                    self.last_export_warning = now

    def destroy_node(self):
        self.planning_pool.shutdown(wait=False, cancel_futures=True)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = Explorer()
    def terminate(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # CLI normally calls mission/stop before terminating the launch group.
        node.get_logger().warning('Interrupted. Requesting Nav2 cancellation before exit.')
        if rclpy.ok():
            node._finish('shutdown')
            deadline = time.monotonic() + node.p['cancel_timeout_sec']
            while rclpy.ok() and node.phase == 'stopping' and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
        if not node.saved:
            node.reason = 'shutdown:cancel_unconfirmed'
            node._save_and_complete(error=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
