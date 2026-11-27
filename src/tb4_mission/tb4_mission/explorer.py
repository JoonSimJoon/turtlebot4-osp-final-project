"""TurtleBot4 mission orchestration through Nav2's collision-checked actions."""

import json
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import signal
import time

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid, Path as NavigationPath
import rclpy
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration as RclpyDuration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .frontier import GridMap, find_coverage_goal, find_frontiers, planning_context
from .fast_frontier import plan_mapping, frontier_near, StartPositionBlocked
from .map_io import save_map, write_json
from .mission_logic import (GoalBlacklist, GoalFailureCounts, confirmed_target_ids,
                            exploration_exhaustion_reason, terminal_reason, exploration_utility)


class Explorer(Node):
    def __init__(self):
        super().__init__('explorer')
        defaults = {
            'output_dir': str(Path.home() / 'tb4_results'),
            'map_frame': 'map', 'base_frame': 'base_link', 'odom_frame': 'odom',
            'map_topic': 'map', 'scan_topic': 'scan',
            'autostart': False, 'time_limit_sec': 600.0, 'target_count': 3,
            'mapping_only': False,
            'mapping_linear_speed': 0.20, 'mapping_angular_speed': 0.60,
            'mapping_sensor_range': 3.0,
            'robot_radius': 0.22, 'frontier_min_cells': 4,
            'frontier_standoff': 0.35, 'min_goal_distance': 0.35,
            'preferred_goal_distance': 1.0, 'observation_move_distance': 0.8,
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
        for key in ('time_limit_sec', 'target_count', 'robot_radius',
                    'goal_timeout_sec', 'progress_timeout_sec', 'scan_timeout_sec',
                    'map_timeout_sec', 'perception_timeout_sec', 'cancel_timeout_sec',
                    'spin_timeout_sec', 'max_search_cells', 'planning_interval_sec',
                    'sensor_recovery_timeout_sec', 'sensor_recovery_stable_sec',
                    'mapping_linear_speed', 'mapping_angular_speed', 'mapping_sensor_range',
                    'coverage_spacing', 'coverage_observation_radius',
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
        self.create_subscription(Bool, 'mission/perception_ready', self._perception, 10)
        self.create_service(Trigger, 'mission/start', self._start_service)
        self.create_service(Trigger, 'mission/stop', self._stop_service)
        self.reset_client = self.create_client(Trigger, 'mission/reset_targets')
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.spin = ActionClient(self, Spin, 'spin')
        self.lifecycle_clients = [self.create_client(GetState, self.p[key]) for key in
                                  ('navigator_lifecycle_service', 'behavior_lifecycle_service')]
        self.lifecycle_active = [False, False]
        self.lifecycle_updated = [0.0, 0.0]
        self.lifecycle_futures = [None, None]
        self.lifecycle_requested = [0.0, 0.0]
        self.reported_readiness = None
        self.tf = Buffer(cache_time=RclpyDuration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf, self)
        self.grid = None
        self.map_seen = self.scan_seen = self.perception_seen = 0.0
        self.perception_ready = False
        self.phase, self.reason = 'waiting', 'waiting_for_sensors_and_nav2'
        self.target_ids = set()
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
        self.mapping_plan = None
        self.planning_future = None
        self.planning_started = 0.0
        self.mapping_blocked_since = None
        self.planning_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='frontier')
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
        self.need_spin = self.p['initial_spin'] and not self.p['mapping_only']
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

    def _targets(self, msg):
        if self.phase != 'running':
            return
        try:
            self.target_ids = confirmed_target_ids(json.loads(msg.data))
        except (ValueError, TypeError):
            self.get_logger().warning('Ignoring invalid mission/targets message')

    def _perception(self, msg):
        self.perception_seen, self.perception_ready = time.monotonic(), bool(msg.data)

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
        if not self.p['mapping_only'] and (not self.perception_ready or
                now - self.perception_seen > self.p['perception_timeout_sec']):
            return False, 'camera_lidar_perception_not_ready'
        if not all(self.lifecycle_active) or any(now - updated > 4.0 for updated in self.lifecycle_updated):
            return False, 'nav2_lifecycle_not_active'
        if not self.nav.server_is_ready() or not self.spin.server_is_ready():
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
        self.get_logger().info('Mission started; Nav2 controls all movement.')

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
        if self.phase in ('starting', 'running', 'recovering') and not self.p['mapping_only']:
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
            if self.pending_goal is None and self.goal_handle is None:
                self._save_and_complete()
            elif now - self.cancel_started > self.p['cancel_timeout_sec']:
                self.phase = 'error'
                self.reason += ':cancel_unconfirmed'
                self.get_logger().error('Nav2 did not confirm stop. Check robot and use its emergency stop if needed.')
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
        if self.pending_goal is not None or self.goal_handle is not None:
            if self.cancel_requested:
                if now - self.cancel_started > self.p['cancel_timeout_sec']:
                    self._finish('action_cancel_timeout')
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
            elif (self.p['mapping_only'] and self.action_kind == 'navigate' and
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
        if self.p['mapping_only']:
            self._mapping_tick(now)
            return
        self._exploration_tick(now)

    def _begin_sensor_recovery(self, now, detail):
        self.phase, self.reason = 'recovering', 'sensor_recovery:' + detail
        self.sensor_recovery_started = now
        self.sensor_ready_since = None
        self.sensor_recovery_count += 1
        if self.pending_goal is not None or self.goal_handle is not None:
            self._cancel_action('sensor_recovery')
        self.get_logger().warning(
            f'Readiness lost ({detail}); cancelling motion and waiting up to '
            f'{self.p["sensor_recovery_timeout_sec"]:.1f}s for stable recovery.')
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
            self.phase, self.reason = 'running', 'sensor_recovered_replanning'
            self.empty_since = None
            self.need_spin = False
            self.mapping_observation = None
            self.next_plan = now
            self.get_logger().info('Sensors and Nav2 stable; previous action ended. Replanning exploration.')
            self._publish_state()

    def _exploration_tick(self, now):
        if now < self.next_plan:
            return
        self.next_plan = now + self.p['planning_interval_sec']
        try:
            x, y, yaw = self._robot_pose()
            context = planning_context(self.grid, x, y, robot_radius=self.p['robot_radius'],
                                       max_cells=self.p['max_search_cells'])
            self.exploration_metrics = dict(context.diagnostics)
            self.exploration_metrics.update(frontier_goals=0, coverage_goal=False)
            if self.need_spin:
                self.need_spin = False
                if context.diagnostics['reason'] == 'ready' and self._spin_allowed(x, y):
                    self._send_spin()
                    return
                self.get_logger().info(
                    'Skipping observation spin at this blocked/uncertified position; '
                    'looking for a safe translation goal.')
            exclusions = self.blacklist.active(now) + self.failure_counts.blocked()
            # Apply distance preference during candidate selection, not after
            # ranking: a cluster may contain both near and farther viewpoints.
            goals = []
            preferred_distance = max(self.p['preferred_goal_distance'], self.p['min_goal_distance'])
            for distance in dict.fromkeys((preferred_distance, self.p['min_goal_distance'])):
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
            goal = goals[0] if goals else None
            if goal is None:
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
            self.exploration_metrics['coverage_goal'] = not goals and goal is not None
        except (TransformException, ValueError) as error:
            self._finish(f'planning_failed:{error}')
            return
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
            observations=len(self.observed_positions),
            spin_blocked=not self._spin_allowed(x, y))
        self._finish(reason)

    def _spin_allowed(self, x, y):
        return not any(math.hypot(x - sx, y - sy) < self.p['spin_retry_distance']
                       for sx, sy in self.spin_blocked_positions)

    def _mapping_tick(self, now):
        """Plan off the ROS callback thread so sensor/stop watchdogs stay live."""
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
                    candidates=plan.candidate_count)
                self.mapping_plan = plan
                # Snapshot planning may span a SLAM correction. Recheck the
                # footprint and boundary against the newest map.
                goal = next((g for g in plan.goals if
                             self._mapping_goal_valid(g, x, y)), None)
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
                self.get_logger().info(
                    f'Fast mapping: {len(plan.goals)} viewpoints, '
                    f'next ({goal.x:.2f}, {goal.y:.2f}), '
                    f'route {goal.path_distance:.2f} m, gain/time {goal.score:.3f}')
                self._send_navigation(goal)
                return
            if plan.goals:
                # Changed geometry: recompute rather than issue a stale goal.
                self.next_plan = now + self.p['planning_interval_sec']
                return
            if plan.frontier_cells and self.blacklist.active(now):
                self.reason = 'waiting_for_frontier_retry'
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
                sensor_range=self.p['mapping_sensor_range'])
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
        return (math.hypot(goal.x-robot_x, goal.y-robot_y) >= self.p['min_goal_distance'] and
                frontier_near(grid, goal.x, goal.y, self.p['frontier_standoff']+0.5))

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

    def _send_navigation(self, frontier):
        self.navigation_path = None
        self.navigation_plan_stamp = self.get_clock().now().nanoseconds
        self.initial_heading_aligned = False
        self.navigation_start_position = self._motion_position()
        self.translation_checkpoint = self.navigation_start_position
        self.translation_checkpoint_time = time.monotonic()
        self.navigation_start_area = sum(v >= 0 for v in self.grid.data)*self.grid.resolution**2
        self.navigation_is_coverage = frontier.frontier_size == 0
        if not self.p['mapping_only'] and self.observation_anchor is None:
            try:
                self.observation_anchor = self._robot_pose()[:2]
            except TransformException as error:
                self._finish(f'navigation_pose_unavailable:{error}')
                return
        if self.p['mapping_only']:
            known_area = sum(value >= 0 for value in self.grid.data) * self.grid.resolution ** 2
            self.mapping_observation = (frontier.x, frontier.y, known_area)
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
        stalled = now-self.translation_checkpoint_time >= self.p['translation_stall_timeout_sec']
        if stalled:
            self.get_logger().warning('No odom translation progress; cancelling the goal and replanning.')
        return stalled

    def _path(self, message):
        if (self.action_kind != 'navigate' or self.action_goal is None or not message.poses or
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
        remaining = message.feedback.distance_remaining
        if math.isfinite(remaining) and remaining < self.best_remaining - 0.05:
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
        if self.phase == 'running' and self.action_kind == 'navigate' and not self.p['mapping_only']:
            position, start = self._motion_position(), self.navigation_start_position
            moved = (math.hypot(position[0]-start[0], position[1]-start[1])
                     if position is not None and start is not None else 0.)
            if self.action_cancel_reason == 'no_translation_progress':
                self.consecutive_stalls = 0 if moved >= .3 else self.consecutive_stalls + 1
                stop_for_stalls = self.consecutive_stalls >= self.p['max_consecutive_stalls']
        if self.phase == 'running' and self.action_kind == 'spin' and not success:
            if self.spin_origin is not None and self._spin_allowed(*self.spin_origin):
                self.spin_blocked_positions.append(self.spin_origin)
                self.spin_blocked_positions = self.spin_blocked_positions[-50:]
            self.need_spin = False
            self.reason = 'spin_failed_replanning_translation'
            self.get_logger().warning(
                'Observation spin failed; keeping collision checks and searching for a '
                'safe Nav2 translation. No more spin attempts at this position.')
        observed = self.action_cancel_reason == 'frontier_observed'
        if not success and not observed and self.action_goal is not None and self.phase == 'running':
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
            self.need_spin = self.p['scan_after_goal'] and not self.p['mapping_only'] and not no_effect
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
        self.phase, self.reason = 'stopping', reason
        self.cancel_started = time.monotonic()
        self.cancel_requested = True
        self._request_cancel()
        self._publish_state()
        if self.pending_goal is None and self.goal_handle is None:
            self._save_and_complete()

    def _save_and_complete(self, error=False):
        if self.saved:
            return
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
        summary.update(state=final_phase, map_files=exported, export_errors=failures,
                       stop_confirmed=not error and self.pending_goal is None and self.goal_handle is None)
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
            'consecutive_stalls': self.consecutive_stalls,
            'permanently_excluded_regions': len(self.failure_counts.blocked()),
            'initial_heading_aligned': self.initial_heading_aligned,
            'sensor_recovery_count': self.sensor_recovery_count,
            'mapping_metrics': self.mapping_metrics,
            'exploration_metrics': self.exploration_metrics,
            'last_action_result': self.last_action_result,
            'last_action_error': self.last_action_error,
            'successful_navigation_goals': self.successful_navigation_goals,
            'blocked_spin_positions': len(self.spin_blocked_positions),
            'elapsed_sec': 0.0 if self.started is None else round(
                (self.finished_at if self.finished_at is not None else time.monotonic()) - self.started, 2),
            'time_limit_sec': 0.0 if self.p['mapping_only'] else self.p['time_limit_sec'],
            'target_ids': sorted(self.target_ids), 'target_count': len(self.target_ids),
            'target_goal': 0 if self.p['mapping_only'] else self.p['target_count'],
            'readiness': self.last_readiness,
            'output_dir': str(self.output_dir), 'action': self.action_kind,
        }

    def _publish_state(self):
        state = self._state()
        msg = String()
        msg.data = json.dumps(state, ensure_ascii=False)
        self.state_pub.publish(msg)
        # Persist field diagnostics even if a launch/process failure prevents a
        # final summary. Avoid fsync on each steady-clock watchdog callback.
        signature = (state['state'], state['reason'], state['action'],
                     json.dumps(state['last_action_result'], sort_keys=True))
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
