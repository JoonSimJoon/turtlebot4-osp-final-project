"""TurtleBot4 mission orchestration with Nav2 and scan-based wall following."""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import math
from pathlib import Path
import signal
import time

import numpy as np
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, TwistStamped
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
from std_msgs.msg import Bool, Float64, String
from std_srvs.srv import Empty, Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .box_resume import probe_scan_clear, saved_boxes
from .box_boundary import LegWallEvidence, exclude_leg_wall_boxes
from .box_route import BoxRouteGrid
from .route_look import plan_with_look
from .box_tour import plan_tour
from .box_inspection import BoxInspection, BoxVisit, find_boxes, match_box_markers
from .corner_inspection import CornerGoal, NEARBY_CORNER_ROUTE_M, corner_visible, right_angle_corners
from .frontier import FrontierGoal, GridMap, find_coverage_goal, find_frontiers, planning_context, find_marker_approach
from .fast_frontier import plan_mapping, frontier_near, StartPositionBlocked
from .map_io import save_map, save_wall_coverage_map, write_json
from .launch_config import NAV_GOAL_XY_TOLERANCE
from .marker_geometry import rotate_vector, scale_camera_intrinsics, transform_point
from .straight_wall import StraightWallFollower
from .wall_bypass import WallLapTrace
from .corner_diagonal import rotation
from .right_wall import follows_survey_axis, side_sweep
from .right_wall import (CornerCameraView, LegGuideMemory, RecessInspection, RightWallFollower,
                         WallLine, WallSettings, observe_walls)
from .wall_perimeter import PerimeterBand
from .perimeter_entry import PerimeterEntry, supported_side, prefer_later_handoff
from .surface_navigation import SurfaceNavigation, surface_path_clear
from .wall_revisit import next_view as next_wall_view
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
            'autostart': False, 'time_limit_sec': 600.0, 'target_count': 3, 'stop_on_target_count': True,
            'mapping_only': False, 'surface_view': False, 'visual_coverage': False, 'approach_markers': False,
            'right_wall': False, 'straight_wall': False, 'resume_boxes': '', 'restart_boxes': False,
            'box_evidence': False, 'box_wall_fallback': False,
            'slam_tour': False, 'route_look': False, 'marker_cost': False, 'marker_keep_near': False, 'diagonal_tour': False,
            'simulation_clock': False, 'survey_wall_on_lap': False, 'compact_survey': False, 'wall_faces': False, 'path_only': False, 'survey_min_deg': 45,
            'inspect_boxes_beside_wall': False, 'box_require_four_faces': False, 'box_wall_clearance_m': .55, 'box_wall_range_m': 8.,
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
        self.box_inspection = None
        self.box_handoff_at = None
        self.box_visits = []
        self.deferred_boxes = []
        self.retry_wall_mission = self.p['right_wall'] and self.p['straight_wall']
        self.box_retry_at = None
        self.box_route_job = None
        self.box_tour_job = None
        self.box_tour_ready = False
        self.box_view_job = None
        self.box_detour = None
        self.box_detour_retry_at = 0.
        self.box_blocked_since = None
        self.box_blocked_scan = None
        self.wall_loop_completed = False
        self.box_queue = []
        self.box_wall_samples = []
        self.leg_wall = LegWallEvidence()
        self.leg_guide_memory = LegGuideMemory()
        self.box_candidates = []
        self.confirmed_locations = {}
        if self.p['inspect_boxes_beside_wall'] and not self.p['right_wall']:
            raise ValueError('Box inspection requires a right-wall lap')
        if not math.isfinite(self.p['box_wall_clearance_m']) or self.p['box_wall_clearance_m'] <= 0.:
            raise ValueError('Box-to-wall clearance must be positive')
        if not math.isfinite(self.p['box_wall_range_m']) or self.p['box_wall_range_m'] <= self.p['box_wall_clearance_m']:
            raise ValueError('Box inspection range must exceed wall clearance')
        self.wall_follower = None
        if self.p['right_wall']:
            settings = WallSettings(**{name: self.p[f'wall_{name}'] for name in wall_defaults})
            if min(settings.corner_standoff_m, settings.outside_min_distance_m) <= self.p['robot_radius']+.06:
                raise ValueError('Corner standoff must exceed the LiDAR rotation clearance')
            self.wall_follower = StraightWallFollower(settings) if self.p['straight_wall'] else RightWallFollower(settings)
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
        if self.p['surface_view'] or self.p['inspect_boxes_beside_wall']:
            self.surface_path_client = ActionClient(self, FollowPath, 'follow_path')
            self.surface_path_pub = self.create_publisher(
                NavigationPath, 'mission/box_path' if self.p['inspect_boxes_beside_wall'] else 'mission/wave_path', 1)
        if self.visual_coverage is not None:
            self.visual_coverage_pub = self.create_publisher(MarkerArray, 'mission/visual_coverage', latched)
            self.create_subscription(CameraInfo, self.p['camera_info_topic'], self._visual_camera_info,
                                     qos_profile_sensor_data)
        if self.surface_navigation is not None and not self.p['path_only']:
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
        self.wall_perimeter = None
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
        self.perimeter_entry = PerimeterEntry() if self.p['slam_tour'] else None
        self.wall_start = None
        self.wall_lap_trace = WallLapTrace()
        self.wall_bypass_points = []
        self.mapped_row_ticks = 0
        self.mapped_side_ticks = 0
        self.uneven_side_ticks = 0
        self.tracked_side_ticks = 0
        self.row_tf_misses = 0
        self.row_tf_bridges = 0
        self.wall_start_odom = None
        self.wall_start_travel = 0.
        self.wall_history = []
        self.last_wall_frame_ns = -1
        self.wall_attempts = []
        self.revisit_goal = None
        self.revisit_arrival = None
        self.revisit_stage = 0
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
        self.corner_scan_stamp = None
        self.pending_scan_corners = []
        self.wall_corner_exit = None
        self.wall_camera_view = None
        self.side_camera_view = None
        self.next_side_view_distance = 0.
        self.side_view_spacing = 1.7
        self.wall_view_checked_at = -math.inf
        self.wall_view_spent = 0.
        self.wall_camera_seconds = 0.
        self.wall_views_completed = 0
        self.wall_views_aborted = 0
        self.wall_views_skipped = 0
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
        self.retry_result_at = None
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
        self.resume_localized = False
        self.probe_phase = None
        if self.p['resume_boxes']:
            if not self.retry_wall_mission or not self.p['inspect_boxes_beside_wall']:
                raise ValueError('Box resume requires the post-lap box inspection profile')
            self.box_queue, self.box_visits, self.wall_detected_corners, targets = saved_boxes(
                self.p['resume_boxes'], self.p['map_frame'], restart=self.p['restart_boxes'],
                require_four_faces=self.p['box_require_four_faces'])
            self.box_candidates = [v.box for v in self.box_queue + self.box_visits]
            self.confirmed_locations = {i: (t['x'], t['y']) for i, t in targets.items()}
            self.wall_loop_completed = True
            self.probe_phase = 'settle'
            self.probe_pose_stamp = self.probe_stop_stamp = 0
            self.probe_retry_at = 0.
            self.probe_update = None
            self.nomotion_client = self.create_client(Empty, 'request_nomotion_update')
            self.create_subscription(PoseWithCovarianceStamped, 'amcl_pose', self._resume_pose, latched)
            self.get_logger().info(f'Loaded {len(self.box_queue)} candidates; checking against the saved map.')
        self.sim_tick = None
        if self.p['simulation_clock']:
            self.sim_tick = self.create_publisher(Float64, '/tb4_sim/control_tick', 1)
        self.previous_tick = self._now()
        self.tick_gap = 0.
        self.invalid_scan_count = 0
        # Hardware and bag playback keep the independent steady watchdog.
        clock = self.get_clock() if self.sim_tick else Clock(clock_type=ClockType.STEADY_TIME)
        self.timer = self.create_timer(.2, self._paced_tick if self.sim_tick else self._tick, clock=clock)
        self.get_logger().info('Mission waiting. Use mission/start, or enable autostart.')

    def _now(self):
        if self.p.get('simulation_clock'):
            return self.get_clock().now().nanoseconds*1e-9
        return time.monotonic()

    def _stamp(self):
        return self._now() if self.p.get('simulation_clock') else time.time()

    def _paced_tick(self):
        # Signal completed control work, never a predicted pose or simulator truth.
        now = self._now()
        self._tick()
        if self.started is not None:
            self.sim_tick.publish(Float64(data=now))

    def _resume_pose(self, msg):
        pose = msg.pose.pose
        q = pose.orientation
        if (msg.header.frame_id == self.p['map_frame'] and Time.from_msg(msg.header.stamp).nanoseconds > 0
                and all(math.isfinite(v) for v in (pose.position.x, pose.position.y))
                and math.isclose(math.hypot(q.x, q.y, q.z, q.w), 1., abs_tol=.01)):
            self.resume_localized = True
            self.probe_pose_stamp = max(self.probe_pose_stamp, Time.from_msg(msg.header.stamp).nanoseconds)

    def _probe_clear(self, direction, distance):
        try:
            pose = self._robot_pose()
            heading = pose[2] if direction > 0 else pose[2]+math.pi
            path = straight_poses(*pose[:2], heading, distance)
            scan = self.wall_scan
            tf = self.tf.lookup_transform(self.p['base_frame'], scan.header.frame_id, Time()).transform
            t, q = tf.translation, tf.rotation
            return (surface_path_clear(self.grid, path, self.p['robot_radius']) and
                    probe_scan_clear(scan, (t.x, t.y), (q.x, q.y, q.z, q.w), direction, distance,
                                     self.p['robot_radius']))
        except (TransformException, ValueError):
            return False

    def _probe_stop(self, phase, detail):
        self._stop_wall_motion()
        self.probe_phase = phase
        self.probe_stop_stamp = self.get_clock().now().nanoseconds
        self.get_logger().info(f'Resume localization: {detail}')

    def _probe_tick(self, now):
        """One bounded odometry-measured excursion before the first box route."""
        phase = self.probe_phase
        self.reason = 'resume_localization_' + phase
        odom = self.wall_odom
        p, q = odom.pose.pose.position, odom.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        if phase in ('settle', 'turnaround', 'update'):
            self._stop_wall_motion()
            twist = odom.twist.twist
            if (abs(twist.linear.x) >= .02 or abs(twist.angular.z) >= .06 or
                    Time.from_msg(odom.header.stamp).nanoseconds <= self.probe_stop_stamp):
                return
            if phase == 'update':
                if self.probe_pose_stamp > self.probe_stop_stamp:
                    self.probe_phase = None
                    self.reason = 'post_lap_box_inspection'
                    self.get_logger().info('Resume localization: fresh AMCL pose received; planning box route.')
                elif now >= self.probe_retry_at and self.nomotion_client.service_is_ready():
                    if self.probe_update is not None and not self.probe_update.done():
                        self.nomotion_client.remove_pending_request(self.probe_update)
                    self.probe_update = self.nomotion_client.call_async(Empty.Request())
                    self.probe_retry_at = now+2.
                return
            if phase == 'settle':
                self.probe_origin = (p.x, p.y, yaw)
            self.probe_phase = 'forward' if phase == 'settle' else 'return'
            self.probe_leg_started = now
        x, y, heading = self.probe_origin
        dx, dy = p.x-x, p.y-y
        along = dx*math.cos(heading)+dy*math.sin(heading)
        forward = self.probe_phase == 'forward'
        remaining = .12-along if forward else along
        if (not math.isfinite(along) or abs(math.remainder(yaw-heading, math.tau)) > .15 or
                abs(dy*math.cos(heading)-dx*math.sin(heading)) > .04 or now-self.probe_leg_started >= 4.5):
            self._probe_stop('update', 'motion deviated or timed out; requesting stationary update')
        elif remaining <= .01:
            self._probe_stop('turnaround' if forward else 'update', f'{self.probe_phase} leg complete ({along:.3f} m)')
        elif not self._probe_clear(1 if forward else -1, remaining+.04):
            self._probe_stop('update', f'{self.probe_phase} path unavailable; requesting stationary update')
        else:
            self._publish_wall_velocity(.05 if forward else -.05, 0.)

    def _map(self, msg):
        if msg.header.frame_id.lstrip('/') != self.p['map_frame'].lstrip('/'):
            return
        q, origin = msg.info.origin.orientation, msg.info.origin.position
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        try:
            self.grid = GridMap(msg.info.width, msg.info.height, msg.info.resolution,
                                origin.x, origin.y, yaw, tuple(msg.data))
            self.map_seen = self._now()
            self.map_updates += 1
            if self.p['right_wall'] and (self.wall_perimeter is None or self.wall_perimeter.grid != self.grid):
                self.wall_perimeter = PerimeterBand(self.grid)
            if self.map_updates == 1 and self.p['resume_boxes']:
                kept = exclude_leg_wall_boxes(self.grid, [v.box for v in self.box_queue], self.wall_detected_corners,
                                              self.p['box_wall_clearance_m'], self.p['wall_leg_gap_m'],
                                              perimeter=self.wall_perimeter)
                kept_ids = {id(box) for box in kept}
                self.box_queue = [visit for visit in self.box_queue if id(visit.box) in kept_ids]
                self.box_candidates = kept + [v.box for v in self.box_visits]
                self.get_logger().info(f'After the chair-leg wall check: {len(kept)} pending boxes.')
                if not kept:
                    self.probe_phase = None
                    self.target_ids.update(self.confirmed_locations)
                    self._finish('right_wall_loop_complete')
        except ValueError as error:
            self.get_logger().warning(f'Ignoring invalid map: {error}')

    def _scan(self, msg):
        if msg.ranges and msg.header.frame_id and msg.range_max > msg.range_min:
            self.scan_seen = self._now()
            if self.p['right_wall']:
                self.wall_scan = msg
        else:
            self.invalid_scan_count += 1

    def _wall_odometry(self, msg):
        self.wall_odom = msg
        self.wall_odom_received = self._now()

    def _targets(self, msg):
        box_recovery = self.phase == 'recovering' and self.p['inspect_boxes_beside_wall']
        if self.phase != 'running' and not box_recovery:
            return
        try:
            payload = json.loads(msg.data)
            self.target_ids = confirmed_target_ids(payload)
            if self.p['inspect_boxes_beside_wall'] and isinstance(payload, dict) and payload.get('frame_id') == self.p['map_frame']:
                self.confirmed_locations = {t['id']: (float(t['x']), float(t['y'])) for t in payload.get('targets', [])
                                            if confirmed_target_ids({'targets': [t]})}
                if self.box_inspection is not None:
                    match_box_markers(self.box_candidates, self.confirmed_locations, grid=self.grid,
                                      clearance=self.p['robot_radius']+.09,
                                      scan_points=() if box_recovery else self.box_inspection.live_points)
            if self.visual_coverage is not None and self.started is not None:
                for marker_id in self.target_ids:
                    self.visual_target_times.setdefault(marker_id, round(self._now()-self.started, 2))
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
            self.marker_candidates_seen = self._now()
        except (ValueError, TypeError, AttributeError):
            self.get_logger().warning('Ignoring invalid marker candidate message')

    def _perception(self, msg):
        self.perception_seen, self.perception_ready = self._now(), bool(msg.data)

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
        if now-self.last_surface_observation < .18:
            return
        if self.p.get('path_only') and self.visual_camera_frame:
            try:
                mount = self.tf.lookup_transform(self.p['odom_frame'], self.visual_camera_frame, Time())
            except TransformException:
                return
            pose = PoseStamped()
            pose.header = mount.header
            t = mount.transform.translation
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = t.x, t.y, t.z
            pose.pose.orientation = mount.transform.rotation
            self.camera_view_pose = pose
        if self.camera_view_pose is None:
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
            if self.p.get('wall_faces') and not self.p.get('path_only'):
                # Use the optical pose at image capture, not repeated control ticks.
                stamp_ns = Time.from_msg(message.header.stamp).nanoseconds
                dx, dy, _ = rotate_vector(forward, rotation)
                if stamp_ns > self.last_wall_frame_ns and math.hypot(dx, dy) > .1:
                    x, y, _ = transform_point(point, translation, rotation)
                    mx, my, offset = self.visual_coverage.camera_mount
                    yaw = math.atan2(dy, dx)-offset
                    c, s = math.cos(yaw), math.sin(yaw)
                    self.wall_history.append((x-c*mx+s*my, y-s*mx-c*my, yaw))
                    self.last_wall_frame_ns = stamp_ns
            if self.box_inspection is not None and self.box_inspection.arrived is not None:
                x, y, _ = transform_point(point, translation, rotation)
                dx, dy, _ = rotate_vector(forward, rotation)
                if math.hypot(dx, dy) > .1:
                    self.box_inspection.record_frame(self.grid, (x, y), math.atan2(dy, dx),
                                                     Time.from_msg(message.header.stamp).nanoseconds*1e-9)
            if self.visual_coverage is not None:
                if self.visual_coverage.camera_signature is not None:
                    self.visual_coverage.record_frame(self.grid, point, forward, translation, rotation)
                    if (self.wall_follower is not None and self.wall_follower.protrusion_exit is not None
                            and self.wall_follower.protrusion_exit.phase == 'observe_tip'
                            and math.hypot(*forward[:2]) >= .1):
                        self.wall_follower.protrusion_exit.record_frame(
                            Time.from_msg(message.header.stamp).nanoseconds*1e-9,
                            point[:2], math.atan2(forward[1], forward[0]))
                    camera_turn = self.side_camera_view or self.wall_camera_view
                    if camera_turn is not None and math.hypot(*forward[:2]) >= .1:
                        stamp = Time.from_msg(message.header.stamp).nanoseconds*1e-9
                        yaw = math.atan2(forward[1], forward[0])-self.visual_coverage.camera_mount[2]
                        camera_turn.record_frame(stamp, yaw)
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
            self.lifecycle_updated[index] = self._now()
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
        if self.grid is None or (not self.p.get('resume_boxes') and now - self.map_seen > self.p['map_timeout_sec']):
            return False, 'map_missing_or_stale'
        if self.p.get('resume_boxes') and not self.resume_localized:
            return False, 'waiting_for_initial_pose_in_saved_map'
        if now - self.scan_seen > self.p['scan_timeout_sec']:
            return False, 'scan_missing_or_stale'
        inspecting = self.box_inspection is not None or bool(self.box_queue or self.deferred_boxes)
        if inspecting and not self.surface_path_client.server_is_ready():
            return False, 'box_navigation_not_ready'
        # Box travel uses LiDAR and localization. At the viewpoint, only
        # capture-time camera poses can credit a face, and observe() bounds the wait.
        camera_required = not self.p['mapping_only'] and (
            not self.p['right_wall'] or (self.p.get('wall_faces') and not self.p.get('path_only')))
        if camera_required and (not self.perception_ready or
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
        if (self.p.get('path_only') or self.p.get('wall_faces')) and (
                not self.visual_camera_frame or self.visual_coverage.camera_signature is None):
            return False, 'waiting_for_camera_calibration'
        if not self.p['mapping_only'] and not self.p.get('path_only') and not self.reset_client.service_is_ready():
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
        ready, detail = self._readiness(self._now())
        if not ready:
            return False, detail
        self.started = self._now()
        self.wall_started = time.monotonic()
        if self.p['mapping_only']:
            self.phase, self.reason = 'running', 'planning_mapping'
            self.get_logger().info('Mapping started; Nav2 controls all movement.')
            return True, 'Mapping started'
        if self.p.get('path_only'):
            self._begin_exploration()
            return True, 'Started geometry-only simulation'
        self.reset_retry_at = self.started
        self.phase, self.reason = 'starting', 'resetting_targets'
        self.target_ids.clear()
        self._request_target_reset()
        self._publish_state()
        return True, 'Start accepted; clearing targets before autonomous motion.'

    def _request_target_reset(self):
        try:
            self.reset_future = self.reset_client.call_async(Trigger.Request())
            self.reset_future.add_done_callback(self._reset_done)
        except Exception as error:
            self._reset_failed(error)

    def _reset_failed(self, error):
        if self.retry_wall_mission:
            self.reset_future = None
            self.reset_retry_at = self._now()+2.
            self.get_logger().warning(f'Target reset pending, retrying before motion: {error}')
        else:
            self._finish(f'target_reset_failed: {error}')

    def _reset_done(self, future):
        if self.phase != 'starting':
            return
        try:
            result = future.result()
            if not result.success:
                raise RuntimeError(result.message)
        except Exception as error:
            self._reset_failed(error)
            return
        self._begin_exploration()

    def _begin_exploration(self):
        self.phase, self.reason = 'running', 'planning_exploration'
        self.target_ids.clear()
        if self.p.get('resume_boxes'):
            self.target_ids.update(self.confirmed_locations)
            self.reason = 'post_lap_box_inspection'
            self.get_logger().info('Localization ready. Resuming box inspection.')
            return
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
        now = self._now()
        self.tick_gap = now-self.previous_tick
        self.previous_tick = now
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
        if (not self.retry_wall_mission and self.phase in ('starting', 'running', 'recovering') and not self.p['mapping_only']
                and (self.visual_coverage is None or self.p['right_wall'])):
            reason = terminal_reason(now - self.started, self.target_ids,
                                     self.p['time_limit_sec'], self.p['target_count'],
                                     stop_on_target_count=self.p['stop_on_target_count'])
            if reason:
                self._finish(reason)
                return
        if self.phase == 'starting':
            if self.retry_wall_mission:
                if self.reset_future is None and now >= self.reset_retry_at and self.reset_client.service_is_ready():
                    self._request_target_reset()
            elif now - self.started > 5.0:
                self._finish('target_reset_timeout')
            return
        if self.phase == 'stopping':
            self._stop_wall_motion()
            if self._motion_stop_confirmed(now):
                self._save_and_complete()
            elif (not (self.retry_wall_mission and self.reason == 'right_wall_loop_complete')
                  and now - self.cancel_started > self.p['cancel_timeout_sec']):
                self.phase = 'error'
                self.reason += ':cancel_unconfirmed'
                self.get_logger().error('Robot stop could not be confirmed.')
                self._save_and_complete(error=True)
            return
        if self.phase == 'motion_unconfirmed':
            self._stop_wall_motion()
            if self.goal_handle is not None and self.retry_result_at is not None and now >= self.retry_result_at:
                self._watch_action_result(self.goal_handle, self.action_token)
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
        if self.p.get('wall_faces') and self.p.get('path_only'):
            try:
                self.wall_history.append(self._robot_pose())
            except (TransformException, ValueError):
                self._begin_sensor_recovery(now, 'wall_view_pose_unavailable')
                return
        if self.probe_phase is not None:
            self._probe_tick(now)
            return
        if self.surface_navigation is not None:
            self._record_visible_surfaces(now)
        if self.visual_coverage is not None:
            self._publish_visual_coverage(now)
        if self.p['right_wall'] and not self.wall_loop_completed and now - self.wall_corner_checked_at >= 1.:
            self._record_wall_corners(now)
        if self.pending_goal is not None or self.goal_handle is not None:
            if self.cancel_requested:
                if self.retry_wall_mission:
                    self._stop_wall_motion()
                elif now - self.cancel_started > self.p['cancel_timeout_sec']:
                    self._finish('action_cancel_timeout')
                return
            if self.box_inspection is not None:
                box = self.box_inspection.box
                try:
                    pose = self._robot_pose()
                    box.record_position(pose[:2])
                except (TransformException, ValueError):
                    self._begin_sensor_recovery(now, 'box_pose_unavailable')
                    return
                if box.stop_for_marker and (box.approached or self.box_inspection.phase != 'approaching_marker'):
                    self._cancel_action('box_within_2m' if box.approached else 'box_switch_to_approach')
                    return
                # At the photographed position, let the observation controller
                # align the actual camera. Wait for FollowPath to release the base.
                if (self.goal_handle is not None and self.box_inspection.phase == 'approaching'
                        and math.dist(pose[:2], self.box_inspection.view.xy) <= NAV_GOAL_XY_TOLERANCE):
                    self._stop_wall_motion()
                    self._log_box_route('handoff_to_camera_alignment', dict(base_xy=list(pose[:2])))
                    self._cancel_action('box_camera_alignment')
                    return
            if (self.navigation_marker_id in self.target_ids and self.action_kind == 'navigate'):
                self._cancel_action('marker_confirmed')
                return
            if self._interrupt_for_marker(now):
                return
            if self.navigation_surface_path is not None:
                if self.box_inspection is not None:
                    self._monitor_box_route(now)
                    if self.cancel_requested or self.phase != 'running':
                        return
                elif self.map_updates != self.surface_path_checked_map:
                    self.surface_path_checked_map = self.map_updates
                    if not self._remaining_surface_path_clear():
                        self._cancel_action('surface_path_blocked')
                        return
            if self.pending_goal is not None and now - self.action_started > self.p['goal_response_timeout_sec']:
                if self.retry_wall_mission:
                    self._stop_wall_motion()
                    self._cancel_action('goal_acceptance_timeout')
                else:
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
        if self.wall_loop_completed and self.p['inspect_boxes_beside_wall']:
            self._box_tick(now)
            return
        if self.p['right_wall']:
            self._right_wall_tick(now)
            return
        self._exploration_tick(now)

    def _log_reception(self, event, reason, now):
        ros_now = self.get_clock().now().nanoseconds*1e-9
        def age(last):
            return round(now-last, 4) if math.isfinite(last) and last > 0 else None

        snapshot = {'event': event, 'reason': reason, 'unix_sec': self._stamp(), 'monotonic_sec': now,
                    'episode': self.sensor_recovery_count, 'tick_gap_sec': round(self.tick_gap, 4),
                    'scan_receive_age_sec': age(self.scan_seen), 'odom_receive_age_sec': age(self.wall_odom_received),
                    'map_receive_age_sec': age(self.map_seen), 'perception_receive_age_sec': age(self.perception_seen),
                    'perception_ready': self.perception_ready, 'invalid_scans_total': self.invalid_scan_count}
        for name, msg in [('scan', self.wall_scan), ('odom', self.wall_odom)]:
            stamp = Time.from_msg(msg.header.stamp).nanoseconds*1e-9 if msg is not None else None
            snapshot[name+'_stamp_sec'] = stamp
            snapshot[name+'_header_age_sec'] = round(ros_now-stamp, 4) if stamp else None
        self.get_logger().info('Sensor reception: ' + json.dumps(snapshot, allow_nan=False))

    def _begin_sensor_recovery(self, now, detail):
        self._stop_wall_motion()
        if self.probe_phase is not None:
            self._probe_stop('update', 'sensor interruption; requesting stationary update after recovery')
        # An unsent plan can finish while stopped. Dispatch still rechecks the
        # current pose, latest LiDAR and grid when all sensors are ready again.
        keep_plan = (self.box_route_job is not None and not self.box_route_job[2]
                     and self.goal_handle is None and self.pending_goal is None)
        self._discard_box_detour()
        # View searches also compute their full route now. They only run while
        # stationary and their result is checked against fresh evidence below.
        if self.goal_handle is not None or self.pending_goal is not None:
            self._discard_box_view_job()
        if self.box_inspection is not None or self.box_queue:
            self._log_box_route('sensor_stop', dict(source=detail, ahead_m=None))
        if self.box_route_job is not None and not keep_plan:
            self.box_route_job[1].cancel()
            self.box_route_job = None
        self.wall_last_position = None
        self.marker_verify_id = None
        if self.box_inspection is not None and not keep_plan:
            self.box_inspection.interrupt(retry_goal=True)
        self.phase, self.reason = 'recovering', 'sensor_recovery:' + detail
        self.sensor_recovery_started = now
        self.sensor_ready_since = None
        self.sensor_recovery_count += 1
        self._log_reception('stop', detail, now)
        if self.pending_goal is not None or self.goal_handle is not None:
            self._cancel_action('sensor_recovery')
        wait = 'until stable recovery' if self.retry_wall_mission else f'up to {self.p["sensor_recovery_timeout_sec"]:.1f}s'
        self.get_logger().warning(f'Readiness lost ({detail}); cancelling motion and waiting {wait}.')
        if self.wall_camera_view is not None:
            self.get_logger().info(f'Right-wall recess inspection paused during {self.wall_camera_view.phase}.')
        self._publish_state()

    def _recovery_tick(self, now):
        active = self.pending_goal is not None or self.goal_handle is not None
        if self.retry_wall_mission:
            self._stop_wall_motion()
        if not self.retry_wall_mission and active and now-self.cancel_started > self.p['cancel_timeout_sec']:
            self.phase, self.reason = 'error', 'sensor_recovery_cancel_unconfirmed'
            self._save_and_complete(error=True)
            return
        previous = self.last_readiness
        ready, self.last_readiness = self._readiness(now)
        if previous != self.last_readiness:
            self._log_reception('readiness_change', self.last_readiness, now)
        if not ready or active:
            self.sensor_ready_since = None
        elif self.sensor_ready_since is None:
            self.sensor_ready_since = now
        if not self.retry_wall_mission and now-self.sensor_recovery_started >= self.p['sensor_recovery_timeout_sec']:
            self._log_reception('timeout', self.last_readiness, now)
            self._finish('sensor_recovery_timeout:' + self.last_readiness)
            return
        if (self.sensor_ready_since is not None and
                now-self.sensor_ready_since >= self.p['sensor_recovery_stable_sec']):
            duration = now-self.sensor_recovery_started
            self.sensor_recovery_seconds += duration
            if self.side_camera_view is not None:
                view = self.side_camera_view
                view.started += duration
                view.phase_started += duration
                if view.phase == 'observing':
                    view.frames = 0
                    view.capture_stamp = self.get_clock().now().nanoseconds*1e-9
            if self.wall_camera_view is not None:
                self.wall_camera_view.resume(now, self.sensor_recovery_started,
                                             self.get_clock().now().nanoseconds*1e-9)
                self.get_logger().info(f'Right-wall recess inspection resuming at {self.wall_camera_view.phase}.')
            if self.box_inspection is None and self.wall_follower is not None and self.wall_follower.protrusion_exit is not None:
                route = self.wall_follower.protrusion_exit
                route.started += duration
                if route.phase == 'observe_tip':
                    route.phase, route.frames = 'settle_at_tip', 0
            if self.wall_follower is not None and self.wall_follower.state == 'seeking_setback_wall':
                self.wall_follower.probe_started += duration
                self.wall_follower.probe_wall = self.wall_follower.probe_stamp = None
            self._log_reception('resume', self.last_readiness, now)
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
        now = self._now()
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
            pose = self._robot_pose()
            x, y = pose[:2]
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
            self._remember_corner(corner, now, 'map')

    def _remember_corner(self, xy, observed_at, source, hit=None, scan_stamp_ns=None):
        elapsed = round(observed_at-self.started, 2)
        record = None
        best = math.inf
        for seen in self.wall_detected_corners:
            distance = math.hypot(xy[0]-seen['x'], xy[1]-seen['y'])
            tolerance = .12 if source == 'lidar' and 'lidar' in seen['sources'] else .20
            if distance <= tolerance and distance < best:
                record, best = seen, distance
        if record is None:
            record = dict(x=xy[0], y=xy[1], first_seen_sec=elapsed, sources=[])
            self.wall_detected_corners.append(record)
            self.get_logger().info(f'Right-angle corner observed at ({xy[0]:.2f}, {xy[1]:.2f}) '
                                   f'in {self.p["map_frame"]} ({source}).')
        if source not in record['sources']:
            record['sources'].append(source)
        record['first_seen_sec'] = min(record['first_seen_sec'], elapsed)
        if hit is None or scan_stamp_ns <= record.get('last_scan_stamp_ns', -1):
            return
        if 'lidar_observations' not in record:
            record.update(x=xy[0], y=xy[1])
        record.update(lidar_observations=record.get('lidar_observations', 0)+1,
                      last_scan_sec=elapsed, last_scan_stamp_ns=scan_stamp_ns,
                      last_corner_shape=hit.shape, last_angle_deg=round(hit.angle_deg, 1))
        record['box_candidate'] = record.get('box_candidate', False) or hit.shape == 'convex'

    def _record_scan_corners(self, scan, hits, now):
        stamp = Time.from_msg(scan.header.stamp)
        if stamp.nanoseconds != self.corner_scan_stamp:
            self.corner_scan_stamp = stamp.nanoseconds
            interval = scan.time_increment
            if not math.isfinite(interval) or interval < 0.:
                interval = 0.
            for hit in hits:
                angle = scan.angle_min+hit.beam*scan.angle_increment
                distance = scan.ranges[hit.beam]
                point = (distance*math.cos(angle), distance*math.sin(angle), 0.)
                beam_time = stamp+RclpyDuration(seconds=hit.beam*interval)
                self.pending_scan_corners.append((now, stamp.nanoseconds, scan.header.frame_id, beam_time, point, hit))
        pending = []
        for item in self.pending_scan_corners:
            observed_at, scan_stamp_ns, frame, beam_time, point, hit = item
            try:
                transform = self.tf.lookup_transform(self.p['map_frame'], frame, beam_time).transform
            except TransformException:
                # TF can trail a scan during a turn. Retry without blocking motion.
                if now-observed_at < 1.:
                    pending.append(item)
                continue
            t, q = transform.translation, transform.rotation
            try:
                xy = transform_point(point, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w))[:2]
            except ValueError:
                continue
            if not all(map(math.isfinite, xy)):
                continue
            self._remember_corner(xy, observed_at, 'lidar', hit, scan_stamp_ns)
        self.pending_scan_corners = pending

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

    def _motion_stop_confirmed(self, now, stopped_at=None):
        if self.pending_goal is not None or self.goal_handle is not None:
            return False
        if not self.wall_motion_sent:
            return True
        stopped_at = self.cancel_started if stopped_at is None else stopped_at
        if (self.wall_odom_received <= stopped_at+.20 or now-self.wall_odom_received > .5 or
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
        rate = min(settings.inspection_turn_rad_s, self.p['mapping_angular_speed'])
        speed = min(settings.follow_speed_m_s, self.p['mapping_linear_speed'])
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
            pending = view.patches
            if self.visual_coverage.reprojection is None:
                pending = pending-self.visual_coverage.observed
            for step in ((0.,) if view.adjusted_entry else (0., .15)):
                approach = straight_poses(*pose[:2], heading, step)
                if step and (not drive_clear or not surface_path_clear(self.grid, approach, self.p['robot_radius'])):
                    break
                aim = self.visual_coverage.aim_at_recess(
                    self.grid, *approach[-1][:2], heading, view.angle, pending, view.rate, budget-step/view.speed)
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

    def _wall_scan_pose(self, stamp, allow_nearby):
        if not stamp.nanoseconds:
            return None
        try:
            try:
                tf = self.tf.lookup_transform(self.p['map_frame'], self.p['base_frame'], stamp)
            except TransformException:
                # A scan may arrive just before its odometry TF. Only accept a
                # neighboring transform if motion at the farthest leg is sub-cell.
                if not allow_nearby or self.wall_odom is None or self.grid is None:
                    return None
                tf = self.tf.lookup_transform(self.p['map_frame'], self.p['base_frame'], Time())
                lag = (stamp.nanoseconds-Time.from_msg(tf.header.stamp).nanoseconds)*1e-9
                dt = abs(lag)
                odom_dt = abs(stamp.nanoseconds-Time.from_msg(self.wall_odom.header.stamp).nanoseconds)*1e-9
                twist = self.wall_odom.twist.twist
                motion = dt*(math.hypot(twist.linear.x, twist.linear.y)+2.5*abs(twist.angular.z))
                # When TF trails the scan, allow up to one odometry freshness
                # window. Never relax the half-cell displacement bound.
                if not (-.06 <= lag <= .10 and odom_dt <= .10 and motion <= self.grid.resolution/2):
                    return None
                if lag > .06:
                    self.row_tf_bridges += 1
            t, q = tf.transform.translation, tf.transform.rotation
            dx, dy, _ = rotate_vector((1., 0., 0.), (q.x, q.y, q.z, q.w))
            return t.x, t.y, math.atan2(dy, dx)
        except TransformException:
            return None

    def _wall_observation(self, *, record_corners, follow_obstacle_rows=False):
        scan = self.wall_scan
        settings = self.wall_follower.settings
        stamp = Time.from_msg(scan.header.stamp)
        scan_map_pose = self._wall_scan_pose(stamp, follow_obstacle_rows)
        if follow_obstacle_rows and scan_map_pose is None:
            self.row_tf_misses += 1
        try:
            tf = self.tf.lookup_transform(self.p['base_frame'], scan.header.frame_id, Time()).transform
            t, q = tf.translation, tf.rotation
            pass_margin = settings.pass_right_margin_m if self.p.get('straight_wall') or self.box_inspection else None
            observation = observe_walls(
                scan, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w), self.p['robot_radius'],
                settings.target_distance_m, settings.leg_gap_m, pass_right_margin=pass_margin,
                detection_range_m=settings.detection_range_m, follow_obstacle_rows=follow_obstacle_rows,
                grid=self.grid, scan_map_pose=scan_map_pose, perimeter=self.wall_perimeter,
                guide_memory=self.leg_guide_memory if follow_obstacle_rows else None,
                corner_range_m=self.p['box_wall_range_m']+1.5 if self.p['inspect_boxes_beside_wall'] else 2.5,
                record_corners=record_corners and stamp.nanoseconds != self.corner_scan_stamp)
            if (record_corners and self.p['inspect_boxes_beside_wall'] and observation is not None
                    and observation.leg_boundary):
                self.leg_wall.record(observation.leg_boundary, scan_map_pose, stamp.nanoseconds)
            return observation
        except (TransformException, ValueError):
            return None

    def _survey_side(self, pose, yaw, observation, now):
        view = self.side_camera_view
        if view is None:
            if self.p.get('path_only') or self.p.get('wall_faces'):
                if self.wall_start_odom is None:
                    return False
                axis = self.wall_start_odom[2]
                if self.p.get('wall_faces'):
                    entry = self.perimeter_entry
                    was_cross = entry.cross_axis
                    axis = entry.survey_heading(self.grid, self.wall_travel, self.wall_start[2], axis)
                    if entry.cross_axis and not was_cross:
                        self.get_logger().info('Right-wall survey axis: SLAM indicates a longer perpendicular wall.')
                if not follows_survey_axis(yaw, axis):
                    return False
            compact = self.p.get('compact_survey', False)
            budget = .13 if compact else .25
            if self.wall_travel < self.next_side_view_distance:
                return False
            if self.p.get('wall_faces'):
                sweep = side_sweep(observation, self.wall_follower.state)
                if sweep is None:
                    return False
                angle, self.side_view_spacing = sweep
                self.next_side_view_distance = self.wall_travel+.10
            else:
                if (self.wall_camera_seconds > budget*(now-self.started)
                        or self.wall_follower.state != 'following'
                        or not observation.rotation_clear or observation.front_distance < 1.2):
                    return False
                self.next_side_view_distance = self.wall_travel+.25
                angle = self.visual_coverage.side_view_angle(
                    self.grid, pose, minimum_deg=self.p.get('survey_min_deg', 45))
            if angle is None or not surface_path_clear(self.grid, [pose], self.p['robot_radius']):
                return False
            view = CornerCameraView(yaw, angle, self.p['mapping_angular_speed'], now,
                                    count_during_turn=self.p.get('path_only', False),
                                    turn_gain=3.5 if compact else 1.5)
            self.side_camera_view = view
            self.wall_progress_checkpoint = None
            self.get_logger().info(f'Right-wall camera survey: turn {math.degrees(angle):.0f} degrees.')
        measured = self.wall_odom.twist.twist
        stopped = abs(measured.linear.x) < .02 and abs(measured.angular.z) < .06
        turn = view.command(yaw, now, self.get_clock().now().nanoseconds*1e-9,
                            stopped=stopped, clearance=observation.rotation_clear)
        self._publish_wall_velocity(0., turn)
        self.reason = 'right_wall_camera_'+view.phase
        if view.phase in ('complete', 'blocked'):
            self.side_camera_view = None
            self.next_side_view_distance = self.wall_travel+self.side_view_spacing
            self.wall_camera_seconds += now-view.started
            if view.phase == 'blocked':
                self.wall_follower.start_route_search('survey_return_obstructed')
        return True

    def _right_wall_tick(self, now):
        scan = self.wall_scan
        settings = self.wall_follower.settings
        try:
            pose = self._robot_pose()
            observation = self._wall_observation(record_corners=True, follow_obstacle_rows=True)
        except (TransformException, ValueError):
            observation = None
        if observation is None:
            self._stop_wall_motion()
            if self.empty_since is None:
                self.empty_since = now
                self.get_logger().warning('Waiting for valid forward LiDAR readings and their base transform.')
            elif not self.retry_wall_mission and now-self.empty_since >= self.p['no_goal_timeout_sec']:
                self._finish('right_wall_scan_sectors_unavailable')
            return
        self.empty_since = None
        self._record_scan_corners(scan, observation.scan_corners, now)
        self.wall_virtual_links_max = max(self.wall_virtual_links_max, observation.virtual_links)
        follower = self.wall_follower
        previous = follower.state
        if observation.uneven_side:
            self.uneven_side_ticks += 1
        if observation.tracked_side:
            self.tracked_side_ticks += 1
        if observation.mapped_rows:
            self.mapped_row_ticks += 1
            if any(observation.right_wall is edge.line for edge, _ in observation.mapped_rows):
                self.mapped_side_ticks += 1
        odom_pose = self.wall_odom.pose.pose
        q = odom_pose.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        xy = odom_pose.position.x, odom_pose.position.y
        entry = self.perimeter_entry
        if entry is not None and previous == 'straight' and self.wall_start is None:
            turn = entry.steer(observation, xy, yaw, now, self.p['robot_radius'], settings)
            if turn is not None:
                self.wall_progress_checkpoint = None
                self.reason = 'right_wall_selecting_approach'
                self._publish_wall_velocity(0., turn)
                return
        if self.p.get('survey_wall_on_lap') and self._survey_side(pose, yaw, observation, now):
            return
        view = self.wall_camera_view
        if (view is not None and view.phase == 'lead_in' and self.visual_coverage.reprojection is None
                and view.patches and view.patches.issubset(self.visual_coverage.observed)):
            # Frames acquired on approach have already covered every intended face.
            # The wall follower can issue its next safe command in this same tick.
            self.wall_view_spent += view.elapsed(now)
            self.wall_views_skipped += 1
            self.wall_progress_checkpoint = None
            self.wall_camera_view = None
            self.get_logger().info('Right-wall camera check skipped: all planned patches observed on approach.')
        if self.wall_camera_view is not None:
            self._corner_camera_tick(now, pose, xy, yaw, observation)
            return
        if (not self.p.get('straight_wall') and previous == 'following' and observation.right_wall is not None
                and abs(observation.right_wall.heading) <= math.radians(20.)
                and observation.front_distance > settings.corner_distance_m
                and self._start_corner_camera_view(pose, xy, yaw, now, observation)):
            self._corner_camera_tick(now, pose, xy, yaw, observation)
            return
        previous_diagonal = follower.diagonal
        previous_route = follower.protrusion_exit
        previous_shift = getattr(follower, 'pass_shift', 0.)
        previous_dropouts = getattr(follower, 'row_dropouts', 0)
        measured = self.wall_odom.twist.twist
        linear, angular = follower.command(observation, yaw, now, position=xy, grid=self.grid,
                                           map_pose=pose, robot_radius=self.p['robot_radius'],
                                           stopped=abs(measured.linear.x) < .02 and abs(measured.angular.z) < .06,
                                           ros_time=self.get_clock().now().nanoseconds*1e-9,
                                           camera_mount=self.visual_coverage.camera_mount)
        if getattr(follower, 'row_dropouts', 0) > previous_dropouts:
            missing = 'scan TF' if observation.scan_map_pose is None else 'side fit'
            self.get_logger().info(f'Right-wall row recheck: missing {missing}, speed {linear:.2f} m/s.')
        if getattr(follower, 'pass_shift', 0.) > previous_shift:
            self.get_logger().info(f'Straight pass: tracking {100*follower.pass_shift:.1f} cm left of the original lane.')
        self.reason = 'right_wall_' + follower.state
        if previous != follower.state:
            self.get_logger().info(f'Right-wall scan control: {previous} -> {follower.state}.')
            if follower.state == 'bypassing_obstacle':
                bounds = follower.bypass
                seen = follower.wall_origin+rotation(follower.wall_heading)@((bounds.low+bounds.high)/2)
                mapped = np.asarray(pose[:2])+rotation(pose[2]-yaw)@(seen-xy)
                if all(math.dist(mapped, p) > .30 for p in self.wall_bypass_points):
                    self.wall_bypass_points.append(mapped.round(3).tolist())
            if follower.state == 'aligning_corner' and observation.virtual_front:
                self.get_logger().info(f'Turning along linked obstacles at {observation.front_distance:.2f} m; '
                                       f'{observation.virtual_links} nearby links.')
            if follower.state == 'searching_clear_route':
                self.get_logger().info(f'Rechecking nearby routes after {follower.escape_reason}.')
            if follower.state == 'checking_blocked_pass':
                self.get_logger().info(f'Straight pass stopped for boundary check: {follower.recheck_detail}.')
            if previous_shift > getattr(follower, 'pass_shift', 0.) and follower.state == 'passing_straight':
                self.get_logger().info(f'Straight pass resumed at {100*follower.pass_shift:.1f} cm offset.')
            if previous == 'checking_blocked_pass':
                self.get_logger().info(f'Stopped boundary check: {follower.recheck_detail}; next state {follower.state}.')
            if (previous == 'passing_straight' and follower.state == 'aligning_corner'
                    and not observation.virtual_front and len(follower.reclassified_tips) == 2):
                self.get_logger().info(f'Front and right walls form a corner at '
                                       f'{follower.reclassified_tips[1].round(2)} in odom. '
                                       'Ending straight pass and turning left to follow the front wall.')
            if follower.state == 'seeking_setback_wall':
                self.get_logger().info(f'Right-wall corner A {follower.probe_corner.round(2)} in odom; '
                                       'looking for a recessed parallel wall.')
            if follower.state == 'setback_join_long_wall':
                route = follower.protrusion_exit
                self.get_logger().info(f'Recessed wall confirmed in odom from {route.wall_point.round(2)} '
                                       f'to {route.wall_end.round(2)}; joining from {np.round(xy, 2)}.')
            elif previous == 'setback_join_long_wall' and follower.state == 'following':
                gap = observation.right_wall.distance if observation.right_wall is not None else math.inf
                outcome = 'joined' if previous_route.complete else previous_route.failure
                self.get_logger().info(f'Recessed wall handoff: {outcome}, measured right gap {gap:.2f} m.')
            elif previous == 'seeking_setback_wall':
                self.get_logger().info(f'Setback probe ended after {now-follower.probe_started:.1f}s, '
                                       f'{math.dist(xy, follower.probe_origin):.2f} m: {follower.probe_reason}.')
            if follower.state == 'to_tip':
                route = follower.protrusion_exit
                self.get_logger().info(f'Protrusion exit in odom: C {route.corner.round(2)}, stop P {route.stop.round(2)}.')
            if follower.state in ('find_long_wall', 'restore_wall_heading'):
                self.get_logger().info(f'Protrusion tip confirmed in camera view: {follower.protrusion_exit.frames} frames.')
            if follower.state == 'approaching_protrusion':
                route = follower.protrusion_pass
                self.get_logger().info(f'Protrusion entry in map: incoming wall B {route.wall_start.round(2)}, '
                                       f'outer tip A {route.tip.round(2)}.')
            if follower.state == 'following_diagonal':
                route = follower.diagonal
                self.get_logger().info(f'Right-wall diagonal in odom: entry {route.entry.round(2)}, '
                                       f'exit {route.exit.round(2)}, vertex {route.vertex.round(2)}, '
                                       f'virtual wall {route.wall_start.round(2)} to {route.wall_end.round(2)}.')
            elif previous_diagonal is not None:
                outcome = 'completed' if previous_diagonal.complete else 'interrupted'
                self.get_logger().info(f'Right-wall diagonal {outcome}.')
            if (previous in ('approaching_protrusion', 'passing_protrusion') and
                    follower.state == 'following' and not follower.pass_completed):
                self.wall_corner_exit = None
                self.get_logger().info('Protrusion pass interrupted before rejoining the outgoing face.')
            elif follower.diagonal_right_exit or (previous == 'rounding_corner' and follower.state in (
                    'following', 'searching_right_wall')):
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
                if self.retry_wall_mission:
                    follower.start_route_search('no_translation_progress')
                    self._stop_wall_motion()
                    self.reason = 'right_wall_searching_clear_route'
                    self.get_logger().warning('No translation progress; stopping to select another clear direction.')
                else:
                    self._finish('right_wall_no_translation_progress')
                return
        if self.wall_last_position is not None:
            distance = math.dist(xy, self.wall_last_position)
            if .002 <= distance <= .25 and follower.state in (
                    'following', 'following_diagonal', 'rounding_corner', 'approaching_protrusion', 'passing_protrusion',
                    'to_tip', 'merge_long_wall', 'passing_straight', 'seeking_setback_wall', 'setback_join_long_wall',
                    'searching_clear_route', 'bypassing_obstacle'):
                self.wall_travel += distance
        self.wall_last_position = xy
        if (self.wall_start is None and follower.state == 'following'
                and (entry is None or supported_side(observation, self.wall_perimeter))):
            self.get_logger().info(f'Right-wall lap reference: odom {xy}, yaw {yaw:.3f}.')
            self.wall_start = pose
            self.wall_start_odom = (*xy, yaw)
            # Searching for the first wall can itself accumulate several metres.
            # Preserve the camera survey odometer, but count a lap only from here.
            self.wall_start_travel = self.wall_travel
        if self.wall_start is not None and isinstance(follower, StraightWallFollower):
            self.wall_lap_trace.add(xy, yaw)
        if self.p['inspect_boxes_beside_wall'] and linear > 0.:
            self._record_box_wall_sample(pose, xy, yaw, observation)
        if (self.wall_start is not None and (entry is None or entry.traversed(self.wall_start_odom, xy))
                and self.wall_travel - self.wall_start_travel >= 3. and
                math.dist(pose[:2], self.wall_start[:2]) <= .45 and
                abs(math.remainder(pose[2]-self.wall_start[2], math.tau)) <= .7 and
                (not self.p.get('survey_wall_on_lap') or
                 (math.dist(xy, self.wall_start_odom[:2]) <= .45 and
                  abs(math.remainder(yaw-self.wall_start_odom[2], math.tau)) <= .7))):
            if isinstance(follower, StraightWallFollower):
                boundary = self.wall_lap_trace.boundary()
                if boundary == 'island':
                    self.get_logger().info('Clockwise loop around an obstacle; seeking an outer wall.')
                    follower.leave_island(self.wall_lap_trace)
                    self.wall_lap_trace = WallLapTrace()
                    self.wall_start = self.wall_progress_checkpoint = None
                    self.wall_start_odom = None
                    if not self.p.get('survey_wall_on_lap'):
                        self.wall_travel = 0.
                    self.wall_start_travel = self.wall_travel
                    self.box_wall_samples.clear()
                    self._stop_wall_motion()
                    return
                if boundary != 'outer' or follower.bypass is not None:
                    self._publish_wall_velocity(linear, angular)
                    return
            if (entry is not None and self.p['inspect_boxes_beside_wall']
                    and prefer_later_handoff(self.grid, observation, pose, xy, yaw, self.wall_start_odom,
                                              self.p['robot_radius'], linear)):
                self.get_logger().info('Right-wall handoff: waiting for box route clearance.')
                self._publish_wall_velocity(linear, angular)
                return
            self.wall_loop_completed = True
            self._stop_wall_motion()
            if self.p['inspect_boxes_beside_wall']:
                self._queue_lap_boxes(pose)
                self.box_handoff_at = now
                self.reason = 'wall_loop_complete_selecting_boxes'
                self.get_logger().info(f'Right-wall lap complete. Queued {len(self.box_queue)} boxes.')
                self._publish_state()
            else:
                self._finish('right_wall_loop_complete')
            return
        self._publish_wall_velocity(linear, angular)

    def _spin_allowed(self, x, y):
        return not any(math.hypot(x - sx, y - sy) < self.p['spin_retry_distance']
                       for sx, sy in self.spin_blocked_positions)

    def _record_box_wall_sample(self, pose, odom_xy, odom_yaw, observation):
        follower = self.wall_follower
        if follower.state == 'following' and not observation.virtual_side:
            wall = observation.right_wall
        elif (isinstance(follower, StraightWallFollower) and follower.state in ('passing_straight', 'to_tip', 'bypassing_obstacle')
              and follower.wall_origin is not None):
            # Across a projection, measure from the original long wall.
            heading = follower.wall_heading
            normal = (-math.sin(heading), math.cos(heading))
            gap = float((np.asarray(odom_xy)-follower.wall_origin) @ normal)
            wall = WallLine(math.remainder(heading-odom_yaw, math.tau), gap)
        else:
            return
        if wall is None or abs(wall.heading) > math.radians(25):
            return
        if self.box_wall_samples:
            last_pose, last_wall = self.box_wall_samples[-1]
            if (math.dist(last_pose[:2], pose[:2]) < .04 and abs(last_wall.distance-wall.distance) < .04
                    and abs(math.remainder(pose[2]+wall.heading-last_pose[2]-last_wall.heading, math.tau)) < .04):
                return
        self.box_wall_samples.append((pose, wall))

    def _queue_lap_boxes(self, pose):
        # Classify all remembered corners together on the loop-closing map. A box
        # can become identifiable after the robot has already passed it abreast.
        self.box_candidates = find_boxes(self.grid, self.wall_detected_corners, self.p['box_wall_clearance_m'],
                                         leg_gap=self.p['wall_leg_gap_m'], observed_leg_wall=self.leg_wall.points(),
                                         perimeter=self.wall_perimeter,
                                         box_evidence=self.p.get('box_evidence', False),
                                         retry_centers=self.perimeter_entry is not None,
                                         corroborate_small=self.p.get('box_require_four_faces', False))
        for box in self.box_candidates:
            box.require_four_faces = self.p.get('box_require_four_faces', False)
            gap, used_map = box.inspection_distance(self.box_wall_samples, self.p['box_wall_range_m'],
                                                    wall_fallback=self.p.get('box_wall_fallback', False))
            if self.p.get('box_evidence'):
                for index in box.corner_indices:
                    self.wall_detected_corners[index]['queued_after_lap'] = gap is not None
                    if used_map:
                        self.wall_detected_corners[index]['fallback_wall_distance_m'] = round(gap, 3)
            if gap is not None:
                self.box_queue.append(BoxVisit(box, pose, gap, phase='queued'))

    def _box_route_grid(self):
        inspection = self.box_inspection
        virtual = inspection.route_points[len(inspection.live_points):]
        return BoxRouteGrid(self.grid, [box.vertices for box in self.box_candidates],
                            inspection.live_points, self.p['robot_radius'], virtual,
                            departure_recovery=self.p['box_require_four_faces'])

    def _discard_box_detour(self):
        if self.box_detour is not None:
            self.box_detour[1].cancel()
        self.box_detour = None
        self.box_blocked_since = None
        self.box_blocked_scan = None
        self.box_detour_retry_at = 0.

    def _log_box_route(self, event, detail):
        data = dict(event=event, action_token=self.action_token, **detail)
        self.get_logger().info('Box route: '+json.dumps(data, allow_nan=False))

    def _monitor_box_route(self, now):
        try:
            pose = self._robot_pose()
        except (TransformException, ValueError):
            self._begin_sensor_recovery(now, 'box_pose_unavailable')
            return
        observation = self._wall_observation(record_corners=False)
        if observation is None or observation.passing_points is None:
            self._begin_sensor_recovery(now, 'box_scan_unavailable')
            return
        scan_pose = getattr(observation, 'scan_map_pose', None) or pose
        self.box_inspection.update_scan(scan_pose, observation.passing_points, observation.leg_boundary)
        grid = self._box_route_grid()
        poses = self.navigation_surface_path.poses
        progress = min(range(self.surface_path_progress, len(poses)), key=lambda i: math.dist(pose[:2], poses[i][:2]))
        self.surface_path_progress = progress
        block = grid.first_block(pose, poses[progress:])
        if block is None:
            if self.box_blocked_since is not None:
                self._log_box_route('path_clear_again', dict(source='fresh_check', ahead_m=None))
            self._discard_box_detour()
            return

        # Include a sensor/control reaction interval and braking at the configured
        # profile's 0.5 m/s² deceleration. A 0.60 m floor covers low-speed turns.
        speed = max(self.p['mapping_linear_speed'], abs(self.wall_odom.twist.twist.linear.x))
        horizon = max(.60, speed*max(1.2, self.tick_gap+.5) + speed**2/(2*.5))
        detail = dict(**block, braking_horizon_m=round(horizon, 3), base_xy=[round(v, 3) for v in pose[:2]])
        if block['ahead_m'] <= horizon:
            self._stop_wall_motion()
            self._discard_box_detour()
            self._log_box_route('braking_stop', detail)
            self.box_inspection.interrupt(retry_goal=True)
            self._cancel_action('box_path_blocked')
            return

        if self.box_blocked_since is None:
            self.box_blocked_since = now
            self.box_blocked_scan = self.scan_seen
        if self.box_detour is None:
            if now >= self.box_detour_retry_at:
                self._log_box_route('plan_distant_detour', detail)
                goal = FrontierGoal(*poses[-1], 0., 0, 0.)
                self.box_detour = (goal, self.planning_pool.submit(grid.plan, pose, [poses[-1]]))
            return
        goal, future = self.box_detour
        if not future.done() or now-self.box_blocked_since < .4 or self.scan_seen == self.box_blocked_scan:
            return
        routes = self._planned_box_legs(future)
        _, detour_block = grid.rejoin(pose, routes[0]) if routes else (None, dict(source='no_connected_route'))
        if detour_block is not None:
            self.box_detour = None
            self.box_detour_retry_at = now+1.
            self._log_box_route('no_clear_detour_yet', dict(**detail, detour_obstruction=detour_block))
            return
        # Keep following until there is a usable alternative. Only one FollowPath
        # action owns the base, even if cancellation acknowledgement is delayed.
        self.box_route_job = (goal, future, True)
        self.box_detour = None
        self._log_box_route('switch_to_detour', detail)
        self._cancel_action('box_route_swap')

    def _planned_box_legs(self, future):
        try:
            return future.result()
        except (ValueError, ArithmeticError, RuntimeError) as error:
            self.get_logger().warning(f'Unable to compute box inspection path: {error}')
            return []

    def _start_box_route(self, goal, pose):
        inspection = self.box_inspection
        goals = [(goal.x, goal.y, goal.yaw)]
        if inspection.phase == 'approaching' and inspection.plan and inspection.plan[0] is inspection.view:
            goals.extend((*view.xy, view.yaw) for view in inspection.plan[1:])
        obstacles = self._box_route_grid()
        self.box_route_job = (goal, self.planning_pool.submit(obstacles.plan, pose, goals), False)
        self.reason = 'planning_box_route'

    def _dispatch_box_route(self, pose):
        goal, future, moving = self.box_route_job
        inspection = self.box_inspection
        if inspection.box.stop_for_marker and inspection.phase != 'approaching_marker':
            future.cancel()
            self.box_route_job = None
            inspection.interrupt()
            return
        if not future.done():
            return
        self.box_route_job = None
        routes = self._planned_box_legs(future)
        self._dispatch_box_legs(goal, routes, pose, moving)

    def _dispatch_box_legs(self, goal, routes, pose, moving):
        inspection = self.box_inspection
        block = dict(source='no_connected_route', ahead_m=None)
        if routes:
            obstacles = self._box_route_grid()
            if moving:
                joined, block = obstacles.rejoin(pose, routes[0])
                if joined is not None:
                    routes = [joined, *routes[1:]]
            else:
                block = obstacles.first_block(pose, routes[0].poses)
        if block is not None:
            self._log_box_route('retry_before_dispatch', block)
            if moving:
                inspection.interrupt(retry_goal=True)
            else:
                inspection.navigation_result(False)
            self.reason = 'box_route_blocked'
            return
        self._send_navigation(goal, surface_path=routes[0])
        if self.phase != 'running' or (self.pending_goal is None and self.goal_handle is None):
            return
        # Keep every planned waypoint, including the unsent legs, for offline overlays.
        record = dict(stamp=self._stamp(), frame=self.p['map_frame'], box=inspection.box.vertices.mean(axis=0).tolist(),
                      legs=[route.poses for route in routes], dispatched_leg=1)
        try:
            with (self.output_dir/'box_routes.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
        except OSError as error:
            self.get_logger().warning(f'Could not record box route: {error}')

    def _discard_box_view_job(self):
        if self.box_view_job is not None:
            self.box_view_job[1].cancel()
            self.box_view_job = None

    def _plan_box_view(self, pose, now):
        # Visibility raycasts and the viewpoint search must not delay
        # scan/odom callbacks. Only the ROS thread commits inspection state.
        inspection = self.box_inspection
        visit = self.box_visits[-1]
        if self.box_view_job is None:
            snapshot = deepcopy(inspection)
            polygons = [box.vertices for box in self.box_candidates]
            if self.p.get('route_look'):
                remaining = 600. - (now-self.started) - 45.*(len(self.box_queue)+len(self.deferred_boxes))
                future = self.planning_pool.submit(plan_with_look, snapshot, self.grid, pose, polygons, remaining)
            else:
                future = self.planning_pool.submit(snapshot.checked_entry_routes, self.grid, pose, polygons)
            self.box_view_job = (snapshot, future)
        snapshot, future = self.box_view_job
        if not future.done():
            self._stop_wall_motion()
            return
        self.box_view_job = None
        try:
            routes = future.result()
        except (ValueError, ArithmeticError, RuntimeError) as error:
            self.get_logger().warning(f'Box viewpoint search failed: {error}')
            routes = []
        found = bool(routes)
        inspection.view, inspection.plan = snapshot.view, snapshot.plan
        inspection.missing_faces = snapshot.missing_faces
        inspection.interrupted_view = None
        visit.unplanned_faces = snapshot.missing_faces
        if not found and snapshot.plan_failure:
            self._log_box_route('no_view_plan', dict(box=inspection.box.vertices.mean(axis=0).tolist(),
                                                     **snapshot.plan_failure))
        if found and not inspection.view_visible(self.grid, inspection.view):
            self._stop_wall_motion()
            self.reason = 'rechecking_box_visibility'
            return
        if visit.phase == 'planning':
            if not found:
                visit.phase, visit.unplanned_faces = 'deferred', snapshot.missing_faces
                self.box_visits.pop()
                self.deferred_boxes.append(visit)
                self.box_inspection = None
                self._stop_wall_motion()
                return
            visit.phase = 'inspecting'
            visit.departure_plan = [dict(x=float(v.xy[0]), y=float(v.xy[1]), faces=[i+1 for i in v.sides])
                                    for v in inspection.plan]
            self.get_logger().info(f'After lap: box {len(self.box_visits)}, {len(inspection.plan)} planned stops.')
        goal = inspection.finish_entry_check(found, now)
        if goal is not None:
            if inspection.view.look_sec is not None:
                self._log_box_route('route_look', dict(xy=inspection.view.xy.tolist(), yaw=inspection.view.yaw,
                                                       estimated_sec=inspection.view.look_sec))
            self._log_box_route('selected_view', dict(box=inspection.box.vertices.mean(axis=0).tolist(),
                                                      faces=[i+1 for i in inspection.view.sides],
                                                      section=(inspection.view.section+1
                                                               if inspection.view.section is not None else None),
                                                      missing_full_views=inspection.missing_faces))
            self._dispatch_box_legs(goal, routes, pose, False)
        else:
            self._stop_wall_motion()

    def _prepare_box_tour(self, pose, scan_pose, observation):
        if self.box_tour_ready:
            return True
        self._stop_wall_motion()
        if self.box_tour_job is None:
            snapshots = []
            for visit in self.box_queue:
                inspection = BoxInspection(deepcopy(visit.box), self.visual_coverage.camera_angles,
                                           self.visual_coverage.camera_mount, self.p['robot_radius'])
                inspection.update_scan(scan_pose, observation.passing_points, getattr(observation, 'leg_boundary', ()))
                snapshots.append(inspection)
            polygons = [box.vertices for box in self.box_candidates]
            slope = None
            if self.p.get('marker_cost') and self.visual_coverage.camera_signature:
                _, height, k, _, _ = self.visual_coverage.camera_signature
                slope = min(k[5], height-1-k[5])/k[4]
            self.box_tour_job = self.planning_pool.submit(
                plan_tour, self.grid, pose, snapshots, polygons,
                vertical_slope=slope, slam_tour=self.p.get('slam_tour', False),
                keep_near=self.p.get('marker_keep_near', False))
            self.reason = 'planning_box_tour'
            return False
        if not self.box_tour_job.done():
            return False
        try:
            plan, report = self.box_tour_job.result()
        except (ValueError, ArithmeticError, RuntimeError) as error:
            plan, report = [], dict(reason=str(error))
        self.box_tour_job = None
        self.box_tour_ready = True
        self._log_box_route('diagonal_tour', report)
        ordered = []
        for index, views in plan:
            visit = self.box_queue[index]
            visit.suggested_views = views
            ordered.append(visit)
        # No complete pair on the snapshot: retain the local planner and
        # deferred retry for these boxes, without silently discarding them.
        self.box_queue = ordered + [v for v in self.box_queue if not v.suggested_views]
        return True

    def _revisit_tick(self, now):
        """Called only after box inspection and after any Nav2 action has released the base."""
        try:
            pose = self._robot_pose()
        except (TransformException, ValueError):
            self._stop_wall_motion()
            self._begin_sensor_recovery(now, 'wall_revisit_pose_unavailable')
            return True
        goal = self.revisit_goal
        if goal is None:
            self._stop_wall_motion()
            if len(self.wall_attempts) >= 10 or not self.nav.server_is_ready():
                self.get_logger().info('Wall revisit: no further dispatch.')
                return False
            camera = self.visual_coverage
            goal, stats = next_wall_view(self.grid, pose, self.wall_history, camera.camera_mount,
                                         camera.camera_angles, self.p['robot_radius'], self.wall_attempts)
            stats.update(elapsed=round(now-self.started, 2), goal=[goal.x, goal.y, goal.yaw] if goal else None)
            self.get_logger().info('Wall revisit: '+json.dumps(stats))
            if goal is None:
                return False
            self.wall_attempts.append((goal.x, goal.y))
            self.revisit_goal = goal
            self.revisit_stage = 0
            self.revisit_arrival = None
            if math.dist(pose[:2], (goal.x, goal.y)) > .15:
                self._send_navigation(goal)
            return True
        if self.revisit_arrival is None:
            self.revisit_arrival = now
            self._stop_wall_motion()
            return True
        # A failed navigation never credits a target. Replan against actual TF poses.
        reached = math.dist(pose[:2], (goal.x, goal.y)) <= .32
        observation = self._wall_observation(record_corners=False) if reached else None
        if (not reached or now-self.revisit_arrival > 20. or observation is None or
                not observation.rotation_clear or not surface_path_clear(self.grid, [pose], self.p['robot_radius'])):
            self.get_logger().info('Wall revisit: skipped unsafe or unreached view.')
            self._stop_wall_motion()
            self.revisit_goal = None
            self.box_handoff_at = now
            return True
        self.reason = 'wall_revisit_sweep'
        offsets = (-.72, .72)
        error = math.remainder(goal.yaw+offsets[self.revisit_stage]-pose[2], math.tau)
        if abs(error) > .06:
            self._publish_wall_velocity(0., max(-.42, min(.42, 1.8*error)))
        else:
            self._stop_wall_motion()
            self.revisit_stage += 1
            if self.revisit_stage == len(offsets):
                self.get_logger().info('Wall revisit: sweep complete.')
                self.revisit_goal = None
                self.box_handoff_at = now
        return True

    def _box_tick(self, now):
        if self.box_handoff_at is not None:
            self._stop_wall_motion()
            if not self._motion_stop_confirmed(now, self.box_handoff_at):
                if not self.retry_wall_mission and now-self.box_handoff_at > self.p['cancel_timeout_sec']:
                    self._finish('box_handoff_stop_unconfirmed')
                return
            self.box_handoff_at = None
        if self.box_inspection is None and not self.box_queue:
            if not self.deferred_boxes or not self.retry_wall_mission:
                incomplete = self.deferred_boxes or any(v.phase == 'incomplete' for v in self.box_visits)
                if not incomplete and self.p.get('wall_faces') and self._revisit_tick(now):
                    return
                self._finish('post_lap_boxes_incomplete' if incomplete else 'right_wall_loop_complete')
                return
            self._stop_wall_motion()
            if self.box_retry_at is None:
                self.box_retry_at = now+self.p['planning_interval_sec']
                self.reason = 'waiting_to_retry_boxes'
                self.get_logger().info(f'Wall lap complete. Retrying {len(self.deferred_boxes)} pending boxes after replanning interval.')
            if now < self.box_retry_at:
                return
            self.box_retry_at = None
            self.box_queue.extend(self.deferred_boxes)
            self.deferred_boxes.clear()
        try:
            pose = self._robot_pose()
        except (TransformException, ValueError):
            self._stop_wall_motion()
            return
        if self.box_inspection is not None:
            box = self.box_inspection.box
            if box.record_position(pose[:2]) and box.stop_for_marker:
                self.box_inspection.end_patrol()
        if (self.box_inspection is not None and self.box_inspection.phase == 'done'
                and (not box.stop_for_marker or box.approached)):
            if self.box_route_job is not None:
                self.box_route_job[1].cancel()
                self.box_route_job = None
            self._discard_box_view_job()
            visit = self.box_visits[-1]
            complete = (visit.box.approached if visit.box.stop_for_marker else
                        all(face == 'viewed' for face in visit.box.faces))
            visit.phase = 'finished' if complete else 'incomplete'
            self.box_inspection = None
            # A changed map or viewpoint may now permit a previously blocked
            # tour. Only retry after a different box was actually inspected.
            if complete or not self.retry_wall_mission:
                self.box_queue.extend(self.deferred_boxes)
                self.deferred_boxes.clear()
            else:
                self.box_visits.pop()
                self.deferred_boxes.append(visit)
            self._stop_wall_motion()
            self.box_handoff_at = now
            return
        if ((self.box_route_job is not None and not self.box_route_job[1].done()) or
                (self.box_view_job is not None and not self.box_view_job[1].done()
                 and self.box_inspection is not None and not self.box_inspection.box.stop_for_marker)):
            self._stop_wall_motion()
            return
        observation = self._wall_observation(record_corners=False)
        if observation is None:
            self._stop_wall_motion()
            if self.empty_since is None:
                self.empty_since = now
            elif not self.retry_wall_mission and now-self.empty_since >= self.p['no_goal_timeout_sec']:
                self._finish('box_scan_sectors_unavailable')
            return
        self.empty_since = None
        scan_pose = getattr(observation, 'scan_map_pose', None) or pose
        if self.box_inspection is None:
            if self.p.get('diagonal_tour') and not self._prepare_box_tour(pose, scan_pose, observation):
                return
            index = 0 if self.box_queue[0].suggested_views else min(
                range(len(self.box_queue)), key=lambda i: math.dist(pose[:2], self.box_queue[i].box.vertices.mean(axis=0)))
            visit = self.box_queue.pop(index)
            if visit.phase == 'incomplete':
                visit.box.faces = ['pending' if face == 'unobserved' else face for face in visit.box.faces]
            visit.departure = pose
            visit.box.record_position(pose[:2])
            inspection = BoxInspection(visit.box, self.visual_coverage.camera_angles,
                                       self.visual_coverage.camera_mount, self.p['robot_radius'])
            inspection.suggested_views, visit.suggested_views = visit.suggested_views, ()
            inspection.update_scan(scan_pose, observation.passing_points, getattr(observation, 'leg_boundary', ()))
            match_box_markers(self.box_candidates, self.confirmed_locations, grid=self.grid,
                              clearance=self.p['robot_radius']+.09, scan_points=inspection.live_points)
            visit.phase = 'planning'
            self.box_visits.append(visit)
            self.box_inspection = inspection
            self.reason = 'post_lap_box_inspection'
        inspection = self.box_inspection
        inspection.update_scan(scan_pose, observation.passing_points, getattr(observation, 'leg_boundary', ()))
        if self.box_route_job is not None:
            self._dispatch_box_route(pose)
            return
        if inspection.box.stop_for_marker:
            self._discard_box_view_job()
            self.box_visits[-1].phase = 'inspecting'
            self._stop_wall_motion()
            goal = inspection.marker_goal(self.grid, pose[:2])
            if goal is not None:
                self.reason = 'post_lap_box_approach_within_2m'
                self._send_navigation(goal)
            elif not inspection.box.approached:
                visit = self.box_visits.pop()
                visit.phase = 'deferred'
                self.deferred_boxes.append(visit)
                self.box_inspection = None
                self.box_handoff_at = now
                self.get_logger().warning('Confirmed box marker, but could not reach the 2 m approach radius.')
            return
        if inspection.phase == 'entry':
            if self.box_view_job is None and inspection.observe_here(self.grid, pose):
                self._stop_wall_motion()
                self.reason = 'box_observing_in_place'
                self.get_logger().info(f'Observing box faces {[s+1 for s in inspection.view.sides]} at current pose.')
                return
            self._plan_box_view(pose, now)
            return
        if inspection.phase == 'observing':
            twist = self.wall_odom.twist.twist
            stopped = abs(twist.linear.x) < .02 and abs(twist.angular.z) < .06
            self.reason = f'box_{len(self.box_visits)}_observing'
            turn = inspection.observe(self.grid, pose, observation, stopped, now,
                                      self.get_clock().now().nanoseconds*1e-9)
            self._publish_wall_velocity(0., turn)
            return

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
        self.action_started = self.last_progress = self._now()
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
            self._action_fault(f'goal_send_failed:{error}')

    def _send_navigation(self, frontier, marker_id=None, *, surface_path=None):
        if self.box_inspection is not None and surface_path is None:
            try:
                pose = self._robot_pose()
            except (TransformException, ValueError):
                self._begin_sensor_recovery(self._now(), 'box_pose_unavailable')
                return
            self._start_box_route(frontier, pose)
            return
        self.navigation_marker_id = marker_id
        self.navigation_surface_view = surface_path is not None
        self.navigation_surface_path = surface_path
        self.navigation_path = None
        self.navigation_plan_stamp = self.get_clock().now().nanoseconds
        self.initial_heading_aligned = False
        self.navigation_start_position = self._motion_position()
        self.translation_checkpoint = self.navigation_start_position
        self.translation_checkpoint_time = self._now()
        self.navigation_start_area = sum(v >= 0 for v in self.grid.data)*self.grid.resolution**2
        self.navigation_is_coverage = frontier.frontier_size == 0 and marker_id is None
        if not self.p['mapping_only'] and self.observation_anchor is None:
            try:
                self.observation_anchor = self._robot_pose()[:2]
            except (TransformException, ValueError) as error:
                if self.retry_wall_mission:
                    self._begin_sensor_recovery(self._now(), 'navigation_pose_unavailable')
                else:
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
            goal = FollowPath.Goal(path=path, controller_id='FollowPath' if surface_path.kind == 'box' else 'SurfaceWave')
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
            self.best_remaining, self.last_progress = remaining, self._now()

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
            self._action_fault(f'goal_response_failed:{error}')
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
        self._watch_action_result(handle, token)
        if self.phase != 'running' or self.cancel_requested:
            self._request_cancel()

    def _watch_action_result(self, handle, token):
        self.retry_result_at = None
        try:
            handle.get_result_async().add_done_callback(lambda f: self._action_result(f, token))
        except Exception as error:
            self._action_fault(f'action_result_unavailable:{error}')

    def _action_result(self, future, token):
        if token != self.action_token:
            return
        try:
            result = future.result()
            if self.retry_wall_mission and result.status not in (
                    GoalStatus.STATUS_SUCCEEDED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_CANCELED):
                self._action_fault('action_terminal_status_unconfirmed')
                return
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
            if not success and self.action_cancel_reason not in ('frontier_observed', 'box_camera_alignment'):
                self.get_logger().warning(f'{self.action_kind} failed: status={result.status}, '
                                          f'error_code={code}, error_msg={detail}')
        except Exception as error:
            self.get_logger().warning(f'Action result unavailable: {error}')
            self._action_fault('action_result_unavailable')
            return
        self.goal_handle = None
        if self.p['mapping_only'] and self.phase == 'running' and not success:
            if self.action_kind == 'spin':
                self._finish('observation_rotation_failed')
                return
            if getattr(result.result, 'error_code', 0) == 102:
                self._finish('navigation_tf_error')
                return
        resume = self.phase == 'motion_unconfirmed'
        self._action_complete(success)
        if resume:
            self._begin_sensor_recovery(self._now(), 'action_termination_confirmed')

    def _action_complete(self, success):
        if self.box_inspection is not None and self.action_kind == 'navigate':
            inspection = self.box_inspection
            if self.navigation_surface_path is not None:
                self.surface_path_pub.publish(NavigationPath(header=self.navigation_path.header))
                self.navigation_surface_path = self.navigation_path = None
            self._discard_box_detour()
            swapping = self.action_cancel_reason == 'box_route_swap'
            if swapping and (success or self.phase != 'running'):
                self.box_route_job = None
            if not swapping or success or self.phase != 'running':
                aligned_handoff = (self.action_cancel_reason == 'box_camera_alignment'
                                   and (success or (self.last_action_result or {}).get('status') == GoalStatus.STATUS_CANCELED))
                inspection.navigation_result(self.phase == 'running' and
                                             (aligned_handoff or (success and (swapping or not self.cancel_requested))))
            self.action_kind = self.action_goal = self.action_cancel_reason = None
            self.cancel_requested, self.cancel_future = False, None
            if success:
                self.successful_navigation_goals += 1
            return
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
                self.surface_path_retry_after = self._now() + 20.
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
            self.blacklist.add(*self.action_goal, self._now())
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
                self.blacklist.add(*self.action_goal, self._now())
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
                        self.corner_arrival = (corner, self._now())
                        self.reason = 'waiting_for_corner_scan'
                    else:
                        self.blacklist.add(*self.action_goal, self._now())
                        self.failure_counts.add(*self.action_goal)
                        self.get_logger().warning('The reached pose has no clear view of the corner.')
            self.need_spin = (self.p['scan_after_goal'] and not self.p['mapping_only'] and self.visual_coverage is None and
                              not no_effect and not self.navigation_surface_view)
            if self.navigation_marker_id is not None and not self.cancel_requested:
                self.need_spin = False
                self.marker_verify_id = self.navigation_marker_id
                self.marker_verify_until = self._now() + self.p['marker_verify_sec']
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
                    self.blacklist.add(gx, gy, self._now())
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
        self.next_plan = self._now() + self.p['planning_interval_sec']
        self.navigation_marker_id = None
        if marker_redirect or surface_path_failed:
            self.next_plan = self._now()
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
        self.cancel_started = self._now()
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

    def _action_fault(self, reason):
        if self.retry_wall_mission and self.phase in ('running', 'recovering', 'motion_unconfirmed'):
            # A transport exception is not proof that Nav2 released the base.
            if self.phase != 'motion_unconfirmed':
                self.get_logger().error(f'Waiting with motion inhibited: {reason}')
            self.phase, self.reason = 'motion_unconfirmed', reason
            self.retry_result_at = self._now()+2.
            self._stop_wall_motion()
            self._cancel_action(reason)
        else:
            self._finish(reason)

    def _finish(self, reason):
        if self.phase in ('stopping', 'finished', 'error'):
            return
        now = self._now()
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
        stop_confirmed = not error and self._motion_stop_confirmed(self._now())
        self.saved = True
        self.finished_at = self._now()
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
        if self.started is not None and hasattr(self, 'wall_started'):
            summary['mission_wall_sec'] = round(time.monotonic() - self.wall_started, 3)
        if self.visual_coverage is not None and self.grid is not None:
            summary['visual_coverage'] = self._save_visual_coverage()
            self._publish_visual_coverage(self._now())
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
            **({'resumed_from': self.p['resume_boxes']} if self.p.get('resume_boxes') else {}),
            **({'restart_boxes': True} if self.p.get('restart_boxes') else {}),
            'right_wall': (dict(following=self.wall_start is not None, straight_wall=self.p.get('straight_wall', False),
                                control_state=self.wall_follower.state,
                                camera_view_phase=(self.wall_camera_view.phase if self.wall_camera_view else None),
                                camera_view_sec=round(self.wall_camera_seconds, 2),
                                recess_inspection_sec=round(self.wall_view_spent, 2),
                                recess_inspections_completed=self.wall_views_completed,
                                recess_inspections_aborted=self.wall_views_aborted,
                                recess_inspections_skipped=self.wall_views_skipped,
                                route_m=round(self.wall_travel, 2), virtual_links_max=self.wall_virtual_links_max,
                                corner_frame=self.p['map_frame'],
                                bypass_observations=self.wall_bypass_points,
                                mapped_row_ticks=self.mapped_row_ticks,
                                mapped_side_ticks=self.mapped_side_ticks,
                                uneven_side_ticks=self.uneven_side_ticks,
                                tracked_side_ticks=self.tracked_side_ticks,
                                row_tf_misses=self.row_tf_misses, row_tf_bridges=self.row_tf_bridges,
                                row_dropouts=getattr(self.wall_follower, 'row_dropouts', 0),
                                row_resumes=getattr(self.wall_follower, 'row_resumes', 0),
                                row_creep_ticks=getattr(self.wall_follower, 'row_creep_ticks', 0),
                                row_recoveries=getattr(self.wall_follower, 'row_recoveries', 0),
                                row_edge_checks=getattr(self.wall_follower, 'row_edge_checks', 0),
                                row_matches=getattr(self.wall_follower, 'row_matches', 0),
                                bypass_replans=getattr(self.wall_follower, 'bypass_replans', 0),
                                detected_corners=self.wall_detected_corners,
                                loop_completed=self.wall_loop_completed,
                                queued_boxes=[v.report(i) for i, v in enumerate(self.box_queue, 1)],
                                deferred_boxes=[v.report(i) for i, v in enumerate(self.deferred_boxes, 1)],
                                box_inspections=[visit.report(i) for i, visit in enumerate(self.box_visits, 1)])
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
                (self.finished_at if self.finished_at is not None else self._now()) - self.started, 2),
            'time_limit_sec': 0.0 if self.retry_wall_mission or self.p['mapping_only'] or self.p['visual_coverage'] else self.p['time_limit_sec'],
            'target_ids': sorted(self.target_ids), 'target_count': len(self.target_ids),
            'stop_on_target_count': (self.p['stop_on_target_count'] and not self.p['mapping_only']
                                     and not self.p['visual_coverage'] and not self.retry_wall_mission),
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
        now = self._now()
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
