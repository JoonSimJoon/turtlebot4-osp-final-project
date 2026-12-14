"""ROS integration with synthetic sensors and fake Nav2 action servers.

These tests verify transport, lifecycle gating and mission orchestration. They
do not test Nav2 planning/controller performance or a physical TurtleBot4.
Run with TB4_RUN_ROS_TESTS=1 in a ROS Jazzy Python environment.
"""

import inspect
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
import time

import pytest

if os.environ.get('TB4_RUN_ROS_TESTS') != '1':
    pytest.skip('Set TB4_RUN_ROS_TESTS=1 in a ROS environment', allow_module_level=True)
os.environ.setdefault('ROS_DOMAIN_ID', '88')
os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')
rclpy = pytest.importorskip('rclpy')
pytest.importorskip('nav2_msgs')
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import FollowPath, NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from tb4_mission.explorer import Explorer


class RobotDouble(Node):
    def __init__(self, acceptance_delay=0.0):
        super().__init__('explorer_runtime_double')
        self.enabled = False
        self.shutdown_requested = False
        self.perception_enabled = True
        self.complete_spins = False
        self.spin_error_code = 0
        self.spin_executions = self.nav_executions = 0
        self.unknown_start = False
        self.occupied_start = False
        self.fully_known = False
        self.reveal_on_navigation = False
        self.corner_map = False
        self.complete_navigation = False
        self.position = (0., 0.)
        self.right_wall_map = False
        self.front_wall_map = False
        self.right_wall_corner_map = False
        self.follow_duration = .70
        self.heading = 0.
        self.wall_paths = []
        self.wall_velocities = []
        self.wall_velocity = (0., 0.)
        self.wall_command_received = 0.
        self.publish_scan = True
        self.wall_visible_to_scan = True
        self.spins_before_wall_paths = []
        self.last_navigation_goal = None
        self.acceptance_delay = acceptance_delay
        self.reset_count = self.accepted = self.cancelled = self.completed = 0
        self.group = ReentrantCallbackGroup()
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, 'map', latched)
        self.scan_pub = self.create_publisher(LaserScan, 'scan', qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, 'odom', qos_profile_sensor_data)
        self.create_subscription(TwistStamped, 'cmd_vel_nav', self.wall_command, 10)
        self.perception_pub = self.create_publisher(Bool, 'mission/perception_ready', 10)
        self.camera_pose_pub = self.create_publisher(PoseStamped, 'mission/camera_view_pose', qos_profile_sensor_data)
        self.target_pub = self.create_publisher(String, 'mission/targets', latched)
        self.tf = TransformBroadcaster(self)
        self.create_service(GetState, 'bt_navigator/get_state', self.lifecycle,
                            callback_group=self.group)
        self.create_service(GetState, 'behavior_server/get_state', self.lifecycle,
                            callback_group=self.group)
        for name in ('velocity_smoother', 'collision_monitor'):
            self.create_service(GetState, f'{name}/get_state', self.lifecycle, callback_group=self.group)
        self.create_service(Trigger, 'mission/reset_targets', self.reset,
                            callback_group=self.group)
        self.spin_server = ActionServer(
            self, Spin, 'spin', self.spin_execute, callback_group=self.group,
            goal_callback=self.accept, cancel_callback=self.cancel)
        self.nav_server = ActionServer(
            self, NavigateToPose, 'navigate_to_pose', self.nav_execute,
            callback_group=self.group, goal_callback=self.accept, cancel_callback=self.cancel)
        self.path_server = ActionServer(
            self, FollowPath, 'follow_path', self.follow_execute,
            callback_group=self.group, goal_callback=self.accept, cancel_callback=self.cancel)
        self.create_timer(0.05, self.publish, callback_group=self.group)

    def lifecycle(self, _request, response):
        response.current_state.id = State.PRIMARY_STATE_ACTIVE
        response.current_state.label = 'active'
        return response

    def wall_command(self, msg):
        self.wall_velocity = msg.twist.linear.x, msg.twist.angular.z
        self.wall_velocities.append(self.wall_velocity)
        self.wall_command_received = time.monotonic()

    def reset(self, _request, response):
        self.reset_count += 1
        empty = String()
        empty.data = '{"targets":[]}'
        self.target_pub.publish(empty)
        response.success, response.message = True, 'reset'
        return response

    def accept(self, _goal):
        self.accepted += 1
        time.sleep(self.acceptance_delay)
        return GoalResponse.ACCEPT

    def cancel(self, _handle):
        self.cancelled += 1
        return CancelResponse.ACCEPT

    def execute(self, handle, action_type):
        deadline = time.monotonic() + 12.0
        while rclpy.ok() and not self.shutdown_requested and time.monotonic() < deadline:
            if handle.is_cancel_requested:
                handle.canceled()
                self.completed += 1
                return action_type.Result()
            time.sleep(0.01)
        handle.abort()
        self.completed += 1
        return action_type.Result()

    def spin_execute(self, handle):
        self.spin_executions += 1
        if self.spin_error_code:
            result = Spin.Result()
            result.error_code = self.spin_error_code
            if hasattr(result, 'error_msg'):
                result.error_msg = 'Collision Ahead'
            handle.abort()
            self.completed += 1
            return result
        if self.complete_spins:
            self.heading += handle.request.target_yaw
            handle.succeed()
            self.completed += 1
            return Spin.Result()
        return self.execute(handle, Spin)

    def nav_execute(self, handle):
        self.nav_executions += 1
        self.last_navigation_goal = handle.request.pose
        if self.reveal_on_navigation:
            self.fully_known = True
        if self.complete_navigation:
            position = self.last_navigation_goal.pose.position
            self.position = (position.x, position.y)
            time.sleep(.2)  # Stream the reached pose before returning the action result.
            handle.succeed()
            self.completed += 1
            return NavigateToPose.Result()
        return self.execute(handle, NavigateToPose)

    def follow_execute(self, handle):
        request = handle.request
        self.wall_paths.append(request)
        self.spins_before_wall_paths.append(self.spin_executions)
        if request.controller_id == 'FollowPath' and not self.complete_navigation:
            return self.execute(handle, FollowPath)
        goal = request.path.poses[-1].pose
        self.position = (goal.position.x, goal.position.y)
        self.heading = 2*math.atan2(goal.orientation.z, goal.orientation.w)
        time.sleep(self.follow_duration)
        handle.succeed()
        self.completed += 1
        return FollowPath.Result()

    def publish(self):
        if not self.enabled:
            return
        stamp = self.get_clock().now().to_msg()
        wall_station = self.right_wall_map or self.front_wall_map
        velocity, angular = (self.wall_velocity if time.monotonic()-self.wall_command_received < .5
                             else (0., 0.))
        if wall_station:
            self.heading += angular*.05
            x, y = self.position
            self.position = (x + .05*velocity*math.cos(self.heading), y + .05*velocity*math.sin(self.heading))
            odom = Odometry()
            odom.header.stamp, odom.header.frame_id = stamp, 'odom'
            odom.pose.pose.position.x, odom.pose.pose.position.y = self.position
            odom.pose.pose.orientation.z = math.sin(self.heading/2)
            odom.pose.pose.orientation.w = math.cos(self.heading/2)
            odom.twist.twist.linear.x, odom.twist.twist.angular.z = velocity, angular
            self.odom_pub.publish(odom)
        grid = OccupancyGrid()
        grid.header.frame_id, grid.header.stamp = 'map', stamp
        width = 100 if self.right_wall_map or self.front_wall_map else 40
        grid.info.width, grid.info.height, grid.info.resolution = width, (45 if self.right_wall_corner_map else 30), 0.1
        grid.info.origin.position.x = grid.info.origin.position.y = -1.0
        grid.info.origin.orientation.w = 1.0
        grid.data = [0 if self.fully_known or index % width < 30 else -1
                     for index in range(width*grid.info.height)]
        if self.unknown_start:
            for row in (9, 10):
                for col in (9, 10):
                    grid.data[row * 40 + col] = -1
        if self.occupied_start:
            # ROS OccupancyGrid resolution is float32; cover both cells touching
            # the exact origin so conversion rounding cannot move the test wall.
            for row in (9, 10):
                for col in (9, 10):
                    grid.data[row * 40 + col] = 100
        if self.corner_map:
            for col in range(20, 27):
                grid.data[16 * 40 + col] = 100
            for row in range(16, 23):
                grid.data[row * 40 + 20] = 100
        if self.right_wall_map:
            for col in range(width):
                grid.data[2*width+col] = 100
        if self.front_wall_map:
            for row in range(grid.info.height):
                grid.data[row*width+23] = 100
        if self.right_wall_corner_map:
            for row in range(20, 24):
                for col in range(21, 25):
                    grid.data[row*width+col] = 100
        self.map_pub.publish(grid)
        scan = LaserScan()
        scan.header.frame_id, scan.header.stamp = 'laser', stamp
        scan.range_min, scan.range_max = 0.1, 10.0
        scan.angle_min, scan.angle_max, scan.angle_increment = -3.0, 3.0, 0.1
        scan.ranges = [2.0] * 61
        if wall_station:
            scan.header.frame_id = 'base_link'
            scan.angle_min, scan.angle_max, scan.angle_increment = -math.pi, math.pi, math.tau/360
            x, y = self.position
            ranges = []
            for index in range(361):
                angle = self.heading + scan.angle_min + index*scan.angle_increment
                component = math.cos(angle) if self.front_wall_map else math.sin(angle)
                displacement = 1.3-x if self.front_wall_map else -.75-y
                distance = displacement/component if abs(component) > 1e-6 else math.inf
                ranges.append(distance if .1 <= distance <= 10. else math.inf)
            scan.ranges = ranges if self.wall_visible_to_scan else [math.inf]*len(ranges)
        if self.publish_scan:
            self.scan_pub.publish(scan)
        ready = Bool()
        ready.data = self.perception_enabled
        self.perception_pub.publish(ready)
        transform = TransformStamped()
        transform.header.frame_id, transform.child_frame_id = 'map', 'base_link'
        transform.header.stamp = stamp
        transform.transform.rotation.w = math.cos(self.heading/2)
        transform.transform.rotation.z = math.sin(self.heading/2)
        transform.transform.translation.x, transform.transform.translation.y = self.position
        self.tf.sendTransform(transform)
        if self.right_wall_map:
            frame = PoseStamped()
            frame.header.frame_id, frame.header.stamp = 'odom', stamp
            frame.pose.orientation.w = 1.
            self.camera_pose_pub.publish(frame)

    def send_targets(self):
        message = String()
        message.data = json.dumps({'targets': [
            {'id': marker_id, 'x': marker_id * 0.1, 'y': 0.5, 'observations': 3}
            for marker_id in (7, 18, 41)]})
        self.target_pub.publish(message)

    def destroy_node(self):
        self.spin_server.destroy()
        self.nav_server.destroy()
        self.path_server.destroy()
        super().destroy_node()


def spin_until(executor, predicate, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # Poll without waiting inside the executor. A ready DDS event may
        # repeatedly wake the wait set while a worker still owns its group.
        executor.spin_once(timeout_sec=0.)
        if predicate():
            return
        time.sleep(.001)
    raise AssertionError('Timed out waiting for ROS integration condition')


def shutdown_executor(executor):
    # Ubuntu and conda Jazzy builds can destroy the executor guard before
    # joining workers. Drain submitted callbacks while that guard is alive.
    drained = False
    try:
        deadline = time.monotonic() + 4.0
        while any(not task.done() and not task.cancelled() for task in executor._futures):
            assert time.monotonic() < deadline, 'Executor callbacks did not finish during cleanup'
            time.sleep(0.01)
        drained = True
        executor._executor.shutdown(wait=True)
        for callback in executor._futures:
            if callback.done():
                callback.result()  # Report callback errors before releasing ROS handles.
    finally:
        if not drained:
            executor._executor.shutdown(wait=False, cancel_futures=True)
        if 'wait_for_threads' in inspect.signature(executor.shutdown).parameters:
            assert executor.shutdown(timeout_sec=4.0, wait_for_threads=drained)
        else:
            assert executor.shutdown(timeout_sec=4.0)


@pytest.fixture
def runtime(tmp_path):
    objects = []
    resources = ExitStack()

    def create(*, limit=2.0, acceptance_delay=0.0, mapping_only=False,
               initial_spin=True, no_goal_timeout=20.0, surface_view=False,
               approach_markers=False, visual_coverage=False, right_wall=False, straight_wall=False,
               inspect_boxes=False, resume_boxes=None):
        args = ['--ros-args', '-p', f'output_dir:={tmp_path}',
                '-p', f'time_limit_sec:={float(limit)}',
                '-p', 'cancel_timeout_sec:=3.0',
                '-p', f'no_goal_timeout_sec:={float(no_goal_timeout)}',
                '-p', f'mapping_only:={str(mapping_only).lower()}',
                '-p', f'surface_view:={str(surface_view).lower()}',
                '-p', f'visual_coverage:={str(visual_coverage).lower()}',
                '-p', f'right_wall:={str(right_wall).lower()}',
                '-p', f'straight_wall:={str(straight_wall).lower()}',
                '-p', f'inspect_boxes_beside_wall:={str(inspect_boxes).lower()}',
                '-p', f'approach_markers:={str(approach_markers).lower()}']
        if resume_boxes is not None:
            args += ['-p', f'resume_boxes:={resume_boxes}']
        if initial_spin is not None:
            args += ['-p', f'initial_spin:={str(initial_spin).lower()}']
        rclpy.init(args=args)
        resources.callback(rclpy.try_shutdown)
        explorer = Explorer()
        resources.callback(explorer.destroy_node)
        robot = RobotDouble(acceptance_delay)
        resources.callback(robot.destroy_node)
        executor = MultiThreadedExecutor(num_threads=6)
        resources.callback(shutdown_executor, executor)
        executor.add_node(explorer)
        executor.add_node(robot)
        objects.extend((explorer, robot, executor))
        return explorer, robot, executor, tmp_path

    try:
        yield create
    finally:
        try:
            if objects:
                explorer, robot, executor = objects
                try:
                    if explorer.phase not in ('finished', 'error'):
                        explorer._finish('test_cleanup')
                        spin_until(executor, lambda: explorer.phase in ('finished', 'error'), timeout=4.0)
                finally:
                    robot.enabled, robot.shutdown_requested = False, True
                    executor.remove_node(robot)
                    executor.remove_node(explorer)
        finally:
            # ExitStack still destroys both nodes and shuts down the ROS context
            # if a callback/assertion fails, preserving the error without
            # poisoning every subsequent test's rclpy.init().
            resources.close()


def start_when_ready(explorer, robot, executor):
    robot.enabled = True
    spin_until(executor, lambda: explorer._readiness(time.monotonic())[0])
    client = robot.create_client(Trigger, 'mission/start')
    spin_until(executor, client.service_is_ready)
    future = client.call_async(Trigger.Request())
    spin_until(executor, future.done)
    assert future.result().success
    return future.result()


def test_runtime_cleanup_reports_callback_error_and_still_shuts_down_context(tmp_path):
    from rclpy.task import Future

    # Exercise the fixture's exceptional teardown directly: its original CI
    # failure left ROS initialized, causing every following runtime test to fail.
    fixture = runtime.__wrapped__(tmp_path)
    create = next(fixture)
    explorer, _robot, executor, _output = create()
    explorer._finish('test_cleanup_error')
    callback = Future()
    callback.set_exception(RuntimeError('injected callback failure'))
    executor._futures.append(callback)
    with pytest.raises(RuntimeError, match='injected callback failure'):
        next(fixture)
    assert not rclpy.ok()
    rclpy.init()
    rclpy.shutdown()


def test_lifecycle_query_recovers_from_missing_response(runtime):
    from rclpy.task import Future
    explorer, robot, executor, _ = runtime()
    spin_until(executor, lambda: all(c.service_is_ready() for c in explorer.lifecycle_clients))
    pending = Future()
    explorer.lifecycle_futures[0] = pending
    explorer.lifecycle_requested[0] = time.monotonic()
    explorer.last_lifecycle_poll = 0.0
    explorer._poll_lifecycle(time.monotonic())
    assert explorer.lifecycle_futures[0] is pending
    explorer.lifecycle_requested[0] -= 4.0
    explorer.last_lifecycle_poll = 0.0
    explorer._poll_lifecycle(time.monotonic())
    assert explorer.lifecycle_futures[0] is not pending
    spin_until(executor, lambda: all(explorer.lifecycle_active))


def test_blocked_mapping_start_retries_then_stops_without_movement(runtime):
    from concurrent.futures import Future
    from tb4_mission.fast_frontier import StartPositionBlocked
    explorer, robot, executor, _ = runtime(mapping_only=True)
    explorer.phase = 'running'
    now = time.monotonic()
    def blocked():
        future = Future()
        future.set_exception(StartPositionBlocked('test footprint blocked'))
        return future
    explorer.planning_future = blocked()
    explorer._mapping_tick(now)
    assert explorer.phase == 'running'
    assert explorer.reason.startswith('waiting_for_start_clearance:')
    assert explorer.pending_goal is None and robot.accepted == 0
    explorer.planning_future = blocked()
    explorer._mapping_tick(now + 10.1)
    assert explorer.phase in ('finished', 'error')
    assert explorer.reason.startswith('start_position_blocked:')
    assert explorer.pending_goal is None and robot.accepted == 0


def test_real_ros_readiness_time_limit_cancellation_and_map_export(runtime):
    explorer, robot, executor, output = runtime(limit=1.2)
    client = robot.create_client(Trigger, 'mission/start')
    spin_until(executor, client.service_is_ready)
    future = client.call_async(Trigger.Request())
    spin_until(executor, future.done)
    assert not future.result().success
    assert explorer.started is None and robot.accepted == 0
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'time_limit'
    assert robot.reset_count == 1
    assert robot.accepted == 1 and robot.cancelled == 1 and robot.completed == 1
    assert (output / 'map.pgm').read_bytes().startswith(b'P5\n')
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['stop_confirmed'] is True and summary['reason'] == 'time_limit'
    assert (output / 'map.yaml').exists()


def test_three_targets_cancel_active_spin_before_deadline(runtime):
    explorer, robot, executor, output = runtime(limit=8.0)
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.goal_handle is not None)
    robot.send_targets()
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'targets_found'
    assert robot.cancelled == 1 and robot.completed == 1
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['target_ids'] == [7, 18, 41]
    assert summary['elapsed_sec'] < 8.0


def test_stop_cancels_a_goal_accepted_after_stop_request(runtime):
    explorer, robot, executor, _ = runtime(limit=8.0, acceptance_delay=0.6)
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.accepted == 1)
    assert explorer.pending_goal is not None
    client = robot.create_client(Trigger, 'mission/stop')
    spin_until(executor, client.service_is_ready)
    future = client.call_async(Trigger.Request())
    spin_until(executor, future.done)
    assert future.result().success
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'operator_stop'
    assert robot.accepted == 1 and robot.cancelled == 1 and robot.completed == 1


def test_perception_loss_cancels_motion_and_saves_partial_map(runtime):
    explorer, robot, executor, output = runtime(limit=8.0)
    explorer.p['sensor_recovery_timeout_sec'] = 1.2
    explorer.p['sensor_recovery_stable_sec'] = .3
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.goal_handle is not None)
    robot.perception_enabled = False
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'sensor_recovery_timeout:camera_lidar_perception_not_ready'
    assert robot.cancelled == 1 and robot.completed == 1
    assert (output / 'map.pgm').exists()


def test_initial_spin_leads_to_navigation_for_camera_coverage_in_known_room(runtime):
    explorer, robot, executor, _ = runtime(limit=8.0)
    robot.complete_spins, robot.fully_known = True, True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.last_navigation_goal is not None)
    goal = robot.last_navigation_goal
    assert goal.header.frame_id == 'map'
    assert explorer.observed_positions
    assert explorer.action_kind == 'navigate'
    x, y = goal.pose.position.x, goal.pose.position.y
    assert (x * x + y * y) ** 0.5 > explorer.p['coverage_observation_radius']
    explorer._finish('test_coverage_verified')
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert robot.cancelled == 1 and robot.completed == 2


def test_mapping_starts_navigation_without_camera_or_panorama(runtime):
    explorer, robot, executor, output = runtime(mapping_only=True)
    robot.perception_enabled = False
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.last_navigation_goal is not None)
    assert explorer.action_kind == 'navigate'
    assert robot.accepted == 1 and robot.reset_count == 0
    assert not explorer.observed_positions
    explorer._finish('test_stop')
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert robot.cancelled == 1
    assert (output / 'map.yaml').exists()


def test_mapping_inspects_a_corner_once_without_requiring_a_frontier(runtime):
    explorer, robot, executor, output = runtime(mapping_only=True)
    robot.fully_known = robot.corner_map = robot.complete_navigation = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.reason == 'checking_frontier_completion')
    assert len(explorer.inspected_corners) == 1
    assert robot.accepted == robot.nav_executions == 1
    assert robot.spin_executions == robot.cancelled == 0
    explorer._finish('test_corner_inspected')
    spin_until(executor, lambda: explorer.phase == 'finished')
    summary = json.loads((output/'summary.json').read_text())
    assert len(summary['mapping_metrics']['inspected_corners']) == 1


def test_right_wall_drives_straight_and_keeps_recording_corners(runtime):
    explorer, robot, executor, output = runtime(limit=20., initial_spin=False, right_wall=True)
    robot.right_wall_map = robot.fully_known = robot.complete_spins = True
    robot.right_wall_corner_map = True
    robot.follow_duration = 1.3
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.position[0] > .12)
    assert not robot.wall_paths
    assert explorer.wall_follower.state == 'straight'
    assert any(v == pytest.approx(.20) and w == 0. for v, w in robot.wall_velocities)
    assert robot.spin_executions == 0
    assert robot.reset_count == 1
    spin_until(executor, lambda: bool(explorer.wall_detected_corners))
    explorer._finish('test_corner_recording')
    spin_until(executor, lambda: explorer.phase == 'finished')
    summary = json.loads((output/'summary.json').read_text())['right_wall']
    state = json.loads((output/'state.json').read_text())['right_wall']
    assert state['detected_corners'] == summary['detected_corners']
    assert summary['corner_frame'] == 'map'
    assert any(1.1 <= c['x'] <= 1.5 and 1.0 <= c['y'] <= 1.4 and c['first_seen_sec'] >= 0.
               for c in summary['detected_corners'])
    assert json.loads((output/'summary.json').read_text())['stop_confirmed']


def test_first_wall_after_long_route_search_does_not_complete_lap(runtime):
    explorer, robot, executor, _ = runtime(limit=20., initial_spin=False, right_wall=True)
    robot.right_wall_map = robot.fully_known = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.position[0] > .10)
    assert explorer.wall_start is None
    explorer.wall_travel = 3.01
    explorer.wall_follower.state = 'following'
    spin_until(executor, lambda: explorer.wall_start is not None)
    assert explorer.wall_start_travel >= 3.01
    assert not explorer.wall_loop_completed
    spin_until(executor, lambda: robot.position[0] > .35)
    assert not explorer.wall_loop_completed
    explorer._finish('test_first_wall')
    spin_until(executor, lambda: explorer.phase == 'finished')


def test_box_waits_until_wall_loop_closes_and_finishes_on_marker(runtime):
    explorer, robot, executor, out = runtime(limit=60., initial_spin=False, right_wall=True, inspect_boxes=True)
    robot.right_wall_map = robot.fully_known = robot.right_wall_corner_map = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.position[0] > .10)
    explorer.wall_follower.state = 'following'
    explorer.wall_detected_corners.append(dict(x=1.15, y=1.05, box_candidate=True,
                                               sources=['lidar'], first_seen_sec=1.))
    spin_until(executor, lambda: robot.position[0] > 1.45, timeout=25.)
    assert explorer.wall_start and not explorer.wall_loop_completed
    assert not explorer.box_visits and not explorer.box_queue and robot.nav_executions == 0
    # Move the fake base back to its starting pose after simulating a full lap.
    explorer.wall_travel = 5.
    robot.position, robot.heading = explorer.wall_start[:2], explorer.wall_start[2]
    spin_until(executor, lambda: len(robot.wall_paths) >= 1, timeout=15.)
    action = robot.wall_paths[0]
    assert action.controller_id == 'FollowPath' and len(action.path.poses) > 2 and robot.nav_executions == 0
    record = json.loads((out/'box_routes.jsonl').read_text().splitlines()[0])
    assert len(record['legs'][0]) == len(action.path.poses)
    assert explorer.wall_loop_completed and len(explorer.box_visits) == 1
    visit = explorer.box_visits[0]
    assert visit.wall_distance == pytest.approx(1.95, abs=.12)
    wall_travel = explorer.wall_travel
    robot.target_pub.publish(String(data=json.dumps({'frame_id': 'map', 'targets': [
        {'id': 71, 'x': 1.1, 'y': 1.2, 'observations': 3}]})))
    spin_until(executor, lambda: explorer.phase == 'finished', timeout=15.)
    assert not explorer.box_inspection and not explorer.box_queue and robot.cancelled >= 1
    assert explorer.wall_travel == wall_travel
    result = json.loads((out/'summary.json').read_text())
    assert result['reason'] == 'right_wall_loop_complete' and result['right_wall']['loop_completed']
    assert visit.phase == 'finished' and visit.box.marker_ids == {71}
    assert visit.box.faces == ['skipped_marker']*4


def test_right_wall_aligns_tracks_and_recovers_a_missing_wall_without_nav_goals(runtime):
    explorer, robot, executor, _ = runtime(limit=20., initial_spin=False, right_wall=True)
    robot.front_wall_map = robot.fully_known = True
    start_when_ready(explorer, robot, executor)

    spin_until(executor, lambda: robot.position[0] > .20)
    assert explorer.wall_start is None
    assert explorer.wall_travel == 0.
    assert robot.position[1] == pytest.approx(0.)

    spin_until(executor, lambda: explorer.wall_start is not None, timeout=14.)
    assert explorer.wall_start[0] == pytest.approx(.25, abs=.08)
    assert explorer.wall_start[2] == pytest.approx(math.pi/2, abs=.15)
    assert not robot.wall_paths
    assert any(v == 0. and w > 0. for v, w in robot.wall_velocities)
    spin_until(executor, lambda: robot.position[1] > .12)
    assert robot.spin_executions == 0
    robot.wall_visible_to_scan = False
    spin_until(executor, lambda: explorer.wall_follower.state == 'searching_right_wall' and
               robot.wall_velocity[0] == 0. and robot.wall_velocity[1] < 0.)
    robot.wall_visible_to_scan = True
    spin_until(executor, lambda: explorer.wall_follower.state == 'following' and robot.wall_velocity[0] > 0.)
    robot.publish_scan = False
    spin_until(executor, lambda: explorer.phase == 'recovering' and robot.wall_velocity == (0., 0.))
    assert explorer.reason == 'sensor_recovery:wall_follow_scan_stale'


def test_right_wall_skips_inspection_when_all_targets_seen_on_approach(runtime, monkeypatch):
    from tb4_mission.visual_coverage import RecessView

    explorer, robot, executor, _ = runtime(limit=25., initial_spin=False, right_wall=True)
    robot.right_wall_map = robot.fully_known = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.phase == 'running')
    explorer.wall_follower.state = 'following'
    explorer.visual_camera_frame = 'camera'
    explorer.wall_corner_exit = robot.position, time.monotonic()
    patches = frozenset([(1, 2, 1, 0), (1, 3, 1, 0)])
    monkeypatch.setattr(explorer.visual_coverage, 'right_corner_view',
                        lambda *args, **kwargs: RecessView(.9, math.pi*2/3, patches))
    spin_until(executor, lambda: explorer.wall_camera_view is not None)
    explorer.visual_coverage.observed.update(patches)
    # The skip counter changes before the executor finishes the wall-follow tick.
    spin_until(executor, lambda: explorer.wall_views_skipped == 1 and
               explorer.reason == 'right_wall_following' and robot.wall_velocity[0] > 0.)
    assert explorer.wall_camera_view is None
    assert explorer.wall_views_completed == explorer.wall_views_aborted == 0


def test_right_wall_camera_check_turns_at_mouth_and_restores_heading(runtime, monkeypatch):
    from tb4_mission.visual_coverage import RecessView

    explorer, robot, executor, _ = runtime(limit=45., initial_spin=False, right_wall=True)
    explorer.p['sensor_recovery_stable_sec'] = .3
    robot.right_wall_map = robot.fully_known = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.phase == 'running')
    explorer.wall_follower.state = 'following'
    explorer.visual_camera_frame = 'camera'
    explorer.wall_corner_exit = (robot.position[0]-.82, robot.position[1]), time.monotonic()
    patches = frozenset((1, row, 1, 0) for row in (2, 3, 4))
    monkeypatch.setattr(explorer.visual_coverage, 'right_corner_view',
                        lambda *args, **kwargs: RecessView(.12, math.pi*2/3, patches))
    # From the actual stopping point only a slightly later view of one patch remains.
    aims = iter([None, RecessView(0., math.pi*2/3, patches),
                 RecessView(0., math.pi/2, frozenset([min(patches)]))])
    monkeypatch.setattr(explorer.visual_coverage, 'aim_at_recess', lambda *args: next(aims))
    spin_until(executor, lambda: explorer.wall_camera_view is not None)
    view = explorer.wall_camera_view
    first_command = len(robot.wall_velocities)
    spin_until(executor, lambda: view.phase == 'photographing' and robot.wall_velocity[1] < -.05, timeout=12.)
    assert robot.wall_velocity[0] == 0.
    robot.publish_scan = False
    spin_until(executor, lambda: explorer.phase == 'recovering' and robot.wall_velocity == (0., 0.))
    assert view.phase == 'photographing'
    robot.publish_scan = True
    spin_until(executor, lambda: explorer.phase == 'running' and robot.wall_velocity[1] < -.05)
    assert view.paused_seconds >= .3
    spin_until(executor, lambda: view.camera is not None and view.camera.phase == 'observing',
               timeout=view.angle/view.rate+8.)
    assert robot.heading == pytest.approx(view.camera.target_heading, abs=.08)
    assert robot.wall_velocity == (0., 0.)
    spin_until(executor, lambda: explorer.wall_camera_view is None, timeout=10.)
    assert view.phase == 'complete' and view.adjusted_entry
    assert view.failure == 'insufficient_camera_frames'
    state = explorer._state()
    wall_state = state['right_wall']
    assert wall_state['recess_inspections_aborted'] == 1
    assert wall_state['recess_inspections_completed'] == 0
    assert wall_state['recess_inspection_sec'] > wall_state['camera_view_sec'] > 0.
    assert state['sensor_recovery_sec'] == round(view.paused_seconds, 2)
    assert robot.heading == pytest.approx(view.heading, abs=.08)
    commands = robot.wall_velocities[first_command:]
    assert any(linear > 0. and angular > 0. for linear, angular in commands)
    assert any(linear > 0. for linear, _ in commands)
    assert any(angular < 0. for _, angular in commands)
    assert any(angular > 0. for _, angular in commands)
    spin_until(executor, lambda: robot.wall_velocity[0] > 0.)


def test_observed_frontier_cancels_before_next_goal_and_finishes_without_spins(runtime):
    explorer, robot, executor, output = runtime(mapping_only=True)
    # Exercise the real 3s observation gate and 5s completion window without
    # stacking the production 2s planning pauses into one near-equal deadline.
    explorer.p['planning_interval_sec'] = 0.1
    robot.reveal_on_navigation = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.nav_executions == 1)
    spin_until(executor, lambda: explorer.reason == 'checking_frontier_completion')
    assert robot.cancelled == 1 and robot.completed == 1
    assert explorer.phase == 'running' and explorer.empty_since is not None
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'reachable_frontiers_exhausted'
    assert robot.accepted == 1 and robot.cancelled == 1 and robot.completed == 1
    assert robot.spin_executions == 0
    assert explorer.finished_at - explorer.empty_since >= 5.0
    assert not explorer.failure_counts.entries
    summary = json.loads((output/'summary.json').read_text())
    assert summary['stop_confirmed'] and summary['mapping_only']


def test_stopping_during_background_planning_cannot_dispatch_a_late_goal(runtime, monkeypatch):
    from tb4_mission import explorer as module
    original = module.plan_mapping
    def delayed(*args, **kwargs):
        time.sleep(.8)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, 'plan_mapping', delayed)
    explorer, robot, executor, _ = runtime(mapping_only=True)
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.planning_future is not None)
    explorer._finish('test_stop_while_planning')
    assert explorer.phase == 'finished'
    spin_until(executor, explorer.planning_future.done)
    assert robot.accepted == 0


def test_default_explore_navigates_without_forcing_an_initial_spin(runtime):
    explorer, robot, executor, _ = runtime(limit=8.0, initial_spin=None)
    assert explorer.p['initial_spin'] is False
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.last_navigation_goal is not None)
    assert robot.spin_executions == 0 and robot.nav_executions == 1
    assert explorer.successful_navigation_goals == 0


def test_spin_collision_703_replans_translation_without_retrying_panorama(runtime):
    explorer, robot, executor, output = runtime(limit=8.0, initial_spin=True)
    robot.spin_error_code = 703
    robot.unknown_start = True
    explorer.p['planning_interval_sec'] = 0.1
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.last_navigation_goal is not None)
    assert robot.spin_executions == 1 and robot.nav_executions == 1
    assert explorer.last_action_result['action'] == 'spin'
    assert explorer.last_action_result['error_code'] == 703
    assert not explorer.observed_positions
    assert explorer.spin_blocked_positions and not explorer._spin_allowed(0.0, 0.0)
    assert explorer._spin_allowed(1.0, 0.0)
    assert explorer.exploration_metrics['cleared_cells'] == 4
    explorer._finish('test_collision_recovery_verified')
    spin_until(executor, lambda: explorer.phase == 'finished')
    spin_until(executor, lambda: json.loads((output / 'state.json').read_text())['state'] == 'finished')
    state = json.loads((output / 'state.json').read_text())
    assert state['state'] == 'finished'
    assert state['blocked_spin_positions'] == 1
    assert state['last_action_error']['error_code'] == 703
    assert state['exploration_metrics']['reachable_cells'] > 0
    assert robot.completed == 2 and robot.cancelled == 1


def test_occupied_explore_start_waits_for_maps_then_reports_blocked_without_spin(runtime):
    explorer, robot, executor, output = runtime(limit=8.0, initial_spin=None, no_goal_timeout=0.6)
    explorer.p['planning_interval_sec'] = 0.1
    robot.occupied_start = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.reason.startswith('waiting_for_exploration_goal:'))
    assert explorer.phase == 'running' and robot.accepted == 0
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'start_position_blocked:start_occupied'
    assert robot.accepted == 0 and robot.spin_executions == 0
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['exploration_metrics']['no_goal_map_updates'] >= 3
    assert summary['exploration_metrics']['start_occupancy'] == 100
    assert summary['stop_confirmed']


def test_no_goal_wait_can_recover_after_initial_map_is_corrected(runtime):
    explorer, robot, executor, _ = runtime(limit=8.0, initial_spin=None, no_goal_timeout=3.0)
    explorer.p['planning_interval_sec'] = 0.1
    robot.occupied_start = True
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.reason.startswith('waiting_for_exploration_goal:'))
    robot.occupied_start = False
    robot.unknown_start = True
    spin_until(executor, lambda: robot.last_navigation_goal is not None)
    assert explorer.phase == 'running'
    assert robot.spin_executions == 0 and robot.nav_executions == 1
    assert explorer.exploration_metrics['cleared_cells'] == 4


def test_collision_with_no_goal_waits_without_repeated_spins_or_false_completion(runtime):
    explorer, robot, executor, output = runtime(limit=8.0, initial_spin=True, no_goal_timeout=1.5)
    explorer.p['planning_interval_sec'] = 0.1
    explorer.p['min_goal_distance'] = 10.0
    robot.spin_error_code = 703
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.reason.startswith('waiting_for_exploration_goal:'))
    assert explorer.phase == 'running' and robot.spin_executions == 1
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'no_safe_exploration_goal:rotation_blocked'
    assert robot.spin_executions == 1 and robot.nav_executions == 0
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['last_action_result']['error_code'] == 703
    assert summary['exploration_metrics']['no_goal_map_updates'] >= 3
    assert not explorer.observed_positions


@pytest.mark.parametrize('far_available', [True, False])
def test_explore_prefers_far_frontier_but_keeps_near_fallback(runtime, monkeypatch, far_available):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap, FrontierGoal
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.grid = GridMap(40, 30, .1, -1., -1., 0., tuple([0]*1200))
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (0., 0., 0.))
    calls, sent = [], []
    def candidates(*args, **kwargs):
        distance = kwargs['min_goal_distance']
        calls.append(distance)
        if distance == 1.0 and not far_available:
            return []
        x = 1.2 if distance == 1.0 else .4
        return [FrontierGoal(x, 0., 0., x, 5, 1.)]
    monkeypatch.setattr(module, 'find_frontiers', candidates)
    monkeypatch.setattr(explorer, '_send_navigation', lambda goal, **kwargs: sent.append(goal))
    explorer._exploration_tick(time.monotonic())
    assert calls == ([1.0] if far_available else [1.0, .35])
    assert sent[0].x == (1.2 if far_available else .4)
    assert explorer.exploration_metrics['near_goal_fallback'] is not far_available


@pytest.mark.parametrize('distance,coverage,expect_spin', [(.4, False, False),
                                                          (.9, False, False),
                                                          (3.1, False, True),
                                                          (.4, True, True)])
def test_short_frontier_hops_do_not_force_panorama_but_coverage_still_does(
        runtime, monkeypatch, distance, coverage, expect_spin):
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.phase = 'running'
    explorer.action_kind = 'navigate'
    explorer.action_goal = (distance, 0.)
    explorer.observation_anchor = (0., 0.)
    explorer.navigation_is_coverage = coverage
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (distance, 0., 0.))
    explorer._action_complete(True)
    assert explorer.need_spin is expect_spin
    assert explorer.observed_positions == []  # Translation is not a camera panorama.


@pytest.mark.parametrize('far_available', [True, False])
def test_coverage_uses_distance_preference_and_reports_near_fallback(runtime, monkeypatch, far_available):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap, FrontierGoal
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.grid = GridMap(40, 30, .1, -1., -1., 0., tuple([0]*1200))
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (0., 0., 0.))
    monkeypatch.setattr(module, 'find_frontiers', lambda *a, **k: [])
    calls, sent = [], []
    def candidate(*args, **kwargs):
        distance = kwargs['min_goal_distance']
        calls.append(distance)
        if distance == 1.0 and not far_available:
            return None
        x = 1.2 if distance == 1.0 else .4
        return FrontierGoal(x, 0., 0., x, 0, 1.)
    monkeypatch.setattr(module, 'find_coverage_goal', candidate)
    monkeypatch.setattr(explorer, '_send_navigation', sent.append)
    explorer._exploration_tick(time.monotonic())
    assert calls == ([1.0] if far_available else [1.0, .35])
    assert sent[0].x == (1.2 if far_available else .4)
    assert explorer.exploration_metrics['coverage_goal']
    assert explorer.exploration_metrics['near_goal_fallback'] is not far_available


def test_translation_watchdog_ignores_slam_progress_and_resets_on_odom_motion(runtime, monkeypatch):
    explorer, _, _, _ = runtime(initial_spin=None)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (0., 0.))
    explorer.translation_checkpoint = (0., 0.)
    explorer.translation_checkpoint_time = 100.
    assert not explorer._translation_stalled(109.)
    assert explorer._translation_stalled(110.)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (.10, 0.))
    assert not explorer._translation_stalled(111.)
    assert explorer.translation_checkpoint_time == 111.
    assert explorer.last_progress == 111.
    monkeypatch.setattr(explorer, '_motion_position', lambda: None)
    assert not explorer._translation_stalled(200.)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (.10, 0.))
    assert not explorer._translation_stalled(201.)


def test_initial_zero_distance_feedback_does_not_poison_progress(runtime):
    from types import SimpleNamespace
    explorer,_,_,_=runtime(initial_spin=None)
    explorer.action_kind='navigate'
    explorer.last_progress=0.
    for invalid in [0.,-1.,float('nan')]:
        explorer._feedback(SimpleNamespace(feedback=SimpleNamespace(distance_remaining=invalid)),explorer.action_token)
        assert explorer.last_progress==0. and math.isinf(explorer.best_remaining)
    explorer._feedback(SimpleNamespace(feedback=SimpleNamespace(distance_remaining=5.)),explorer.action_token)
    assert explorer.best_remaining==5. and explorer.last_progress>0.
    explorer.last_progress=0.
    explorer._feedback(SimpleNamespace(feedback=SimpleNamespace(distance_remaining=4.)),explorer.action_token)
    assert explorer.best_remaining==4. and explorer.last_progress>0.


@pytest.mark.parametrize('motion,growth,expected', [(0.,0.,False),(.1,0.,True),(0.,.1,True)])
def test_success_without_motion_or_map_growth_is_excluded(runtime, monkeypatch, motion, growth, expected):
    from tb4_mission.frontier import GridMap
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.grid = GridMap(10, 10, .1, 0., 0., 0., tuple([0]*100))
    explorer.phase = 'running'
    explorer.action_kind, explorer.action_goal = 'navigate', (1., 0.)
    explorer.navigation_start_position = (0., 0.)
    explorer.navigation_start_area = 1.-growth
    monkeypatch.setattr(explorer, '_motion_position', lambda: (motion, 0.))
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (motion, 0., 0.))
    explorer._action_complete(True)
    assert explorer.successful_navigation_goals == int(expected)
    assert bool(explorer.blacklist.active(time.monotonic())) is not expected
    if not expected:
        assert not explorer.need_spin


def test_stationary_navigation_is_cancelled_before_retrying(runtime, monkeypatch):
    explorer, robot, executor, _ = runtime(limit=8., initial_spin=None)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (0., 0.))
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.action_kind == 'navigate' and explorer.goal_handle is not None)
    explorer.translation_checkpoint_time = time.monotonic()-11.
    spin_until(executor, lambda: robot.cancelled == 1 and explorer.goal_handle is None)
    assert explorer.successful_navigation_goals == 0
    assert explorer.blacklist.active(time.monotonic())
    assert robot.nav_executions == 1


def test_initial_heading_grace_is_bounded_and_used_only_once(runtime, monkeypatch):
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.action_started = 100.
    explorer.translation_checkpoint_time = 100.
    explorer.translation_checkpoint = (0., 0.)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (0., 0.))
    monkeypatch.setattr(explorer, '_path_heading_error', lambda: 2.)
    assert not explorer._translation_stalled(110.)  # legitimate initial turn
    assert not explorer._translation_stalled(114.)
    assert explorer._translation_stalled(124.)  # grace cannot extend indefinitely
    monkeypatch.setattr(explorer, '_path_heading_error', lambda: .1)
    assert not explorer._translation_stalled(125.)
    assert explorer.initial_heading_aligned
    assert explorer.last_progress == 125.
    monkeypatch.setattr(explorer, '_path_heading_error', lambda: 2.)
    assert explorer._translation_stalled(135.)  # no second grace when turning again


def test_repeated_stalls_stop_after_terminal_result_instead_of_spinning_again(runtime, monkeypatch):
    from tb4_mission.frontier import GridMap
    explorer, _, _, output = runtime(initial_spin=None)
    explorer.grid = GridMap(10, 10, .1, 0., 0., 0., tuple([0]*100))
    explorer.phase = 'running'
    explorer.started = time.monotonic()
    explorer.navigation_start_position = (0., 0.)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (0., 0.))
    for i in range(3):
        explorer.action_kind, explorer.action_goal = 'navigate', (float(i), 0.)
        explorer.action_cancel_reason = 'no_translation_progress'
        explorer._action_complete(False)
    assert explorer.reason == 'repeated_navigation_stall'
    assert explorer.phase == 'finished'
    assert json.loads((output/'summary.json').read_text())['consecutive_stalls'] == 3


def test_general_explore_uses_persistent_failure_exclusions(runtime, monkeypatch):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.grid = GridMap(40, 30, .1, -1., -1., 0., tuple([0]*1200))
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (0., 0., 0.))
    for _ in range(3):
        explorer.failure_counts.add(1., 0.)
    received = []
    def no_frontiers(*args, **kwargs):
        received.extend(kwargs['blacklist'])
        return []
    monkeypatch.setattr(module, 'find_frontiers', no_frontiers)
    monkeypatch.setattr(module, 'find_coverage_goal', lambda *a, **k: None)
    explorer._exploration_tick(time.monotonic())
    assert (1., 0., explorer.p['blacklist_radius']) in received


def test_alignment_follows_path_tangent_and_rejects_old_goal_paths(runtime, monkeypatch):
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.action_kind, explorer.action_goal = 'navigate', (0., 1.)
    explorer.navigation_plan_stamp = explorer.get_clock().now().nanoseconds
    path = Path()
    path.header.frame_id = 'map'
    path.header.stamp = explorer.get_clock().now().to_msg()
    path.poses = [PoseStamped(), PoseStamped()]
    path.poses[-1].pose.position.y = 1.
    explorer._path(path)
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (0., 0., 0.))
    import math
    assert explorer._path_heading_error() == pytest.approx(math.pi/2)
    explorer.navigation_path = None
    explorer.navigation_plan_stamp += 1_000_000_000
    explorer._path(path)
    assert explorer.navigation_path is None


def test_frontier_selection_prefers_less_turning_for_comparable_information(runtime, monkeypatch):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap, FrontierGoal
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.grid = GridMap(40, 30, .1, -1., -1., 0., tuple([0]*1200))
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (0., 0., 0.))
    forward = FrontierGoal(1.2, 0., 0., 1.2, 5, 1.)
    backward = FrontierGoal(-1.2, 0., 0., 1.2, 5, 1.1)
    monkeypatch.setattr(module, 'find_frontiers', lambda *a, **k: [backward, forward])
    sent = []
    monkeypatch.setattr(explorer, '_send_navigation', sent.append)
    explorer._exploration_tick(time.monotonic())
    assert sent == [forward]


def test_temporary_sensor_loss_cancels_then_resumes_without_resetting_targets(runtime):
    explorer, robot, executor, _ = runtime(limit=8., initial_spin=None)
    explorer.p['sensor_recovery_stable_sec'] = .3
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.goal_handle is not None)
    started = explorer.started
    robot.perception_enabled = False
    spin_until(executor, lambda: explorer.phase == 'recovering' and robot.cancelled == 1
               and explorer.goal_handle is None)
    assert robot.nav_executions == 1 and not explorer.blacklist.entries
    robot.perception_enabled = True
    spin_until(executor, lambda: robot.nav_executions == 2)
    assert explorer.phase == 'running' and explorer.sensor_recovery_count == 1
    assert robot.reset_count == 1 and explorer.started == started
    assert explorer.consecutive_stalls == 0


def test_recovery_stability_resets_on_flapping_and_stop_is_final(runtime, monkeypatch):
    from tb4_mission.frontier import GridMap
    explorer, _, _, _ = runtime(initial_spin=None)
    explorer.grid = GridMap(10, 10, .1, 0., 0., 0., tuple([0]*100))
    explorer.started = time.monotonic()
    explorer.phase = 'recovering'
    explorer.sensor_recovery_started = 100.
    explorer.p['sensor_recovery_stable_sec'] = .5
    monkeypatch.setattr(explorer, '_readiness', lambda now: (True, 'ready'))
    explorer._recovery_tick(100.)
    explorer._recovery_tick(100.3)
    assert explorer.phase == 'recovering'
    monkeypatch.setattr(explorer, '_readiness', lambda now: (False, 'scan_stale'))
    explorer._recovery_tick(100.4)
    assert explorer.sensor_ready_since is None
    monkeypatch.setattr(explorer, '_readiness', lambda now: (True, 'ready'))
    explorer._recovery_tick(100.5)
    explorer._recovery_tick(100.9)
    assert explorer.phase == 'recovering'
    explorer._finish('operator_stop')
    explorer._tick()
    assert explorer.phase == 'finished' and explorer.reason == 'operator_stop'


def test_mission_deadline_still_applies_during_sensor_recovery(runtime):
    explorer, robot, executor, _ = runtime(limit=8., initial_spin=None)
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.goal_handle is not None)
    robot.perception_enabled = False
    spin_until(executor, lambda: explorer.phase == 'recovering')
    explorer.started = time.monotonic()-8.
    spin_until(executor, lambda: explorer.phase == 'finished')
    assert explorer.reason == 'time_limit' and robot.nav_executions == 1


def test_recovery_does_not_resume_until_delayed_goal_has_terminated(runtime):
    explorer, robot, executor, _ = runtime(limit=8., initial_spin=None, acceptance_delay=.5)
    explorer.p['sensor_recovery_stable_sec'] = .2
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: robot.accepted == 1)
    robot.perception_enabled = False
    spin_until(executor, lambda: explorer.phase == 'recovering')
    robot.perception_enabled = True
    spin_until(executor, lambda: robot.nav_executions == 2)
    assert robot.cancelled == 1 and robot.completed == 1
    assert explorer.phase == 'running'


def test_recovery_cancel_timeout_never_allows_another_goal(runtime, monkeypatch):
    from tb4_mission.frontier import GridMap
    explorer, robot, _, output = runtime(initial_spin=None)
    explorer.grid = GridMap(10, 10, .1, 0., 0., 0., tuple([0]*100))
    explorer.phase = 'recovering'
    explorer.started = time.monotonic()
    explorer.sensor_recovery_started = 100.
    explorer.cancel_started = 100.
    explorer.goal_handle = object()  # no terminal confirmation has arrived
    monkeypatch.setattr(explorer, '_readiness', lambda now: (True, 'ready'))
    explorer._recovery_tick(104.)
    assert explorer.phase == 'error'
    assert explorer.reason == 'sensor_recovery_cancel_unconfirmed'
    assert robot.accepted == 0
    assert not json.loads((output/'summary.json').read_text())['stop_confirmed']


def test_marker_candidate_is_prioritized_only_if_fresh_unconfirmed_and_safe(runtime, monkeypatch):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap, FrontierGoal
    from std_msgs.msg import String
    explorer, _, _, _ = runtime(initial_spin=None, approach_markers=True)
    explorer.grid = GridMap(40, 30, .1, -1., -1., 0., tuple([0]*1200))
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (0., 0., 0.))
    payload = {'frame_id': 'map', 'targets': [{'id': 817, 'x': 2., 'y': 0.,
                                             'observations': 1, 'stamp': 100.}]}
    explorer._marker_candidates(String(data=json.dumps(payload)))
    goal = FrontierGoal(.9,0.,0.,.9,0,1.)
    monkeypatch.setattr(module, 'find_marker_approach', lambda *a, **k: goal)
    sent=[]
    monkeypatch.setattr(explorer, '_send_navigation', lambda goal, **kwargs: sent.append(goal))
    monkeypatch.setattr(module, 'find_frontiers', lambda *a, **k: [])
    monkeypatch.setattr(module, 'find_coverage_goal', lambda *a, **k: None)
    now=time.monotonic()
    explorer._exploration_tick(now)
    assert sent == [goal]
    assert explorer.exploration_metrics['marker_approach_id']==817
    explorer.next_plan=0.
    explorer._exploration_tick(now+.1)
    assert sent==[goal]  # cooldown prevents repeated candidate goals
    explorer.marker_candidates_seen = now + 31.
    assert explorer._available_markers(now + 31.) == []  # Republishing the same frame cannot retry.
    payload['targets'][0]['stamp'] = 101.
    explorer._marker_candidates(String(data=json.dumps(payload)))
    assert explorer._available_markers(now + 31.) == []  # Stale topic delivery is still rejected.
    explorer.marker_candidates_seen = now + 31.
    assert explorer._available_markers(now + 31.) == payload['targets']
    explorer.marker_candidates_seen = now
    explorer.marker_approach_attempts.clear()
    explorer.target_ids.add(817)
    explorer.next_plan=0.
    explorer._exploration_tick(now+.2)
    assert sent==[goal]
    explorer.target_ids.clear()
    explorer.next_plan=0.
    explorer._exploration_tick(now+5.)
    assert sent==[goal]  # stale input does not drive the robot


def test_single_marker_frame_interrupts_immediately_but_waits_for_old_action_to_end(runtime, monkeypatch):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import FrontierGoal
    explorer, robot, executor, _ = runtime(limit=20., initial_spin=None, approach_markers=True)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (0., 0.))
    start_when_ready(explorer, robot, executor)
    spin_until(executor, lambda: explorer.goal_handle is not None and explorer.action_kind == 'navigate')
    approach = FrontierGoal(1.2, .2, 0., 1.3, 0, 1.)

    def frontal_approach(*args, surface_normal, **kwargs):
        assert surface_normal == [-1., 0.]
        return approach

    monkeypatch.setattr(module, 'find_marker_approach', frontal_approach)
    assert time.monotonic()-explorer.action_started < 2.
    explorer._marker_candidates(String(data=json.dumps({'frame_id':'map','targets':[
        {'id':817,'x':2.4,'y':.2,'observations':1,'normal':[-1.,0.]}]})))
    spin_until(executor, lambda: robot.nav_executions == 2)
    assert robot.cancelled == robot.completed == 1
    assert explorer.navigation_marker_id == 817
    assert robot.last_navigation_goal.pose.position.x == 1.2
    assert explorer.blacklist.entries == []  # Redirects are not failed exploration goals.
    explorer.action_started = time.monotonic()-3.
    assert not explorer._interrupt_for_marker(time.monotonic())


def test_marker_arrival_verifies_without_panorama_and_resumes_when_confirmed(runtime, monkeypatch):
    explorer, _, _, _ = runtime(limit=20., initial_spin=None, approach_markers=True)
    explorer.phase, explorer.started = 'running', time.monotonic()
    explorer.action_kind, explorer.navigation_marker_id = 'navigate', 7
    explorer.navigation_start_position = (0., 0.)
    monkeypatch.setattr(explorer, '_motion_position', lambda: (1., 0.))
    monkeypatch.setattr(explorer, '_readiness', lambda now: (True, 'ready'))
    monkeypatch.setattr(explorer, '_poll_lifecycle', lambda now: None)
    monkeypatch.setattr(explorer, '_publish_state', lambda: None)
    explorer._action_complete(True)
    assert explorer.marker_verify_id == 7 and not explorer.need_spin
    assert explorer._state()['marker_verify_id'] == 7 and explorer._state()['marker_verify_stamp'] > 0.
    planned = []
    monkeypatch.setattr(explorer, '_exploration_tick', planned.append)
    explorer._tick()
    assert not planned and explorer.reason == 'verifying_marker:7'
    explorer.target_ids.add(7)
    explorer._tick()
    assert planned and explorer.marker_verify_id is None


def test_unreachable_marker_never_dispatches_a_navigation_goal(runtime, monkeypatch):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap
    explorer, _, _, _ = runtime(initial_spin=None, approach_markers=True)
    explorer.grid = GridMap(40,30,.1,-1.,-1.,0.,tuple([0]*1200))
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (0.,0.,0.))
    explorer._marker_candidates(String(data=json.dumps({'frame_id':'map','targets':[
        {'id':7,'x':2.,'y':0.,'observations':3}]})))
    monkeypatch.setattr(module, 'find_marker_approach', lambda *a, **k: None)
    monkeypatch.setattr(module, 'find_frontiers', lambda *a, **k: [])
    monkeypatch.setattr(module, 'find_coverage_goal', lambda *a, **k: None)
    sent=[]
    monkeypatch.setattr(explorer, '_send_navigation', lambda *a, **k: sent.append(a))
    explorer._exploration_tick(time.monotonic())
    assert not sent and 7 in explorer.marker_approach_attempts


def test_visual_coverage_prefers_a_near_wall_over_frontiers_and_exports_metrics(runtime, monkeypatch):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap

    explorer, _, _, output = runtime(limit=20., visual_coverage=True)
    explorer.phase, explorer.started = 'running', time.monotonic()
    width, height = 72, 60
    cells = tuple(100 if i//width in (19, 40) else 0 for i in range(width*height))
    explorer.grid = GridMap(width, height, .1, 0., 0., 0., cells)
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (1.5, 3., 0.))
    def unexpected_frontier(*args, **kwargs):
        pytest.fail('A nearby wall viewpoint should precede frontier selection')
    monkeypatch.setattr(module, 'find_frontiers', unexpected_frontier)
    dispatched = []
    monkeypatch.setattr(explorer, '_dispatch', lambda client, action, kind, pos: dispatched.append(
        (client, action, kind, pos)))
    explorer._exploration_tick(time.monotonic())
    assert len(dispatched) == 1
    client, action, kind, position = dispatched[0]
    assert client is explorer.nav and isinstance(action, NavigateToPose.Goal) and kind == 'navigate'
    assert explorer.surface_path_client is None and explorer.navigation_surface_path is None
    assert explorer.exploration_metrics['visual_coverage']['phase'] == 'nearest_wall'
    assert not explorer.need_spin
    explorer.action_kind, explorer.action_goal = kind, position
    explorer._action_complete(True)
    assert not explorer.need_spin
    assert explorer.visual_arrived is not None

    explorer._targets(String(data=json.dumps({'targets': [{'id': 7, 'x': 1., 'y': 4., 'observations': 3}]})))
    assert explorer.target_ids == {7}
    explorer._finish('test_visual_coverage')
    report = json.loads((output/'visual_coverage.json').read_text())
    summary = json.loads((output/'summary.json').read_text())
    assert report['metrics'] == summary['visual_coverage']
    assert (output/'wall-coverage.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert len(report['partial']) + len(report['unseen']) == len(report['unobserved'])
    assert report['metrics']['marker_first_confirmed_sec']['7'] >= 0.
    assert report['metrics']['unseen_wall_goals'] == 1
    assert report['plans'][0]['predicted_new_patches'] > 0


@pytest.mark.parametrize('all_observed', [False, True])
def test_visual_coverage_ignores_marker_quota_and_reports_whether_all_faces_were_seen(
        runtime, monkeypatch, all_observed):
    from tb4_mission import explorer as module
    from tb4_mission.frontier import GridMap

    explorer, _, _, output = runtime(limit=.1, visual_coverage=True)
    now = time.monotonic()
    explorer.phase, explorer.started = 'running', now-20.
    explorer.target_ids = {7, 18, 41}
    fake_handle = object()
    explorer.pending_goal = fake_handle
    explorer.action_started = explorer.last_progress = now
    monkeypatch.setattr(explorer, '_poll_lifecycle', lambda now: None)
    monkeypatch.setattr(explorer, '_readiness', lambda now: (True, 'ready'))
    monkeypatch.setattr(explorer, '_publish_visual_coverage', lambda now: None)
    explorer._tick()
    assert explorer.phase == 'running' and explorer.pending_goal is fake_handle
    assert not explorer.cancel_requested

    width, height = 40, 30
    cells = tuple(100 if i%width == 15 else 0 for i in range(width*height))
    explorer.grid = GridMap(width, height, .1, 0., 0., 0., cells)
    explorer.pending_goal = None
    explorer.empty_since = now-30.
    explorer.map_updates = 10
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (.75, 1.35, 0.))
    monkeypatch.setattr(module, 'find_frontiers', lambda *args, **kwargs: [])
    monkeypatch.setattr(explorer.visual_coverage, 'find_viewpoint', lambda *args, **kwargs: (None, 0))
    if all_observed:
        explorer.visual_coverage.observed.update(explorer.visual_coverage.surface_patches(explorer.grid))
    explorer._exploration_tick(now)
    summary = json.loads((output/'summary.json').read_text())
    assert summary['reason'] == ('visual_coverage_complete' if all_observed else 'visual_coverage_incomplete')
    assert (summary['visual_coverage']['unobserved_patches'] == 0) == all_observed


@pytest.mark.parametrize('event,approach_markers,cancel_reason', [
    ('obstacle', False, 'surface_path_blocked'),
    ('marker', True, 'marker_candidate'),
    ('marker', False, None),
])
def test_surface_route_continues_past_markers_by_default(runtime, monkeypatch, event, approach_markers, cancel_reason):
    from types import SimpleNamespace

    from nav2_msgs.action import FollowPath
    from tb4_mission import explorer as module
    from tb4_mission.frontier import FrontierGoal, GridMap

    explorer, _, _, _ = runtime(limit=20., initial_spin=None, surface_view=True,
                                 approach_markers=approach_markers)
    explorer.phase, explorer.started = 'running', time.monotonic()
    width, height = 80, 60
    cells = tuple(100 if i//width in (19, 40) else 0 for i in range(width*height))
    explorer.grid = GridMap(width, height, .1, 0., 0., 0., cells)
    explorer.surface_path_client = SimpleNamespace(server_is_ready=lambda: True)
    sent = []

    def dispatch(client, goal, kind, position):
        sent.append((client, goal))
        explorer.action_kind, explorer.action_goal = kind, position
        explorer.action_started = explorer.last_progress = time.monotonic()
        explorer.pending_goal = object()

    frontier = FrontierGoal(6., 3., 0., 4.5, 8, 1.)
    monkeypatch.setattr(module, 'find_frontiers', lambda *a, **kw: [frontier])
    monkeypatch.setattr(explorer, '_robot_pose', lambda: (1.5, 3., 0.))
    monkeypatch.setattr(explorer, '_readiness', lambda now: (True, 'ready'))
    monkeypatch.setattr(explorer, '_poll_lifecycle', lambda now: None)
    monkeypatch.setattr(explorer, '_dispatch', dispatch)
    explorer._exploration_tick(time.monotonic())
    client, action = sent[-1]
    assert client is explorer.surface_path_client and isinstance(action, FollowPath.Goal)
    assert action.path.header.frame_id == 'map' and action.controller_id == 'SurfaceWave'
    assert len(action.path.poses) > 16
    assert explorer.exploration_metrics['surface_wall_gain_m'] > 0.

    if event == 'obstacle':
        blocked = list(cells)
        position = action.path.poses[len(action.path.poses)//2].pose.position
        col, row = explorer.grid.world_to_cell(position.x, position.y)
        blocked[row*width+col] = 100
        explorer.grid = GridMap(width, height, .1, 0., 0., 0., tuple(blocked))
        explorer.map_updates += 1
    else:
        candidate = {'id': 817, 'x': 2.4, 'y': 4., 'observations': 1, 'normal': [0., -1.]}
        explorer._marker_candidates(String(data=json.dumps({'frame_id': 'map', 'targets': [candidate]})))
    explorer._tick()
    assert explorer.action_cancel_reason == cancel_reason and len(sent) == 1
    if cancel_reason is None:
        explorer._targets(String(data=json.dumps({'targets': [dict(candidate, observations=3)]})))
        explorer._tick()
        assert explorer.target_ids == {817}
        assert not explorer.cancel_requested and len(sent) == 1 and explorer.navigation_surface_path is not None
        explorer.pending_goal = None
        explorer._action_complete(True)
        assert explorer.marker_verify_id is None
        return
    explorer._tick()
    assert len(sent) == 1

    explorer.pending_goal = None
    explorer._action_complete(False)
    explorer._exploration_tick(time.monotonic())
    assert explorer.navigation_surface_path is None and len(sent) == 2
    assert sent[-1][0] is explorer.nav
    assert explorer.navigation_marker_id == (817 if event == 'marker' else None)
    assert explorer.blacklist.entries == []
    explorer.pending_goal = None


def test_lidar_corner_saved_with_beam_time_and_deduplicated(runtime, monkeypatch):
    from tb4_mission.right_wall import ScanCorner
    from tf2_ros import TransformException

    explorer, robot, executor, output = runtime(limit=20., right_wall=True)
    robot.right_wall_map = robot.fully_known = True
    start_when_ready(explorer, robot, executor)
    scan = LaserScan()
    scan.header.frame_id = 'box_test_laser'
    scan.header.stamp = explorer.get_clock().now().to_msg()
    scan.ranges = [1.] * 11
    scan.angle_increment, scan.time_increment = .05, .001
    hit = ScanCorner(10, 'convex', 90.)
    stamp = rclpy.time.Time.from_msg(scan.header.stamp)
    beam_received = []
    lookup = explorer.tf.lookup_transform
    def stamped_transform(target, source, when, *args, **kwargs):
        if source != 'box_test_laser':
            return lookup(target, source, when, *args, **kwargs)
        beam_received.append(when.nanoseconds)
        if len(beam_received) == 1:
            raise TransformException('late TF')
        transform = TransformStamped()
        transform.transform.translation.x = 1.
        transform.transform.rotation.z = transform.transform.rotation.w = math.sqrt(.5)
        return transform
    monkeypatch.setattr(explorer.tf, 'lookup_transform', stamped_transform)
    now = time.monotonic()
    for wait in (0., .2, .4):
        explorer._record_scan_corners(scan, (hit,), now+wait)
    assert len(beam_received) == 2
    expected = stamp.nanoseconds+round(1e9*hit.beam*scan.time_increment)
    assert abs(beam_received[-1]-expected) <= 1
    explorer._finish('test_box_recording')
    spin_until(executor, lambda: explorer.phase == 'finished')
    corners = json.loads((output/'summary.json').read_text())['right_wall']['detected_corners']
    box, = [c for c in corners if c.get('box_candidate')]
    assert box['lidar_observations'] == 1 and box['sources'] == ['lidar']
    assert (box['x'], box['y']) == pytest.approx((1.-math.sin(.5), math.cos(.5)), abs=.001)


def box_tick_with_view_result(explorer, now):
    explorer._box_tick(now)
    if explorer.box_view_job is not None:
        explorer.box_view_job[1].result(timeout=4.)
        explorer._box_tick(now)


def test_post_lap_boxes_continue_past_blocked_box_then_recheck(runtime, monkeypatch):
    from types import SimpleNamespace
    from tb4_mission.right_wall import WallLine
    from tb4_mission.box_inspection import find_boxes, BoxInspection
    from test_box_inspection import course

    e, _, _, _ = runtime(limit=35., right_wall=True, inspect_boxes=True)
    e.grid, e.wall_detected_corners = course()
    boxes = find_boxes(e.grid, e.wall_detected_corners, .55)
    e.visual_coverage.camera_angles = (-.5, .5)
    e.visual_coverage.camera_mount = (.08, .006, .02)
    pose = (*e.grid.cell_to_world(25, 40), 0.)
    obs = SimpleNamespace(right_wall=WallLine(0., .95), virtual_side=False, passing_points=None)
    e.wall_follower.state = 'following'
    for box in boxes:
        center = box.vertices.mean(axis=0)
        sample = (center[0], center[1]-1., 0.)
        e._record_box_wall_sample(sample, sample[:2], 0., obs)
    e._queue_lap_boxes(pose)
    assert len(e.box_queue) == 2 and not e.box_visits
    first = min(e.box_queue, key=lambda v: math.dist(pose[:2], v.box.vertices.mean(axis=0))).box
    original = BoxInspection._visible
    monkeypatch.setattr(BoxInspection, '_visible', lambda self, *args:
                        not self.box.same_object(first) and original(self, *args))
    monkeypatch.setattr(e, '_robot_pose', lambda: pose)
    monkeypatch.setattr(e, '_wall_observation', lambda **kw: obs)
    sent = []
    monkeypatch.setattr(e, '_send_navigation', lambda goal, *, surface_path: sent.append(goal))
    e.wall_loop_completed = True
    box_tick_with_view_result(e, 1.)
    assert len(e.deferred_boxes) == 1 and not sent and not e.box_inspection
    box_tick_with_view_result(e, 2.)
    assert len(sent) == 1 and e.box_inspection.box is not first
    e.box_inspection.box.marker_ids.add(71)
    box_tick_with_view_result(e, 3.)
    assert e.box_queue[0].box is first and not e.deferred_boxes
    monkeypatch.setattr(BoxInspection, '_visible', original)
    box_tick_with_view_result(e, 4.)
    assert len(sent) == 2 and e.box_inspection.box is first
    assert all(len(v.departure_plan) for v in e.box_visits)


def test_straight_wall_retries_incomplete_box_without_another_lap(runtime, monkeypatch):
    from types import SimpleNamespace
    from tb4_mission.box_inspection import BoxInspection, BoxVisit, find_boxes
    from test_box_inspection import course

    e, _, _, _ = runtime(right_wall=True, straight_wall=True, inspect_boxes=True)
    e.phase = 'running'
    e.grid, e.wall_detected_corners = course()
    first, second = find_boxes(e.grid, e.wall_detected_corners, .55)
    e.box_candidates = [first, second]
    pose = (*e.grid.cell_to_world(25, 40), 0.)
    done = BoxVisit(first, pose, 4., phase='finished')
    retry = BoxVisit(second, pose, 4.)
    e.visual_coverage.camera_angles = (-.5, .5)
    e.visual_coverage.camera_mount = (.08, .006, .02)
    e.box_inspection = BoxInspection(second, (-.5,.5), (.08,.006,.02), .22)
    second.faces[0] = 'viewed'
    e.box_inspection.end_patrol()
    e.box_visits = [done, retry]
    e.wall_loop_completed = True
    monkeypatch.setattr(e, '_robot_pose', lambda: pose)
    monkeypatch.setattr(e, '_wall_observation', lambda **kw: SimpleNamespace(passing_points=None))
    sent = []
    monkeypatch.setattr(e, '_send_navigation', lambda goal, *, surface_path: sent.append(goal))
    box_tick_with_view_result(e, 1.)
    assert e.wall_loop_completed and e.box_visits == [done] and e.deferred_boxes == [retry]
    box_tick_with_view_result(e, 2.)
    assert e.reason == 'waiting_to_retry_boxes' and not sent
    now = e.box_retry_at
    box_tick_with_view_result(e, now)
    assert e.wall_loop_completed and e.box_visits == [done, retry] and len(sent) == 1
    assert e.box_inspection.box is second and second.faces == ['viewed']+['pending']*3
    second.faces = ['viewed']*4
    e.box_inspection.end_patrol()
    box_tick_with_view_result(e, now+1.)
    box_tick_with_view_result(e, now+2.)
    assert retry.phase == 'finished' and e.reason == 'right_wall_loop_complete'


def test_straight_wall_waits_past_deadline_and_resumes_after_sensors_return(runtime, monkeypatch):
    e, _, _, _ = runtime(limit=1., right_wall=True, straight_wall=True)
    now = time.monotonic()
    e.started = now-200.
    e.phase = 'running'
    e.target_ids = {1, 2, 3}
    monkeypatch.setattr(e, '_readiness', lambda t: (False, 'scan_missing'))
    e._tick()
    assert e.phase == 'recovering'
    e.sensor_recovery_started = now-60.
    e._tick()
    assert e.phase == 'recovering'
    monkeypatch.setattr(e, '_readiness', lambda t: (True, 'ready'))
    e._recovery_tick(now+1.)
    e._recovery_tick(now+2.+e.p['sensor_recovery_stable_sec'])
    assert e.phase == 'running'


def test_straight_wall_waits_for_terminal_nav_result_before_recovery(runtime):
    from types import SimpleNamespace
    from concurrent.futures import Future
    from action_msgs.msg import GoalStatus

    e, _, _, _ = runtime(right_wall=True, straight_wall=True)
    result = Future()
    e.phase, e.action_kind = 'running', 'navigate'
    e.goal_handle = SimpleNamespace(get_result_async=lambda: result, cancel_goal_async=Future)
    e._action_fault('action_result_unavailable')
    assert e.phase == 'motion_unconfirmed' and e.cancel_requested
    e.retry_result_at = time.monotonic()-1.
    e._tick()
    assert e.phase == 'motion_unconfirmed' and e.goal_handle is not None
    result.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED, result=SimpleNamespace(error_code=0)))
    assert e.phase == 'recovering' and e.goal_handle is None


def test_post_lap_known_marker_drives_until_measured_inside_radius(runtime, monkeypatch):
    from types import SimpleNamespace
    from tb4_mission.box_inspection import BoxVisit, find_boxes
    from test_box_inspection import course

    e, _, _, _ = runtime(limit=35., right_wall=True, inspect_boxes=True)
    e.grid, corners = course()
    box = find_boxes(e.grid, corners, .55)[0]
    e.visual_coverage.camera_angles = (-.5, .5)
    e.visual_coverage.camera_mount = (.08, .006, .02)
    pose = (*e.grid.cell_to_world(118, 58), 0.)
    # A one-shot confirmation can arrive during sensor recovery before box dispatch.
    e.phase = 'recovering'
    mx, my = box.face(0)[0]
    e._targets(String(data=json.dumps({'frame_id': 'map', 'targets': [
        {'id': 71, 'x': mx, 'y': my, 'observations': 5}]})))
    e.phase = 'running'
    e.box_candidates = [box]
    visit = BoxVisit(box, pose, 4., phase='queued')
    e.box_queue = [visit]
    monkeypatch.setattr(e, '_robot_pose', lambda: pose)
    monkeypatch.setattr(e, '_wall_observation', lambda **kw: SimpleNamespace(passing_points=None))
    sent = []
    monkeypatch.setattr(e, '_send_navigation', sent.append)
    e.wall_loop_completed = True
    e._box_tick(1.)
    assert len(sent) == 1 and box.marker_ids == {71} and not box.approached
    assert e.box_inspection.phase == 'approaching_marker' and not visit.departure_plan
    pose = (sent[0].x, sent[0].y, math.pi)
    e.box_inspection.navigation_result(True)
    e._box_tick(2.)
    assert len(sent) == 1 and not e.box_inspection and visit.phase == 'finished'
    report = visit.report(1)
    assert report['within_2m'] and report['closest_approach_m'] <= 2.

def test_box_route_distant_detour_and_near_stop(runtime, monkeypatch):
    from types import SimpleNamespace
    from nav_msgs.msg import Path
    from tb4_mission.box_inspection import BoxInspection
    from tb4_mission.box_route import BoxRouteGrid
    from tb4_mission.frontier import GridMap
    import numpy as np

    e, _, _, _ = runtime(right_wall=True, straight_wall=True, inspect_boxes=True)
    data = np.zeros((100, 130), dtype=np.int8)
    e.grid = GridMap(130, 100, .05, 0., 0., 0., data.ravel())
    pose = (*e.grid.cell_to_world(20, 45), 0.)
    goal = (*e.grid.cell_to_world(106, 45), 0.)
    original, = BoxRouteGrid(e.grid, [], [], .22).plan(pose, [goal])
    obs = SimpleNamespace(passing_points=np.array([[2., 0.]]), leg_boundary=())
    e.wall_odom = Odometry()
    e.phase, e.action_kind = 'running', 'navigate'
    e.navigation_surface_path = original
    e.navigation_path = Path()
    e.box_inspection = BoxInspection(SimpleNamespace(marker_ids=set(), stop_for_marker=False), (-.5,.5), (0.,0.,0.), .22)
    e.box_inspection.phase = 'approaching'
    e.wall_loop_completed = True
    monkeypatch.setattr(e, '_robot_pose', lambda: pose)
    monkeypatch.setattr(e, '_wall_observation', lambda **kw: obs)
    events = []
    monkeypatch.setattr(e, '_log_box_route', lambda event, detail: events.append((event, detail)))
    e._monitor_box_route(1.)
    assert not e.cancel_requested and e.box_detour is not None
    assert events[-1][1]['source'] == 'lidar_return' and events[-1][1]['ahead_m'] > 1.
    e.box_detour[1].result(timeout=4.)
    obs.passing_points = np.empty((0,2))
    e._monitor_box_route(1.2)
    assert not e.cancel_requested and e.box_detour is None and e.navigation_surface_path is original
    obs.passing_points = np.array([[2.,0.]])
    e._monitor_box_route(2.)
    e.box_detour[1].result(timeout=4.)
    e.scan_seen += .5
    e._monitor_box_route(2.5)
    assert e.action_cancel_reason == 'box_route_swap' and e.navigation_surface_path is original
    assert e.box_route_job and e.box_route_job[2]
    e._action_complete(False)
    assert e.box_route_job and e.box_inspection.phase == 'approaching'
    issued = []
    monkeypatch.setattr(e, '_send_navigation', lambda goal, surface_path: issued.append(surface_path))
    pose = (pose[0]+.07, pose[1], pose[2])
    obs.passing_points = np.array([[1.93,0.]])
    e.box_inspection.update_scan(pose, obs.passing_points)
    e._dispatch_box_route(pose)
    assert len(issued) == 1 and issued[0].poses[0][:2] == pytest.approx(pose[:2])
    e.navigation_surface_path = issued[0]
    e.action_kind = 'navigate'
    obs.passing_points = np.array([[.4,0.]])
    e._monitor_box_route(3.)
    assert e.action_cancel_reason == 'box_path_blocked' and e.box_detour is None
    assert events[-1][0] == 'braking_stop' and events[-1][1]['ahead_m'] <= .6

@pytest.mark.parametrize('only_near_wall', [False, True])
def test_old_box_queue_rechecks_chair_leg_wall_before_motion(runtime, tmp_path, only_near_wall):
    from tb4_mission.box_inspection import BoxVisit, find_boxes
    from test_box_inspection import add_perimeter_by_first_box, course

    grid, corners = course()
    add_perimeter_by_first_box(grid)
    old_boxes = find_boxes(grid, corners, .55)
    entries = [BoxVisit(box, (0., 0., 0.), 2.).report(i)
               for i, box in enumerate(old_boxes[:1] if only_near_wall else old_boxes, 1)]
    source = tmp_path/'old_lap'
    source.mkdir()
    wall = dict(loop_completed=True, corner_frame='map', detected_corners=corners, deferred_boxes=entries)
    (source/'summary.json').write_text(json.dumps(dict(right_wall=wall)))
    (source/'targets.csv').write_text('id,x,y\n42,8.,8.\n')
    e, robot, _, _ = runtime(right_wall=True, straight_wall=True, inspect_boxes=True, resume_boxes=source)
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    msg.info.width, msg.info.height, msg.info.resolution = grid.width, grid.height, grid.resolution
    msg.info.origin.position.x, msg.info.origin.position.y = grid.origin_x, grid.origin_y
    msg.info.origin.orientation.z = math.sin(grid.origin_yaw/2)
    msg.info.origin.orientation.w = math.cos(grid.origin_yaw/2)
    cells = grid.data.reshape(grid.height, grid.width)
    cells[[43, 53], 66] = 100
    msg.data = cells.ravel().tolist()
    e._map(msg)
    assert [v.box.corner_indices for v in e.box_queue] == ([] if only_near_wall else [{4}])
    assert e.wall_detected_corners[2]['inspection_filter'] == 'near_mapped_leg_wall'
    assert e.phase == ('finished' if only_near_wall else 'waiting')
    assert robot.accepted == 0 and not e.wall_motion_sent


@pytest.mark.parametrize('blocked', [False, True])
def test_resume_boxes_waits_for_localization_then_dispatches_from_current_pose(runtime, tmp_path, monkeypatch, blocked):
    from std_srvs.srv import Empty
    from geometry_msgs.msg import PoseWithCovarianceStamped

    source = tmp_path/'previous'
    source.mkdir()
    entry = dict(vertices=[[1., 1.], [1.5, 1.], [1.5, 1.5], [1., 1.5]],
                 corner_numbers=[1], faces=['viewed', 'pending', 'navigating', 'unobserved'],
                 marker_ids=[], departure=[-30., -30., 0.], wall_distance_m=2.)
    wall = dict(loop_completed=True, corner_frame='map', detected_corners=[], box_inspections=[entry])
    (source/'summary.json').write_text(json.dumps(dict(right_wall=wall)))
    (source/'targets.csv').write_text('id,x,y\n42,8.,8.\n')
    e, robot, executor, _ = runtime(right_wall=True, straight_wall=True, inspect_boxes=True,
                                    resume_boxes=source)
    robot.perception_enabled = False
    robot.right_wall_map = robot.fully_known = robot.right_wall_corner_map = robot.enabled = True
    spin_until(executor, lambda: e.grid is not None and all(e.lifecycle_active))
    assert e._start() == (False, 'waiting_for_initial_pose_in_saved_map')
    assert robot.accepted == 0 and e.wall_loop_completed
    assert e.box_queue[0].box.faces == ['viewed', 'pending', 'pending', 'pending']
    pose = PoseWithCovarianceStamped()
    pose.header.frame_id = 'map'
    pose.header.stamp = robot.get_clock().now().to_msg()
    pose.pose.pose.orientation.w = 1.
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    publisher = robot.create_publisher(PoseWithCovarianceStamped, 'amcl_pose', qos)
    publisher.publish(pose)
    spin_until(executor, lambda: e._readiness(time.monotonic())[0])
    e.map_seen -= 60.
    assert e._readiness(time.monotonic())[0]
    if blocked:
        monkeypatch.setattr(e, '_probe_clear', lambda *_: False)

    def stationary_update(request, response):
        assert not robot.wall_paths
        pose.header.stamp = robot.get_clock().now().to_msg()
        publisher.publish(pose)
        return response

    robot.create_service(Empty, 'request_nomotion_update', stationary_update)
    start_when_ready(e, robot, executor)
    spin_until(executor, lambda: bool(robot.wall_paths), timeout=15.)
    assert e.box_visits[0].departure[:2] == pytest.approx((0., 0.), abs=.1)
    assert any(v > 0. for v, _ in robot.wall_velocities) == (not blocked)
    assert any(v < 0. for v, _ in robot.wall_velocities) == (not blocked)
    assert e.probe_phase is None
    assert e.wall_start is None and e.wall_travel == 0.
    assert not e.perception_ready


def test_box_arrival_hands_off_before_translation_watchdog(runtime, monkeypatch):
    from action_msgs.msg import GoalStatus
    from test_box_inspection import inspection
    e, _, _, _ = runtime(right_wall=True, inspect_boxes=True)
    e.grid, _, patrol = inspection()
    e.box_inspection = patrol
    goal = patrol.entry_goal(e.grid, e.grid.cell_to_world(25, 40), 0.)
    e.phase, e.started, e.action_kind = 'running', time.monotonic(), 'navigate'
    e.goal_handle = object()
    pose = (goal.x+.06, goal.y, goal.yaw+1.)
    monkeypatch.setattr(e, '_robot_pose', lambda: pose)
    monkeypatch.setattr(e, '_readiness', lambda now: (True, 'ready'))
    monkeypatch.setattr(e, '_request_cancel', lambda: None)
    e._tick()
    assert e.action_cancel_reason == 'box_camera_alignment'
    assert patrol.phase == 'approaching' and not patrol.used
    e.goal_handle = None
    e.last_action_result = dict(status=GoalStatus.STATUS_CANCELED)
    e._action_complete(False)
    assert patrol.phase == 'observing' and not patrol.used
    assert patrol.box.faces == ['pending']*4


def test_box_tick_verifies_visible_faces_without_a_motion_goal(runtime, monkeypatch):
    from types import SimpleNamespace
    from nav_msgs.msg import Odometry
    from tb4_mission.box_inspection import BoxVisit
    from test_box_inspection import inspection
    e, _, _, _ = runtime(right_wall=True, inspect_boxes=True)
    e.grid, box, e.box_inspection = inspection()
    view = e.box_inspection._candidate(1)
    pose = (*view.xy, view.yaw)
    e.box_visits.append(BoxVisit(box, pose, 2.))
    e.wall_odom = Odometry()
    monkeypatch.setattr(e, '_robot_pose', lambda: pose)
    monkeypatch.setattr(e, '_wall_observation', lambda **kw: SimpleNamespace(passing_points=None))
    e._box_tick(1.)
    assert e.box_inspection.phase == 'observing' and e.box_view_job is None and e.box_route_job is None
    e._box_tick(1.2)
    arrived = e.box_inspection.arrived
    for delta in (.1, .4, .8):
        e.box_inspection.record_frame(e.grid, view.camera_xy, view.yaw+e.box_inspection.mount[2], arrived+delta)
    assert [i for i, face in enumerate(box.faces) if face == 'viewed'] == sorted(view.sides)
    assert not e.wall_motion_sent and e.goal_handle is None and e.pending_goal is None


@pytest.mark.parametrize(('tf_delay', 'odom_delay', 'turn', 'allow', 'accepted'), [
    (.02, .02, .15, True, True), (.02, .02, .15, False, False), (.12, .02, 0., True, False),
    (.02, .20, 0., True, False), (.04, .02, 1.2, True, False),
    (.08, .08, 0., True, True), (.08, .08, .1, True, False), (-.08, .02, 0., True, False),
])
def test_chair_scan_accepts_nearby_tf_only_with_subcell_motion(tf_delay, odom_delay, turn, allow, accepted):
    from types import SimpleNamespace
    from rclpy.time import Time
    from tf2_ros import TransformException

    scan = Time(seconds=10)
    latest = TransformStamped()
    latest.header.stamp = Time(nanoseconds=scan.nanoseconds-round(tf_delay*1e9)).to_msg()
    latest.transform.translation.x = 1.
    latest.transform.rotation.w = 1.
    odom = Odometry()
    odom.header.stamp = Time(nanoseconds=scan.nanoseconds-round(odom_delay*1e9)).to_msg()
    odom.twist.twist.linear.x, odom.twist.twist.angular.z = .23, turn

    def lookup(target, source, stamp):
        if stamp.nanoseconds:
            raise TransformException('scan is newer than the latest transform')
        return latest

    node = SimpleNamespace(p={'map_frame': 'map', 'base_frame': 'base_link'}, wall_odom=odom, row_tf_bridges=0,
                           tf=SimpleNamespace(lookup_transform=lookup), grid=SimpleNamespace(resolution=.05))
    pose = Explorer._wall_scan_pose(node, scan, allow)
    assert pose == ((1., 0., 0.) if accepted else None)
    assert node.row_tf_bridges == int(accepted and tf_delay > .06)


@pytest.mark.parametrize('outcome', ['arrived', 'unreached', 'blocked'])
def test_wall_revisit_checks_actual_pose_and_clearance_after_nav(runtime, monkeypatch, outcome):
    from types import SimpleNamespace
    from tb4_mission.frontier import FrontierGoal
    from test_wall_revisit import room

    e, _, _, _ = runtime(right_wall=True, straight_wall=True, inspect_boxes=True)
    e.p['wall_faces'] = True
    e.grid, e.started, e.wall_loop_completed = room(), 0., True
    e.wall_history = [(-1., 7., 0.)]
    monkeypatch.setattr(e, '_robot_pose', lambda: e.wall_history[-1])
    goal = FrontierGoal(1., 7., 0., 2., 0, 1.)
    sent, turns, finished = [], [], []
    monkeypatch.setattr(e.nav, 'server_is_ready', lambda: True)
    monkeypatch.setattr('tb4_mission.explorer.next_wall_view', lambda *args: (goal, {}))
    monkeypatch.setattr(e, '_send_navigation', sent.append)
    monkeypatch.setattr(e, '_finish', finished.append)
    monkeypatch.setattr(e, '_wall_observation', lambda **kw: SimpleNamespace(rotation_clear=outcome!='blocked'))
    monkeypatch.setattr(e, '_publish_wall_velocity', lambda linear, angular: turns.append((linear,angular)))
    e._box_tick(1.)
    assert sent == [goal] and not finished
    if outcome != 'unreached':
        e.wall_history.append((goal.x,goal.y,0.))
    e._box_tick(2.)
    e._box_tick(2.4)
    if outcome == 'arrived':
        assert turns[-1][0] == 0 and turns[-1][1] < 0
        for yaw, now in [(-.72, 5.), (.72, 9.)]:
            e.wall_history.append((goal.x,goal.y,yaw))
            e._box_tick(now)
        assert turns[-1] == (0.,0.)
    else:
        assert all(t == (0.,0.) for t in turns)
    assert e.revisit_goal is None and len(e.wall_attempts) == 1
    monkeypatch.setattr('tb4_mission.explorer.next_wall_view', lambda *args: (None, {}))
    e._box_tick(10.)
    assert len(sent) == 1 and finished == ['right_wall_loop_complete']


def test_robot_wall_faces_waits_for_perception_and_uses_capture_stamps(runtime, monkeypatch):
    from geometry_msgs.msg import PoseStamped
    from test_wall_revisit import room

    e, _, _, _ = runtime(right_wall=True, straight_wall=True, inspect_boxes=True)
    e.grid = room()
    e.p['wall_faces'] = True
    e.map_seen = e.scan_seen = e.perception_seen = e._now()
    assert e._readiness(e.map_seen) == (False, 'camera_lidar_perception_not_ready')
    e.perception_ready = True
    e.perception_seen -= e.p['perception_timeout_sec']+1.
    assert e._readiness(e.map_seen) == (False, 'camera_lidar_perception_not_ready')
    tf = TransformStamped()
    tf.transform.rotation.w = 1.
    monkeypatch.setattr(e.tf, 'lookup_transform', lambda *args: tf)
    e.visual_coverage.camera_mount = (.08, .02, 0.)
    message = PoseStamped()
    message.header.stamp = e.get_clock().now().to_msg()
    message.header.frame_id = e.p['odom_frame']
    message.pose.position.x, message.pose.position.y = -.92, 7.02
    message.pose.orientation.y = message.pose.orientation.w = math.sqrt(.5)
    for now in (1.,1.2,1.4):
        e._camera_view_pose(message)
        e._record_visible_surfaces(now)
    assert len(e.wall_history) == 1
    assert e.wall_history[0] == pytest.approx((-1.,7.,0.))
