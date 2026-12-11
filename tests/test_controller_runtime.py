"""Load the real Nav2 shim+MPPI in an isolated ROS domain with a free costmap.

No hardware or robot launch: only this test's fake odom/TF and FollowPath action.
"""
import math
import os
from pathlib import Path
import subprocess
import time

import pytest

if os.environ.get('TB4_RUN_ROS_TESTS') != '1':
    pytest.skip('Set TB4_RUN_ROS_TESTS=1', allow_module_level=True)
rclpy = pytest.importorskip('rclpy')
yaml = pytest.importorskip('yaml')
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, TransformStamped, TwistStamped
from lifecycle_msgs.srv import ChangeState
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Odometry, Path as NavigationPath
from rclpy.action import ActionClient
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from tb4_mission.frontier import FrontierGoal
from tb4_mission.launch_config import nav2_parameters
from tb4_mission.surface_navigation import SurfaceNavigation, WallSegment


def test_real_controller_rotates_then_tracks_a_surface_path(tmp_path, monkeypatch):
    # A dedicated domain also isolates this process from other runtime test suites.
    monkeypatch.setenv('ROS_DOMAIN_ID', '94')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    vendor=Path(get_package_share_directory('turtlebot4_navigation'))/'config/nav2.yaml'
    config=nav2_parameters(yaml.safe_load(vendor.read_text()), radius=.22,
                           surface_view=True)
    local=config['local_costmap']['local_costmap']['ros__parameters']
    local.update(global_frame='odom', rolling_window=True, width=6, height=6,
                 resolution=.05, plugins=['inflation_layer'], track_unknown_space=False)
    params=tmp_path/'controller.yaml'
    params.write_text(yaml.safe_dump({k:config[k] for k in ['controller_server','local_costmap']}))
    rclpy.init(args=[])
    node=Node('synthetic_controller_driver')
    tf=TransformBroadcaster(node)
    odom_pub=node.create_publisher(Odometry,'odom',10)
    commands=[]
    motion_trace = []
    x = y = 0.
    last = time.monotonic()
    track_commands = False
    node.create_subscription(TwistStamped,'cmd_vel',commands.append,100)
    heading=[0.]
    static = StaticTransformBroadcaster(node)
    map_to_odom = TransformStamped()
    map_to_odom.header.frame_id, map_to_odom.child_frame_id = 'map', 'odom'
    map_to_odom.transform.rotation.w = 1.
    static.sendTransform(map_to_odom)

    def publish_pose():
        nonlocal x, y, last
        now = time.monotonic()
        dt, last = min(.08, now-last), now
        vx = wz = 0.
        if track_commands and commands:
            vx, wz = commands[-1].twist.linear.x, commands[-1].twist.angular.z
            x += vx*math.cos(heading[0]+wz*dt/2)*dt
            y += vx*math.sin(heading[0]+wz*dt/2)*dt
            heading[0] += wz*dt
            motion_trace.append((x, y))
        stamp=node.get_clock().now().to_msg()
        transform=TransformStamped()
        transform.header.frame_id,transform.child_frame_id='odom','base_link'
        transform.header.stamp=stamp
        transform.transform.translation.x, transform.transform.translation.y = x, y
        transform.transform.rotation.z=math.sin(heading[0]/2)
        transform.transform.rotation.w=math.cos(heading[0]/2)
        tf.sendTransform(transform)
        odom=Odometry()
        odom.header=transform.header
        odom.child_frame_id='base_link'
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation=transform.transform.rotation
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = vx, wz
        odom_pub.publish(odom)

    node.create_timer(.02,publish_pose)
    stream=(tmp_path/'controller.log').open('w')
    executable='/opt/ros/jazzy/lib/nav2_controller/controller_server'
    process=subprocess.Popen([executable,'--ros-args','--params-file',str(params)],
                             stdout=stream,stderr=subprocess.STDOUT)

    def until(predicate,seconds=10):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.02)
            if predicate():return
            if process.poll() is not None:break
        stream.flush()
        pytest.fail('Controller condition timed out:\n'+(tmp_path/'controller.log').read_text()[-5000:])

    handle=None
    try:
        lifecycle=node.create_client(ChangeState,'controller_server/change_state')
        until(lifecycle.service_is_ready)
        for transition in [1,3]:
            request=ChangeState.Request();request.transition.id=transition
            result=lifecycle.call_async(request)
            until(result.done)
            assert result.result().success
        client=ActionClient(node,FollowPath,'follow_path')
        until(client.server_is_ready)
        path=NavigationPath();path.header.frame_id='odom'
        path.header.stamp=node.get_clock().now().to_msg()
        for i in range(21):
            pose=PoseStamped();pose.header=path.header
            pose.pose.position.x=-i*.05
            pose.pose.orientation.z=1.
            path.poses.append(pose)
        goal=FollowPath.Goal();goal.path=path;goal.controller_id='FollowPath'
        pending=client.send_goal_async(goal)
        until(pending.done)
        handle=pending.result();assert handle.accepted
        until(lambda:any(abs(m.twist.angular.z)>.005 for m in commands))
        assert all(abs(m.twist.linear.x)<1e-6 for m in commands)
        heading[0]=math.pi  # Synthetic robot has now aligned with the path.
        until(lambda:any(m.twist.linear.x>.02 for m in commands))
        assert all(m.twist.linear.x>=-1e-6 for m in commands)
        assert max(m.twist.linear.x for m in commands)<=.201
        assert max(abs(m.twist.angular.z) for m in commands)<=.601
        cancel=handle.cancel_goal_async();until(cancel.done)
        terminal=handle.get_result_async();until(terminal.done)

        heading[0] = 0.
        commands.clear()
        goal_pose = FrontierGoal(2.4, 0., 0., 2.4, 0, 0.)
        wall = WallSegment(0., -.9, 1., 0., 2.8)
        surface = SurfaceNavigation()._right_wall_wave(goal_pose, wall, 0., .9, .9, 1.)
        assert surface.cycles == 2
        path = NavigationPath()
        path.header.frame_id = 'map'
        path.header.stamp = node.get_clock().now().to_msg()
        for px, py, yaw in surface.poses:
            pose = PoseStamped(header=path.header)
            pose.pose.position.x, pose.pose.position.y = px, py
            pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
            path.poses.append(pose)
        track_commands = True
        pending = client.send_goal_async(FollowPath.Goal(path=path, controller_id='SurfaceWave'))
        until(pending.done)
        handle = pending.result()
        assert handle.accepted
        terminal = handle.get_result_async()
        until(terminal.done, seconds=30)
        assert terminal.result().status == GoalStatus.STATUS_SUCCEEDED
        assert math.dist((x, y), surface.poses[-1][:2]) < .16
        assert x > 2.2
        for start in (0., 1.2):
            lateral = [py for px, py in motion_trace if start <= px <= start+1.2]
            assert min(lateral) < -.08 and max(lateral) > -.06
        assert all(command.twist.linear.x >= -1e-6 for command in commands)
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill();process.wait(timeout=5)
        stream.close()
        node.destroy_node()
        rclpy.try_shutdown()
