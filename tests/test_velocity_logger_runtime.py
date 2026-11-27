"""Verify the read-only recorder with actual ROS messages, on an isolated domain."""
import csv
import os
import time
import pytest

if os.environ.get('TB4_RUN_ROS_TESTS') != '1':
    pytest.skip('Set TB4_RUN_ROS_TESTS=1', allow_module_level=True)

rclpy = pytest.importorskip('rclpy')
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from tb4_mission.velocity_logger import VelocityLogger


def test_velocity_trace_records_every_stage_and_flushes_on_close(tmp_path):
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}'])
    node = None
    try:
        node = VelocityLogger()
        assert node.count_publishers('cmd_vel') == 0
        plan = Path()
        plan.header.frame_id = 'map'
        plan.poses = [PoseStamped(), PoseStamped()]
        plan.poses[1].pose.position.x = .3
        plan.poses[1].pose.position.y = .4
        node.record_path(plan)
        node.record_path(Path())
        publishers = [(topic, node.create_publisher(kind, topic, 10), kind)
                      for topic, kind in [('cmd_vel_nav', TwistStamped),
                                          ('cmd_vel_smoothed', TwistStamped),
                                          ('cmd_vel', TwistStamped), ('odom', Odometry)]]
        until = time.monotonic() + 1.5
        while time.monotonic() < until:
            for topic, publisher, kind in publishers:
                msg = kind()
                msg.header.stamp.sec = 123
                velocity = msg.twist.twist if topic == 'odom' else msg.twist
                velocity.linear.x, velocity.angular.z = .15, -.2
                publisher.publish(msg)
            rclpy.spin_once(node, timeout_sec=.02)
        node.destroy_node()
        node = None
        with (tmp_path/'velocity.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert {row['topic'] for row in rows} == {t for t, _, _ in publishers}
        assert all(float(row['linear_m_s']) == pytest.approx(.15) for row in rows)
        assert all(float(row['angular_rad_s']) == pytest.approx(-.2) for row in rows)
        assert all(float(row['message_stamp_sec']) == 123 for row in rows)
        with (tmp_path/'paths.csv').open() as f:
            paths = list(csv.DictReader(f))
        assert paths[0]['frame'] == 'map'
        assert float(paths[0]['length_m']) == pytest.approx(.5)
        assert float(paths[0]['end_y']) == .4
        assert paths[1]['poses'] == '0' and paths[1]['end_x'] == ''
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
