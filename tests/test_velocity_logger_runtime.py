"""Verify the read-only recorder with actual ROS messages, on an isolated domain."""
import csv
import json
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
        with (tmp_path/'sensor_arrivals.csv').open() as f:
            arrivals = list(csv.DictReader(f))
        assert arrivals and all(r['sensor'] == 'odom' for r in arrivals)
        assert all(float(r['header_stamp_sec']) == 123. and float(r['monotonic_sec']) > 0 for r in arrivals)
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


def test_camera_health_uses_detector_header_relay_without_another_image_reader(tmp_path):
    from sensor_msgs.msg import Image
    from tb4_mission.marker_detector import MarkerDetector

    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}'])
    logger = detector = None
    try:
        logger, detector = VelocityLogger(), MarkerDetector()
        image = Image()
        image.header.frame_id = 'camera_optical'
        image.header.stamp = detector.get_clock().now().to_msg()
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline and not logger.sensor_counts.get('image'):
            detector.on_image(image)
            rclpy.spin_once(logger, timeout_sec=.02)
        assert logger.sensor_counts.get('image', 0) > 0
        assert logger.sensor_latest['image'] == image.header
        # Only the detector receives pixels; RViz is absent and the logger receives Header.
        assert detector.count_subscribers(detector.p['image_topic']) == 1
        assert all(s.msg_type is not Image for s in logger.subscriptions)
    finally:
        if detector is not None:
            detector.destroy_node()
        if logger is not None:
            logger.destroy_node()
        rclpy.try_shutdown()


def test_sensor_health_reports_missing_stale_data_and_lidar_height(tmp_path):
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Header

    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}',
                     '-p', 'map_frame:=world', '-p', 'odom_frame:=robot_odom',
                     '-p', 'base_frame:=robot_base'])
    node = None
    try:
        node = VelocityLogger()
        assert all(s.msg_type.__name__ != 'Image' for s in node.subscriptions)
        node.record_health()  # No data: distinguish missing sensors from failed TF.
        stamp = int(node.get_clock().now().nanoseconds*1e-9)
        previous_scan = LaserScan()
        previous_scan.header.frame_id = 'laser'
        previous_scan.header.stamp.sec = stamp - 6
        node.sensor_header(previous_scan, 'scan')
        node.sensor_receive_times['scan'] -= 3.
        scan = LaserScan()
        scan.header.frame_id = 'laser'
        scan.header.stamp.sec = stamp - 3
        node.sensor_header(scan, 'scan')
        header = Header()
        header.frame_id, header.stamp = 'camera', scan.header.stamp
        node.record_header(header, 'image')
        for parent, child, z in [('world', 'robot_odom', 0.),
                                 ('robot_odom', 'robot_base', -.30),
                                 ('robot_base', 'laser', .19)]:
            transform = TransformStamped()
            transform.header.frame_id, transform.child_frame_id = parent, child
            transform.transform.translation.z = z
            transform.transform.rotation.w = 1.
            node.tf.set_transform_static(transform, 'test')
        node.record_health()
        node.destroy_node()
        node = None
        with (tmp_path/'sensor_tf.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        scan_rows = [r for r in rows if r['kind'] == 'scan']
        assert scan_rows[0]['status'] == 'missing'
        assert scan_rows[1]['received_count'] == '2'
        assert float(scan_rows[1]['age_sec']) >= 3.
        image = next(r for r in rows if r['kind'] == 'image' and r['received_count'] == '1')
        assert image['frame'] == 'camera' and float(image['age_sec']) >= 3.
        lidar = next(r for r in rows if r['kind'] == 'tf'
                     and r['frame'] == 'robot_odom' and r['source_frame'] == 'laser')
        assert lidar['status'] == 'ok'
        assert float(lidar['z']) == pytest.approx(-.11)
        assert float(lidar['roll_rad']) == float(lidar['pitch_rad']) == 0.
        assert any(r['kind'] == 'tf' and r['status'] != 'ok' for r in rows)
        with (tmp_path/'robot_safety.csv').open() as stream:
            gaps = [row for row in csv.DictReader(stream) if row['kind'] == 'sensor_receive_gap']
        assert len(gaps) == 1 and gaps[0]['source'] == 'scan'
        gap = json.loads(gaps[0]['detail_json'])
        assert gap['receive_gap_sec'] == pytest.approx(3., abs=.02)
        assert gap['stamp_gap_sec'] == 3.
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


def test_robot_warnings_are_saved_without_recursing_into_own_logger(tmp_path):
    from rcl_interfaces.msg import Log
    rclpy.init(args=['--ros-args', '-p', f'output_dir:={tmp_path}'])
    node = None
    try:
        node = VelocityLogger()
        node.record_rosout(Log(name='motion_control', level=Log.WARN, msg='BACKUP_LIMIT'))
        node.record_rosout(Log(name=node.get_name(), level=Log.WARN, msg='own warning'))
        node.record_rosout(Log(name='motion_control', level=Log.INFO, msg='routine message'))
        node.destroy_node();node=None
        with (tmp_path/'robot_safety.csv').open() as stream:
            rows=[r for r in csv.DictReader(stream) if r['kind']=='rosout']
        assert len(rows)==1 and rows[0]['source']=='motion_control'
        assert json.loads(rows[0]['detail_json'])['message']=='BACKUP_LIMIT'
    finally:
        if node is not None:node.destroy_node()
        rclpy.try_shutdown()
