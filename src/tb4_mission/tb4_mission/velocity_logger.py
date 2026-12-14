"""Read-only recording of navigation velocities, sensor timing and TF."""
import csv
import math
import json
import os
from pathlib import Path
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry, Path as NavigationPath
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Header
from rcl_interfaces.msg import Log
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


from .link_diagnostics import LinkRecorder


class VelocityLogger(Node):
    def __init__(self):
        super().__init__('velocity_logger')
        self.declare_parameter('simulation_clock', False)
        virtual = self.get_parameter('simulation_clock').value
        self._stamp = (lambda: self.get_clock().now().nanoseconds*1e-9) if virtual else time.time
        self._now = self._stamp if virtual else time.monotonic
        self.declare_parameter('output_dir', str(Path.home() / 'tb4_results'))
        for name, value in [('map_frame', 'map'), ('odom_frame', 'odom'), ('base_frame', 'base_link'),
                            ('scan_topic', 'scan')]:
            self.declare_parameter(name, value)
        self.frames = [self.get_parameter(k).value for k in ('map_frame', 'odom_frame', 'base_frame')]
        directory = Path(self.get_parameter('output_dir').value)
        directory.mkdir(parents=True, exist_ok=True)
        # One file per launch; no publishers and no motor commands.
        self.stream = (directory / 'velocity.csv').open('w', newline='')
        self.writer = csv.writer(self.stream)
        self.writer.writerow(['receive_unix_sec', 'receive_monotonic_sec', 'message_stamp_sec',
                              'topic', 'linear_m_s', 'angular_rad_s'])
        self.path_stream = (directory / 'paths.csv').open('w', newline='')
        self.path_writer = csv.writer(self.path_stream)
        self.path_writer.writerow(['receive_unix_sec', 'frame', 'poses', 'length_m',
                                   'start_x', 'start_y', 'end_x', 'end_y'])
        self.health_stream = (directory / 'sensor_tf.csv').open('w', newline='')
        self.health_writer = csv.writer(self.health_stream)
        self.health_writer.writerow(['receive_unix_sec', 'kind', 'frame', 'source_frame',
                                     'stamp_sec', 'age_sec', 'x', 'y', 'z',
                                     'roll_rad', 'pitch_rad', 'yaw_rad', 'received_count', 'status'])
        self.arrivals = (directory/'sensor_arrivals.csv').open('w', newline='')
        self.arrival_writer = csv.writer(self.arrivals)
        self.arrival_writer.writerow(['unix_sec', 'monotonic_sec', 'sensor', 'header_stamp_sec',
                                      'header_age_sec', 'rmw_source_ns', 'rmw_received_ns'])
        self.sensor_latest = {}
        self.sensor_receive_times = {}
        self.safety_stream = (directory / 'robot_safety.csv').open('w', newline='')
        self.safety_writer = csv.writer(self.safety_stream)
        self.safety_writer.writerow(['receive_unix_sec', 'kind', 'source', 'detail_json'])
        self.last_robot_state = {}
        self.sensor_counts = {}
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.subscribers = []
        self.subscribers.append(self.create_subscription(Log, 'rosout', self.record_rosout, 100))
        try:
            from irobot_create_msgs.msg import HazardDetectionVector, WheelStatus
            from rosidl_runtime_py.convert import message_to_ordereddict
            self.robot_message_dict = message_to_ordereddict
            for topic, kind in [('hazard_detection', HazardDetectionVector), ('wheel_status', WheelStatus)]:
                self.subscribers.append(self.create_subscription(
                    kind, topic, lambda msg, topic=topic: self.record_robot_state(msg, topic),
                    qos_profile_sensor_data))
        except ImportError:
            self.safety_writer.writerow([self._stamp(), 'unavailable', 'irobot_create_msgs',
                json.dumps({'reason': 'Install ros-jazzy-irobot-create-msgs for hazard and wheel telemetry'})])
            self.get_logger().warning('Create3 hazard/wheel telemetry unavailable: install ros-jazzy-irobot-create-msgs; ROS warnings will still be recorded')
        for topic in ('cmd_vel_nav', 'cmd_vel_smoothed', 'cmd_vel'):
            self.subscribers.append(self.create_subscription(
                TwistStamped, topic, lambda msg, name=topic: self.record(msg, name),
                qos_profile_sensor_data))
        self.subscribers.append(self.create_subscription(
            NavigationPath, 'plan', self.record_path, qos_profile_sensor_data))
        # Camera DDS timings here belong to the detector's lightweight header relay.
        self.sensor_subscriptions = {
            'odom': self.create_subscription(Odometry, 'odom',
                lambda msg, info: self.record(msg, 'odom', info), qos_profile_sensor_data),
            'scan': self.create_subscription(LaserScan, self.get_parameter('scan_topic').value,
                lambda msg, info: self.record_header(msg.header, 'scan', info), qos_profile_sensor_data),
            'image': self.create_subscription(Header, 'mission/camera_header',
                lambda header, info: self.record_header(header, 'image', info), qos_profile_sensor_data),
        }
        self.last_health_tick = self._now()
        self.link = None
        address = os.environ.get('ROBOT_IP')
        if address and not self.get_parameter('use_sim_time').value:
            try:
                self.link = LinkRecorder(directory, address)
            except ValueError:
                self.get_logger().warning('Skipping robot link probe: ROBOT_IP is not an IP address')
        self.create_timer(1.0, self.record_health)
        self.create_timer(1.0, self.flush)
        self.flush()
        self.get_logger().info(f'Velocity trace: {directory / "velocity.csv"}')
        self.get_logger().info(f'Sensor and TF trace (1 Hz): {directory / "sensor_tf.csv"}')

    def record(self, message, topic, info=None):
        velocity = message.twist.twist if topic == 'odom' else message.twist
        stamp = message.header.stamp
        self.writer.writerow([self._stamp(), self._now(), stamp.sec + stamp.nanosec * 1e-9,
                              topic, velocity.linear.x, velocity.angular.z])
        if topic == 'odom':
            self.record_header(message.header, 'odom', info)

    def destroy_node(self):
        if self.link is not None:
            self.link.close()
        self.arrivals.close()
        self.stream.close()
        self.path_stream.close()
        self.health_stream.close()
        self.safety_stream.close()
        return super().destroy_node()

    def record_rosout(self, message):
        # Preserve base/transport warnings, including BACKUP_LIMIT, without
        # recording this logger's own warnings recursively.
        if message.level >= Log.WARN and message.name != self.get_name():
            self.safety_writer.writerow([self._stamp(), 'rosout', message.name,
                json.dumps({'level': message.level, 'message': message.msg})])

    def record_robot_state(self, message, topic):
        now = self._now()
        signature = tuple((h.type, h.header.frame_id) for h in message.detections) if topic == 'hazard_detection' else None
        previous, stamp = self.last_robot_state.get(topic, (None, -math.inf))
        if signature == previous and now-stamp < 0.5:
            return
        self.last_robot_state[topic] = (signature, now)
        try:
            payload = json.dumps(self.robot_message_dict(message), allow_nan=False)
        except (ValueError, TypeError) as exc:
            payload = json.dumps({'error': str(exc)})
        self.safety_writer.writerow([self._stamp(), topic, topic, payload])

    def sensor_header(self, message, key):
        self.record_header(message.header, key)

    def record_header(self, header, key, info=None):
        received = self._now()
        stamp = header.stamp.sec + header.stamp.nanosec*1e-9
        ros_now = self.get_clock().now().nanoseconds*1e-9
        info = info or {}
        self.arrival_writer.writerow([self._stamp(), received, key, stamp, ros_now-stamp if stamp else '',
                                      info.get('source_timestamp') or '', info.get('received_timestamp') or ''])
        previous = self.sensor_receive_times.get(key)
        if previous is not None and received-previous >= .5:
            old_stamp = self.sensor_latest[key].stamp
            before = old_stamp.sec + old_stamp.nanosec*1e-9
            after = header.stamp.sec + header.stamp.nanosec*1e-9
            now = self.get_clock().now().nanoseconds*1e-9
            self.safety_writer.writerow([self._stamp(), 'sensor_receive_gap', key, json.dumps({
                'receive_gap_sec': round(received-previous, 3),
                'stamp_gap_sec': round(after-before, 3) if before and after else None,
                'age_on_return_sec': round(now-after, 3) if after else None,
                'receive_monotonic_sec': round(received, 3),
            })])
        self.sensor_receive_times[key] = received
        self.sensor_latest[key] = header
        self.sensor_counts[key] = self.sensor_counts.get(key, 0) + 1

    @staticmethod
    def angles(q):
        return (math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y)),
                math.asin(max(-1., min(1., 2*(q.w*q.y-q.z*q.x)))),
                math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))

    def record_health(self):
        now = self.get_clock().now().nanoseconds*1e-9
        for key in ('scan', 'image', 'odom'):
            header = self.sensor_latest.get(key)
            stamp = header.stamp.sec + header.stamp.nanosec*1e-9 if header else None
            self.health_writer.writerow([self._stamp(), key, header.frame_id if header else '', '',
                stamp, now-stamp if stamp is not None else '', '', '', '', '', '', '',
                self.sensor_counts.get(key, 0), 'received' if header else 'missing'])
        received = self._now()
        self.safety_writer.writerow([self._stamp(), 'receiver_health', self.get_name(), json.dumps({
            'monotonic_sec': received, 'logger_tick_gap_sec': round(received-self.last_health_tick, 3),
            'matched_publishers': {key: sub.get_publisher_count() for key, sub in self.sensor_subscriptions.items()},
        })])
        self.last_health_tick = received
        scan = self.sensor_latest.get('scan')
        pairs = [(self.frames[1], self.frames[2]), (self.frames[0], self.frames[2])]
        if scan:
            pairs += [(f, scan.frame_id) for f in self.frames]
        for target, source in pairs:
            try:
                transform = self.tf.lookup_transform(target, source, Time())
                stamp = transform.header.stamp.sec + transform.header.stamp.nanosec*1e-9
                p, q = transform.transform.translation, transform.transform.rotation
                self.health_writer.writerow([self._stamp(), 'tf', target, source, stamp,
                    now-stamp if stamp else 0., p.x, p.y, p.z, *self.angles(q), '', 'ok'])
            except TransformException as exc:
                self.health_writer.writerow([self._stamp(), 'tf', target, source, '', '',
                    '', '', '', '', '', '', '', str(exc)])

    def record_path(self, message):
        positions = [p.pose.position for p in message.poses]
        length = sum(math.hypot(b.x-a.x, b.y-a.y) for a, b in zip(positions, positions[1:]))
        ends = ([positions[0].x, positions[0].y, positions[-1].x, positions[-1].y]
                if positions else ['', '', '', ''])
        self.path_writer.writerow([self._stamp(), message.header.frame_id, len(positions), length, *ends])

    def flush(self):
        self.arrivals.flush()
        self.stream.flush()
        self.path_stream.flush()
        self.health_stream.flush()
        self.safety_stream.flush()


def main(args=None):
    rclpy.init(args=args)
    node = VelocityLogger()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
