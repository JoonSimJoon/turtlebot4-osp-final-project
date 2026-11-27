"""Read-only recording of the navigation velocity pipeline and odometry."""
import csv
import math
from pathlib import Path
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry, Path as NavigationPath
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class VelocityLogger(Node):
    def __init__(self):
        super().__init__('velocity_logger')
        self.declare_parameter('output_dir', str(Path.home() / 'tb4_results'))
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
        self.subscribers = []
        for topic in ('cmd_vel_nav', 'cmd_vel_smoothed', 'cmd_vel'):
            self.subscribers.append(self.create_subscription(
                TwistStamped, topic, lambda msg, name=topic: self.record(msg, name),
                qos_profile_sensor_data))
        self.subscribers.append(self.create_subscription(
            Odometry, 'odom', lambda msg: self.record(msg, 'odom'), qos_profile_sensor_data))
        self.subscribers.append(self.create_subscription(
            NavigationPath, 'plan', self.record_path, qos_profile_sensor_data))
        self.create_timer(1.0, self.flush)
        self.flush()
        self.get_logger().info(f'Velocity trace: {directory / "velocity.csv"}')

    def record(self, message, topic):
        velocity = message.twist.twist if topic == 'odom' else message.twist
        stamp = message.header.stamp
        self.writer.writerow([time.time(), time.monotonic(), stamp.sec + stamp.nanosec * 1e-9,
                              topic, velocity.linear.x, velocity.angular.z])

    def destroy_node(self):
        self.stream.close()
        self.path_stream.close()
        return super().destroy_node()

    def record_path(self, message):
        positions = [p.pose.position for p in message.poses]
        length = sum(math.hypot(b.x-a.x, b.y-a.y) for a, b in zip(positions, positions[1:]))
        ends = ([positions[0].x, positions[0].y, positions[-1].x, positions[-1].y]
                if positions else ['', '', '', ''])
        self.path_writer.writerow([time.time(), message.header.frame_id, len(positions), length, *ends])

    def flush(self):
        self.stream.flush()
        self.path_stream.flush()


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
