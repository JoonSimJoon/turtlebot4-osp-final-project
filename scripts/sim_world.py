"""Planar robot and range sensor for a saved Nav2 trinary world (ROS adapter below)."""
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from tb4_mission.map_io import load_map_yaml
from tb4_mission.frontier import GridMap
from sim_robot import BaseResponse, CAMERA_AGE, CAMERA_XYZ, LASER_PERIOD, LASER_XYZ, LASER_YAW, ODOM_AGE, PoseHistory


def camera_calibration(directory, width_px=320):
    """Scale the saved intrinsics to the requested synthetic image size."""
    paths = [directory/'camera.json'] if (directory/'camera.json').is_file() else sorted((directory/'marker_snapshots').glob('*.json'))
    for path in paths:
        try:
            data = json.loads(path.read_text())
            width, height = int(data['image_width']), int(data['image_height'])
            matrix = np.asarray(data['camera_k'], dtype=float).reshape(3, 3)
            distortion = [float(v) for v in data['camera_d']]
            model = data['camera_distortion_model']
            if (width < 2 or height < 2 or not np.isfinite(matrix).all() or not all(map(math.isfinite, distortion))
                    or min(matrix[0,0], matrix[1,1]) <= 0 or model not in ('', 'plumb_bob', 'rational_polynomial', 'equidistant')):
                continue
        except (ValueError, KeyError, TypeError, OSError):
            continue
        scaled_height = max(2, round(height*width_px/width))
        for row, scale in enumerate((width_px/width, scaled_height/height)):
            matrix[row] *= scale
            matrix[row,2] += (scale-1)*.5
        return width_px, scaled_height, matrix.ravel().tolist(), model, distortion
    height = round(width_px*.75)
    focal = .5*width_px/math.tan(math.radians(64./2))
    return width_px, height, [focal,0.,(width_px-1)/2,0.,focal,(height-1)/2,0.,0.,1.], 'plumb_bob', [0.]*5


class RecordedWorld:
    beams = 540
    range_min = .12
    range_max = 12.
    radius = .22

    def __init__(self, map_yaml, start, *, match_robot=False):
        grid = map_yaml if isinstance(map_yaml, GridMap) else load_map_yaml(map_yaml)
        self.cells = grid.data.reshape(grid.height, grid.width)
        self.resolution = grid.resolution
        self.origin = (grid.origin_x, grid.origin_y, grid.origin_yaw)
        if not all(map(math.isfinite, start)):
            raise ValueError('Invalid initial pose')
        self.start = tuple(start)
        self.odom = np.zeros(3)
        if not self.clear(*self.start[:2]):
            raise ValueError(f'Start {start} overlaps an obstacle, unknown space or the map edge; use --start X Y YAW')
        self.match_robot = match_robot
        if match_robot:
            self.beams, self.range_min = 720, .15
            self.angles = np.linspace(math.radians(-179.), math.pi, self.beams)
        else:
            self.angles = np.arange(self.beams)*math.tau/self.beams-math.pi
        self.radii = np.arange(0., self.range_max+self.resolution*.4, self.resolution*.4)
        self.radii[-1] = self.range_max
        self.contacts = 0

    def world_pose(self, odom=None):
        x, y, yaw = self.odom if odom is None else odom
        sx, sy, heading = self.start
        c, s = math.cos(heading), math.sin(heading)
        return sx+c*x-s*y, sy+s*x+c*y, heading+yaw

    def pixel_xy(self, x, y):
        ox, oy, yaw = self.origin
        c, s = math.cos(yaw), math.sin(yaw)
        return ((c*(x-ox)+s*(y-oy))/self.resolution, (-s*(x-ox)+c*(y-oy))/self.resolution)

    def clear(self, x, y):
        u, v = self.pixel_xy(x, y)
        radius = self.radius/self.resolution
        x0, x1 = math.floor(u-radius), math.floor(u+radius)
        y0, y1 = math.floor(v-radius), math.floor(v+radius)
        h, w = self.cells.shape
        if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
            return False
        yy, xx = np.nonzero(self.cells[y0:y1+1, x0:x1+1])
        dx = np.maximum(np.abs(xx+x0+.5-u)-.5, 0.)
        dy = np.maximum(np.abs(yy+y0+.5-v)-.5, 0.)
        return not np.any(dx*dx+dy*dy <= radius*radius)

    def move(self, linear, angular, dt):
        # Check the swept circular footprint even if scheduling is delayed.
        steps = max(1, math.ceil(abs(linear)*dt/(self.resolution*.4)))
        step = dt/steps
        for _ in range(steps):
            x, y, heading = self.world_pose()
            angle = angular*step
            travel = linear*step*np.sinc(angle/(2*math.pi))
            dx = travel*math.cos(heading+angle/2)
            dy = travel*math.sin(heading+angle/2)
            if linear and not self.clear(x+dx, y+dy):
                self.contacts += 1
                linear = travel = 0.
            self.odom[:2] += travel*np.array([math.cos(self.odom[2]+angle/2), math.sin(self.odom[2]+angle/2)])
            self.odom[2] = math.remainder(self.odom[2]+angle, math.tau)
        return linear, angular

    def ranges(self, sweep_start=None):
        x, y, heading = self.world_pose()
        if self.match_robot:
            if sweep_start is not None:
                x0, y0, h0 = self.world_pose(sweep_start)
                x, y = np.linspace(x0, x, self.beams), np.linspace(y0, y, self.beams)
                heading = np.linspace(h0, h0+math.remainder(heading-h0, math.tau), self.beams)
            x, y = x+LASER_XYZ[0]*np.cos(heading), y+LASER_XYZ[0]*np.sin(heading)
            heading = heading+LASER_YAW
        u, v = self.pixel_xy(x, y)
        angles = self.angles+heading-self.origin[2]
        distances = self.radii/self.resolution
        cols = np.floor(np.asarray(u).reshape(-1,1)+np.cos(angles[:, None])*distances).astype(np.int32)
        rows = np.floor(np.asarray(v).reshape(-1,1)+np.sin(angles[:, None])*distances).astype(np.int32)
        h, w = self.cells.shape
        inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        samples = self.cells[rows.clip(0,h-1), cols.clip(0,w-1)]
        stop = (samples != 0) | ~inside
        i = stop.argmax(axis=1)
        beams = np.arange(self.beams)
        hit = inside[beams,i] & (samples[beams,i] == 100) & (self.radii[i] >= self.range_min)
        # Unknown terminates the ray without manufacturing a wall or clearing beyond it.
        return np.where(stop.any(axis=1), np.where(hit, self.radii[i], np.nan), np.inf)


def main():
    import argparse
    import rclpy
    from geometry_msgs.msg import TransformStamped, TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image as RosImage, LaserScan
    from std_srvs.srv import Trigger
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
    from sim_display import SimulationDisplay

    parser = argparse.ArgumentParser()
    parser.add_argument('--stop-at', type=float)
    parser.add_argument('--match-robot', action='store_true')
    parser.add_argument('--markers', type=Path)
    parser.add_argument('map')
    parser.add_argument('output')
    parser.add_argument('start', type=float, nargs=3)
    args = parser.parse_args()
    world = RecordedWorld(args.map, args.start, match_robot=args.match_robot)
    rclpy.init(args=[])
    node = Node('saved_map_simulator')
    display = SimulationDisplay(node, Path(args.output))
    tf = TransformBroadcaster(node)
    static = StaticTransformBroadcaster(node)

    def transform(parent, child, xyz, quat, stamp):
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id, t.header.stamp = parent, child, stamp
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
        q = t.transform.rotation
        q.x, q.y, q.z, q.w = quat
        return t

    stamp = node.get_clock().now().to_msg()
    laser_xyz = LASER_XYZ if args.match_robot else (0.,0.,.19)
    laser_yaw = LASER_YAW if args.match_robot else 0.
    camera_xyz = CAMERA_XYZ if args.match_robot else (.08,0.,.24)
    static.sendTransform([transform('base_link','sim_laser',laser_xyz,
                                    (0.,0.,math.sin(laser_yaw/2),math.cos(laser_yaw/2)),stamp),
                          transform('base_link','sim_camera_optical',camera_xyz,(-.5,.5,-.5,.5),stamp)])
    odom_pub = node.create_publisher(Odometry, 'odom', 10)
    scan_pub = node.create_publisher(LaserScan, 'scan', 10)
    if args.match_robot:
        from sim_camera import camera_jpeg
        image_pub = node.create_publisher(CompressedImage, 'sim_camera/image/compressed', qos_profile_sensor_data)
    else:
        image_pub = node.create_publisher(RosImage, 'sim_camera/image', qos_profile_sensor_data)
    info_pub = node.create_publisher(CameraInfo, 'sim_camera/info', qos_profile_sensor_data)
    command = (0., 0.)
    received = -math.inf
    previous = time.monotonic()
    response = BaseResponse()
    history = PoseHistory()
    history.add(node.get_clock().now().nanoseconds*1e-9, world.odom, 0., 0.)

    def on_command(msg):
        nonlocal command, received
        v, w = msg.twist.linear.x, msg.twist.angular.z
        if math.isfinite(v) and math.isfinite(w):
            command, received = (float(np.clip(v,-.5,.5)), float(np.clip(w,-1.9,1.9))), time.monotonic()
            if args.match_robot:
                response.command(received, *command)

    node.create_subscription(TwistStamped, '/tb4_sim/base_command', on_command, 10)
    def drive():
        nonlocal previous
        now = time.monotonic()
        dt = min(now-previous, .1)
        if args.match_robot:
            v, w = response.step(now, dt)
        else:
            v, w = command if now-received < .4 else (0., 0.)
        v, w = world.move(v, w, dt)
        previous = now
        stamp = node.get_clock().now()
        history.add(stamp.nanoseconds*1e-9, world.odom, v, w)
        if not args.match_robot:
            send_odom(stamp.to_msg(), *world.odom, v, w)

    def send_odom(stamp, x, y, yaw, v, w):
        t = transform('odom','base_link',(x,y,0.),(0.,0.,math.sin(yaw/2),math.cos(yaw/2)),stamp)
        tf.sendTransform(t)
        msg = Odometry()
        msg.header, msg.child_frame_id = t.header, 'base_link'
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation = t.transform.rotation
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = v, w
        odom_pub.publish(msg)

    def acquired(age):
        sample = history.at(node.get_clock().now().nanoseconds*1e-9-age)
        stamp = rclpy.time.Time(nanoseconds=round(sample[0]*1e9)).to_msg()
        return stamp, sample[1:]

    def delayed_odom():
        stamp, sample = acquired(ODOM_AGE)
        send_odom(stamp, *sample)

    info = CameraInfo()
    info.header.frame_id = 'sim_camera_optical'
    directory = Path(args.map).parent
    tags = args.markers or directory/'markers.json'
    width = 1280 if args.match_robot else (640 if tags.is_file() else 320)
    info.width, info.height, info.k, info.distortion_model, info.d = camera_calibration(directory, width)
    camera = None
    if tags.is_file():
        from sim_camera import MarkerCamera
        camera = MarkerCamera(world, json.loads(tags.read_text()), info.width, info.height, info.k, mount=camera_xyz)
        info.distortion_model, info.d = 'plumb_bob', [0.]*5  # Renderer produces rectified pixels.
    info.r = [1.,0.,0.,0.,1.,0.,0.,0.,1.]
    info.p = np.column_stack((np.reshape(info.k,(3,3)),np.zeros(3))).ravel().tolist()
    background = np.full((info.height, info.width), 160, np.uint8)
    if args.match_robot:
        image = CompressedImage(format='bgr8; jpeg compressed bgr8')
        image.data = camera_jpeg(background)
    else:
        image = RosImage(encoding='mono8', width=info.width, height=info.height, step=info.width)
        image.data = background.tobytes()
    scan_period = LASER_PERIOD if args.match_robot else .1

    def scan():
        stamp = node.get_clock().now().to_msg()
        msg = LaserScan()
        msg.header.frame_id, msg.header.stamp = 'sim_laser', stamp
        msg.angle_min, msg.angle_max = float(world.angles[0]), float(world.angles[-1])
        msg.angle_increment, msg.scan_time = float(world.angles[1]-world.angles[0]), scan_period
        msg.time_increment = scan_period/(world.beams-1) if args.match_robot else 0.
        msg.range_min, msg.range_max = world.range_min, world.range_max
        start_pose = history.at(node.get_clock().now().nanoseconds*1e-9-scan_period)[1:4] if args.match_robot else None
        msg.ranges = world.ranges(start_pose).astype(np.float32).tolist()
        scan_pub.publish(msg)

    def capture_image():
        stamp, sample = acquired(CAMERA_AGE) if args.match_robot else (node.get_clock().now().to_msg(), world.odom)
        info.header.stamp = stamp
        image.header = info.header
        info_pub.publish(info)
        if camera is not None:
            pixels = camera.image(world.world_pose(sample[:3]))
            image.data = camera_jpeg(pixels) if args.match_robot else pixels.tobytes()
        image_pub.publish(image)

    trace = (Path(args.output)/'sim_ground_truth.csv').open('w', newline='', buffering=1)
    writer = csv.writer(trace)
    writer.writerow(('unix_sec','world_x','world_y','world_yaw','blocked_steps'))
    node.create_timer(.01 if args.match_robot else 1./30, drive)
    if args.match_robot:
        node.create_timer(.05, delayed_odom)
    node.create_timer(scan_period, scan)
    node.create_timer(1/22.8 if args.match_robot else .1, capture_image)
    node.create_timer(.25, lambda: display.update(world.odom))
    node.create_timer(.5, lambda: writer.writerow((time.time(), *world.world_pose(), world.contacts)))
    if args.stop_at is not None:
        client = node.create_client(Trigger, 'mission/stop')
        def request_stop():
            if time.monotonic() >= args.stop_at and client.service_is_ready():
                client.call_async(Trigger.Request())
                stop_timer.cancel()
                node.get_logger().info('Simulation duration reached; requested mission stop and map export.')
        stop_timer = node.create_timer(.25, request_stop)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        trace.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
