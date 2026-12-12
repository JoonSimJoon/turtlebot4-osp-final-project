"""Planar robot and range sensor for a saved Nav2 trinary world (ROS adapter below)."""
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from tb4_mission.map_io import load_map_yaml
from tb4_mission.frontier import GridMap


def camera_calibration(directory, width_px=320):
    """Scale only the saved intrinsics to a small synthetic image."""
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
    focal = 160./math.tan(math.radians(64./2))
    return 320, 240, [focal,0.,159.5,0.,focal,119.5,0.,0.,1.], 'plumb_bob', [0.]*5


class RecordedWorld:
    beams = 540
    range_min = .12
    range_max = 12.
    radius = .22

    def __init__(self, map_yaml, start):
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
        self.angles = np.arange(self.beams)*math.tau/self.beams-math.pi
        self.radii = np.arange(0., self.range_max+self.resolution*.4, self.resolution*.4)
        self.radii[-1] = self.range_max
        self.contacts = 0

    def world_pose(self):
        x, y, yaw = self.odom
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

    def ranges(self):
        x, y, heading = self.world_pose()
        u, v = self.pixel_xy(x, y)
        angles = self.angles+heading-self.origin[2]
        distances = self.radii/self.resolution
        cols = np.floor(u+np.cos(angles[:, None])*distances).astype(np.int32)
        rows = np.floor(v+np.sin(angles[:, None])*distances).astype(np.int32)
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
    from sensor_msgs.msg import CameraInfo, Image as RosImage, LaserScan
    from std_srvs.srv import Trigger
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
    from sim_display import SimulationDisplay

    parser = argparse.ArgumentParser()
    parser.add_argument('--path-only', action='store_true')
    parser.add_argument('--stop-at', type=float)
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--sim-duration', type=float)
    parser.add_argument('map')
    parser.add_argument('output')
    parser.add_argument('start', type=float, nargs=3)
    args = parser.parse_args()
    world = RecordedWorld(args.map, args.start)
    rclpy.init(args=[])
    node = Node('saved_map_simulator')
    step = None
    if args.fast or args.speed != 1.:
        from rosgraph_msgs.msg import Clock
        from std_msgs.msg import Float64
        from sim_clock import CommandRamp, StepClock
        step = StepClock(None if args.fast else args.speed, time.monotonic())
        ramp = CommandRamp()
        ramp_pub = node.create_publisher(TwistStamped, '/tb4_sim/smoothed', 1)

        def accept_command(msg):
            ramp.command(msg.twist.linear.x, msg.twist.angular.z, step.tick/step.hz)

        node.create_subscription(TwistStamped, 'cmd_vel_nav', accept_command, 1)
        clock_pub = node.create_publisher(Clock, '/clock', 1)
        node.create_subscription(Float64, '/tb4_sim/control_tick',
                                 lambda msg: step.acknowledge(msg.data, time.monotonic()), 1)
        timeline = (Path(args.output)/'clock.csv').open('w', newline='', buffering=1)
        clock_writer = csv.writer(timeline)
        clock_writer.writerow(('wall_unix_sec','sim_sec'))

    def stamp_now():
        return rclpy.time.Time(nanoseconds=step.ns).to_msg() if step else node.get_clock().now().to_msg()

    def motion_time():
        return step.tick/step.hz if step else time.monotonic()

    display = SimulationDisplay(node, Path(args.output), stamp_now if step else None)
    tf = TransformBroadcaster(node)
    static = StaticTransformBroadcaster(node)

    def transform(parent, child, xyz, quat, stamp):
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id, t.header.stamp = parent, child, stamp
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
        q = t.transform.rotation
        q.x, q.y, q.z, q.w = quat
        return t

    stamp = stamp_now()
    static.sendTransform([transform('base_link','sim_laser',(0.,0.,.19),(0.,0.,0.,1.),stamp),
                          transform('base_link','sim_camera_optical',(.08,0.,.24),(-.5,.5,-.5,.5),stamp)])
    odom_pub = node.create_publisher(Odometry, 'odom', 10)
    scan_pub = node.create_publisher(LaserScan, 'scan', 10)
    if not args.path_only:
        image_pub = node.create_publisher(RosImage, 'sim_camera/image', qos_profile_sensor_data)
    info_pub = node.create_publisher(CameraInfo, 'sim_camera/info', qos_profile_sensor_data)
    command = (0., 0.)
    received = -math.inf
    previous = motion_time()

    def on_command(msg):
        nonlocal command, received
        v, w = msg.twist.linear.x, msg.twist.angular.z
        if math.isfinite(v) and math.isfinite(w):
            command, received = (float(np.clip(v,-.5,.5)), float(np.clip(w,-1.9,1.9))), motion_time()

    node.create_subscription(TwistStamped, '/tb4_sim/base_command', on_command, 10)
    def drive():
        nonlocal previous
        now = motion_time()
        v, w = command if now-received < .4 else (0., 0.)
        v, w = world.move(v, w, min(now-previous, .1))
        previous = now
        x, y, yaw = world.odom
        stamp = stamp_now()
        t = transform('odom','base_link',(x,y,0.),(0.,0.,math.sin(yaw/2),math.cos(yaw/2)),stamp)
        tf.sendTransform(t)
        msg = Odometry()
        msg.header, msg.child_frame_id = t.header, 'base_link'
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation = t.transform.rotation
        msg.twist.twist.linear.x, msg.twist.twist.angular.z = v, w
        odom_pub.publish(msg)

    info = CameraInfo()
    info.header.frame_id = 'sim_camera_optical'
    directory = Path(args.map).parent
    tags = directory/'markers.json'
    info.width, info.height, info.k, info.distortion_model, info.d = camera_calibration(directory, 640 if tags.is_file() else 320)
    camera = None
    if tags.is_file():
        if not args.path_only:
            from sim_camera import MarkerCamera
            camera = MarkerCamera(world, json.loads(tags.read_text()), info.width, info.height, info.k)
        info.distortion_model, info.d = 'plumb_bob', [0.]*5  # Renderer produces rectified pixels.
    info.r = [1.,0.,0.,0.,1.,0.,0.,0.,1.]
    info.p = np.column_stack((np.reshape(info.k,(3,3)),np.zeros(3))).ravel().tolist()
    if not args.path_only:
        image = RosImage()
        image.encoding, image.width, image.height, image.step = 'mono8', info.width, info.height, info.width
        image.data = bytes([160])*(image.step*image.height)
    else:
        # Offline scoring only. Never publish world coordinates to the mission.
        samples = (Path(args.output)/'sim_view_samples.csv').open('w', newline='', buffering=1)
        views = csv.writer(samples)
        views.writerow(('unix_sec','world_x','world_y','world_yaw'))
    def sense():
        stamp = stamp_now()
        msg = LaserScan()
        msg.header.frame_id, msg.header.stamp = 'sim_laser', stamp
        msg.angle_min, msg.angle_max = float(world.angles[0]), float(world.angles[-1])
        msg.angle_increment, msg.scan_time = math.tau/world.beams, .1
        msg.range_min, msg.range_max = world.range_min, world.range_max
        msg.ranges = world.ranges().astype(np.float32).tolist()
        scan_pub.publish(msg)
        info.header.stamp = stamp
        info_pub.publish(info)
        if args.path_only:
            views.writerow((stamp.sec+stamp.nanosec*1e-9, *world.world_pose()))
            return
        image.header = info.header
        if camera is not None:
            image.data = camera.image().tobytes()
        image_pub.publish(image)

    trace = (Path(args.output)/'sim_ground_truth.csv').open('w', newline='', buffering=1)
    writer = csv.writer(trace)
    writer.writerow(('unix_sec','world_x','world_y','world_yaw','blocked_steps'))
    def record_truth():
        writer.writerow((step.ns*1e-9 if step else time.time(), *world.world_pose(), world.contacts))

    if step:
        def tick():
            if not step.advance(time.monotonic(), navigating=display.wall.get('loop_completed')):
                return
            clock_pub.publish(Clock(clock=stamp_now()))
            clock_writer.writerow((time.time(), step.ns*1e-9))
            drive()
            cmd = TwistStamped()
            cmd.header.stamp, cmd.header.frame_id = stamp_now(), 'base_link'
            cmd.twist.linear.x, cmd.twist.angular.z = ramp.advance(step.tick)
            ramp_pub.publish(cmd)
            if step.tick % 3 == 0:
                sense()
            if step.tick % 8 == 0:
                display.update(world.odom)
            if step.tick % 15 == 0:
                record_truth()

        # This node is the sole time source and never subscribes to its own clock.
        node.create_timer(.001 if args.fast else max(.001, min(.005, 1/(step.hz*args.speed)/2)), tick)
    else:
        node.create_timer(1./30, drive)
        node.create_timer(.1, sense)
        node.create_timer(.25, lambda: display.update(world.odom))
        node.create_timer(.5, record_truth)
    if args.stop_at is not None or args.sim_duration is not None:
        client = node.create_client(Trigger, 'mission/stop')
        def request_stop():
            reached = (motion_time() >= args.sim_duration if step else time.monotonic() >= args.stop_at)
            if reached and step and not (Path(args.output)/'stop-requested').exists():
                (Path(args.output)/'stop-requested').touch()
            if reached and client.service_is_ready():
                client.call_async(Trigger.Request())
                stop_timer.cancel()
                node.get_logger().info('Simulation duration reached; requested mission stop and map export.')
        stop_timer = node.create_timer(.01 if step else .25, request_stop)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if args.path_only:
            samples.close()
        if step:
            timeline.close()
        trace.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
