"""RViz overlays from simulated odometry and mission estimates, in their own frames."""
import json
import math
import io
import time

import numpy as np
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from tb4_mission.frontier import GridMap
from tb4_mission.map_io import atomic_write, save_map


class SimulationDisplay:
    def __init__(self, node, output, stamp_now=None):
        self.stamp_now = stamp_now
        self.node = node
        self.output = output
        self.last_map = None
        self.last_snapshot = -math.inf
        self.lap_saved = False
        self.trail = []
        self.wall = {}
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(String, 'mission/state', self.state, qos)
        node.create_subscription(OccupancyGrid, 'map', self.map_received, qos)
        self.publisher = node.create_publisher(MarkerArray, 'tb4_sim/estimates', qos)

    def state(self, msg):
        self.wall = json.loads(msg.data).get('right_wall') or {}
        self.save_lap_map()

    def map_received(self, msg):
        if msg.header.frame_id.lstrip('/') != 'map':
            return
        q, origin = msg.info.origin.orientation, msg.info.origin.position
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
        data = np.frombuffer(msg.data, dtype=np.int8)
        self.last_map = GridMap(msg.info.width, msg.info.height, msg.info.resolution,
                                origin.x, origin.y, yaw, data)
        self.save_lap_map()
        if self.stamp_now:
            t = self.stamp_now()
            stamp = t.sec*1_000_000_000+t.nanosec
        else:
            stamp = time.time_ns()
        now = stamp*1e-9
        if now - self.last_snapshot >= 5:
            stream = io.BytesIO()
            np.savez_compressed(stream, cells=data.reshape(msg.info.height, msg.info.width),
                                origin=[origin.x, origin.y, yaw], resolution=msg.info.resolution)
            atomic_write(self.output/'slam_frames'/f'{stamp}.npz', stream.getvalue())
            self.last_snapshot = now

    def save_lap_map(self):
        if self.wall.get('loop_completed') and self.last_map is not None and not self.lap_saved:
            save_map(self.last_map, self.output, 'lap-map')
            self.lap_saved = True

    def update(self, odom):
        x, y = odom[:2]
        if not self.trail or math.hypot(self.trail[-1].x-x, self.trail[-1].y-y) >= .05:
            self.trail.append(Point(x=x, y=y, z=.03))
        if not self.publisher.get_subscription_count():
            return
        def marker(name, frame, kind, color, width):
            m = Marker()
            m.ns, m.type = name, kind
            m.header.frame_id = frame
            m.pose.orientation.w = m.color.a = 1.
            m.scale.x = m.scale.y = m.scale.z = width
            m.color.r, m.color.g, m.color.b = color
            m.frame_locked = True
            return m
        base = marker('robot', 'base_link', Marker.ARROW, (1., .8, .12), .1)
        base.scale.x = .38
        path = marker('driven path', 'odom', Marker.LINE_STRIP, (.25, .75, 1.), .035)
        path.points = self.trail.copy()
        corners = marker('convex lidar corners', 'map', Marker.SPHERE_LIST, (1., .45, .12), .12)
        corners.points = [Point(x=c['x'], y=c['y'], z=.08) for c in self.wall.get('detected_corners', [])
                          if c.get('box_candidate')]
        boxes = marker('estimated boxes', 'map', Marker.LINE_LIST, (.15, 1., .45), .065)
        for key in ('queued_boxes', 'box_inspections', 'deferred_boxes'):
            for box in self.wall.get(key, []):
                vertices = box['vertices']
                for a, b in zip(vertices, vertices[1:]+vertices[:1]):
                    boxes.points.extend(Point(x=x, y=y, z=.08) for x,y in (a,b))
        for layer in (path, corners, boxes):
            if not layer.points or (layer is path and len(path.points) < 2):
                layer.action = Marker.DELETE
        self.publisher.publish(MarkerArray(markers=[base, path, corners, boxes]))
