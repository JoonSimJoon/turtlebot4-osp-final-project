"""Publish Jazzy Karto's cell-center grid in the ROS cell-corner convention."""
import math


def set_corner_origin(info):
    # Karto rounds (world - offset) / resolution to the nearest integer.
    # Coordinates at its offset therefore identify the center of cell (0, 0).
    q = info.origin.orientation
    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
    half = info.resolution/2
    info.origin.position.x -= half*(math.cos(yaw)-math.sin(yaw))
    info.origin.position.y -= half*(math.sin(yaw)+math.cos(yaw))


def main(args=None):
    import rclpy
    from nav_msgs.msg import MapMetaData, OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile

    rclpy.init(args=args)
    node = Node('karto_grid')
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    maps = node.create_publisher(OccupancyGrid, 'map', qos)
    metadata = node.create_publisher(MapMetaData, 'map_metadata', qos)

    def publish(grid):
        set_corner_origin(grid.info)
        maps.publish(grid)
        metadata.publish(grid.info)

    node.create_subscription(OccupancyGrid, 'karto_map', publish, qos)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
