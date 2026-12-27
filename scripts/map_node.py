"""Publishes /map (0 = free, 100 = occupied) from worlds/obstacles.yaml. Nav2 plans around what is marked here."""
from pathlib import Path

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile

RES, X0, Y0, X1, Y1 = 0.05, -4.0, -5.0, 10.0, 5.0  # cell size and mapped area (m)

grid = np.zeros((round((Y1 - Y0) / RES), round((X1 - X0) / RES)), np.int8)
obstacles = Path(__file__).resolve().parent.parent / "worlds/obstacles.yaml"
for x0, y0, x1, y1 in yaml.safe_load(obstacles.read_text()).values():
    lo = lambda v, o: int(np.floor((v - o) / RES + 1e-6))
    hi = lambda v, o: int(np.ceil((v - o) / RES - 1e-6))
    grid[lo(y0, Y0):hi(y1, Y0), lo(x0, X0):hi(x1, X0)] = 100

rclpy.init()
node = rclpy.create_node("map_node")
# "transient local": anyone who connects later still gets the last map
pub = node.create_publisher(OccupancyGrid, "map", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
msg = OccupancyGrid()
msg.header.frame_id = "map"
msg.info.resolution = RES
msg.info.height, msg.info.width = grid.shape
msg.info.origin.position.x, msg.info.origin.position.y = X0, Y0
msg.info.origin.orientation.w = 1.0
msg.data = grid.flatten().tolist()
pub.publish(msg)
try:
    rclpy.spin(node)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
