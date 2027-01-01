"""For Nav2: what stands in the way, seen with the front camera's depth. Started by launch/nav.launch.py.
In:  /front_cam/depth, /front_cam/camera_info, /odom          Out: /obstacles (LaserScan, 5 Hz)
Everything from 10 cm to 1 m above the floor counts, so the floor itself and a ceiling don't. Each direction gives the nearest thing, or
"nothing as far as I see", which lets Nav2 forget what has moved away. Silent on the ramp: there the floor is not level, and Nav2 isn't driving."""
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from tf2_msgs.msg import TFMessage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_box import FRONT_CAM  # noqa: E402

BODY, LEVELS = 0.33, (0.0, 3.3)              # the robot's middle above its feet; the height of the two floors (m)
LOW, HIGH = 0.10, 1.0                        # heights that count (m). Lower, a tilt of 1.5 degrees would turn the floor 4 to 5 m ahead into an obstacle
FAR, STEP = 5.0, math.radians(1.5)           # how far it looks (m); one direction
ENOUGH = 4                                   # so many pixels must agree: a single wrong one is no obstacle
EVERY = 4                                    # only every 4th pixel, across and down


def turn_of(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def nearest(depth, lens, height, quat):
    """depth (h, w) in metres, lens (fx, fy, cx, cy), the body's height above the floor and its turn (x, y, z, w)
    -> the distance to the nearest thing for each direction from right to left; inf: nothing."""
    fx, fy, cx, cy = lens
    v, u = np.mgrid[0:depth.shape[0]:EVERY, 0:depth.shape[1]:EVERY]
    d = depth[::EVERY, ::EVERY]
    good = np.isfinite(d) & (d > 0.05) & (d < 2 * FAR)
    u, v, d = u[good], v[good], d[good]
    R, yaw = turn_of(quat), math.atan2(2 * (quat[3] * quat[2] + quat[0] * quat[1]), 1 - 2 * (quat[1]**2 + quat[2]**2))
    p = np.column_stack([(u - cx) / fx * d, (v - cy) / fy * d, d]) @ FRONT_CAM[0].T + FRONT_CAM[1]           # seen from the body
    p = p @ R.T                                                                                              # level, still turned as the building
    up = p[:, 2] + height
    x, y = math.cos(yaw) * p[:, 0] + math.sin(yaw) * p[:, 1] - FRONT_CAM[1][0], -math.sin(yaw) * p[:, 0] + math.cos(yaw) * p[:, 1]
    away, side = np.hypot(x, y), np.arctan2(y, x)
    half = math.atan(cx / fx)
    n = int(2 * half / STEP)
    k = np.floor((side + half) / STEP).astype(int)
    counts = (up > LOW) & (up < HIGH) & (away < FAR) & (k >= 0) & (k < n)
    k, away = k[counts], away[counts]
    out = np.full(n, np.inf, np.float32)
    order = np.lexsort((away, k))
    k, away = k[order], away[order]
    first = np.searchsorted(k, np.arange(n))
    enough = first + ENOUGH - 1 < len(k)
    enough[enough] = k[first[enough] + ENOUGH - 1] == np.arange(n)[enough]
    out[enough] = away[first[enough] + ENOUGH - 1]
    return out, half


class Eyes:
    def __init__(self):
        self.node = rclpy.create_node("see_obstacles")
        self.lens, self.places = None, deque(maxlen=60)
        self.out = self.node.create_publisher(LaserScan, "obstacles", 10)
        self.fixed = self.node.create_publisher(TFMessage, "/tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "base_footprint", "eyes"
        t.transform.translation.x, t.transform.rotation.w = float(FRONT_CAM[1][0]), 1.0
        self.fixed.publish(TFMessage(transforms=[t]))
        self.node.create_subscription(CameraInfo, "front_cam/camera_info", self.on_info, 5)
        self.node.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.node.create_subscription(Image, "front_cam/depth", self.on_depth, 2)

    def on_info(self, m):
        self.lens = m.k[0], m.k[4], m.k[2], m.k[5]

    def on_odom(self, m):
        o, s = m.pose.pose.orientation, m.header.stamp
        self.places.append((s.sec + s.nanosec * 1e-9, m.pose.pose.position.z, (o.x, o.y, o.z, o.w)))

    def on_depth(self, m):
        if self.lens is None or not self.places:
            return
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        _, z, quat = min(self.places, key=lambda p: abs(p[0] - t))
        floor = min(LEVELS, key=lambda f: abs(z - BODY - f))
        if abs(z - BODY - floor) > 0.15:
            return
        ranges, half = nearest(np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width), self.lens, z - floor, quat)
        s = LaserScan(angle_min=-half + STEP / 2, angle_max=-half + STEP * (len(ranges) - 0.5), angle_increment=STEP, range_min=0.05, range_max=FAR, ranges=ranges.tolist())
        s.header.stamp, s.header.frame_id = m.header.stamp, "eyes"
        self.out.publish(s)


if __name__ == "__main__":
    rclpy.init()
    eyes = Eyes()
    try:
        rclpy.spin(eyes.node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
