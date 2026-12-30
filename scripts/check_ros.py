"""Pass/fail test over ROS 2, while run_sim.py is running:  python3 scripts/check_ros.py
Stand 3 s, walk forward 4 s, turn left in a curve 4 s, stop 3 s (sim time). It never turns on the spot: the robot can fall then. Saves a camera image to runs/front_cam.png."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image

rclpy.init()
node = rclpy.create_node("check_ros")
pub = node.create_publisher(Twist, "cmd_vel", 10)
poses, images = [], []


def on_odom(m):
    p, o, s = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
    yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y**2 + o.z**2))
    upright = 1 - 2 * (o.x**2 + o.y**2)
    poses.append((s.sec + s.nanosec * 1e-9, p.x, p.y, p.z, yaw, upright))


node.create_subscription(Odometry, "odom", on_odom, 50)
node.create_subscription(Image, "front_cam/image_raw", images.append, 10)


def phase(sim_seconds, vx=0.0, wz=0.0):
    """Send one command for some sim time; return the poses received."""
    start, wall = len(poses), time.time()
    msg = Twist()
    msg.linear.x, msg.angular.z = vx, wz
    while len(poses) <= start or poses[-1][0] - poses[start][0] < sim_seconds:
        if time.time() - wall > 40:
            print("FAIL no or too little /odom within 40 s: is the simulator running?")
            sys.exit(1)
        pub.publish(msg)
        end = time.time() + 0.05
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
    return np.array(poses[start:])


wall = time.time()
stand = phase(3)
first_view = images[-1] if images else None  # before moving: looks north from home
walk, turn, stop = phase(4, vx=0.5), phase(4, vx=0.3, wz=0.5), phase(3)
wall = time.time() - wall
everything = np.array(poses)
ok = True


def test(name, good, detail):
    global ok
    ok &= bool(good)
    print("PASS" if good else "FAIL", name, detail)


test("stays upright", everything[:, 5].min() > 0.9 and everything[:, 3].min() > 0.2,
     f"lowest body height {everything[:, 3].min():.2f} m, max tilt {math.degrees(math.acos(min(1, everything[:, 5].min()))):.1f} deg")
d = np.linalg.norm(walk[-1, 1:3] - walk[0, 1:3])
test("walks forward (4 s at 0.5 m/s = 2.0 m)", 1.4 < d < 2.4, f"{d:.2f} m")
a = np.unwrap(turn[:, 4])
test("turns left in a curve (4 s at 0.5 rad/s = 115 deg)", 75 < math.degrees(a[-1] - a[0]) < 140, f"{math.degrees(a[-1] - a[0]):.0f} deg")
last = stop[stop[:, 0] > stop[-1, 0] - 1]
test("stands still after stopping", np.linalg.norm(last[-1, 1:3] - last[0, 1:3]) < 0.05,
     f"moved {np.linalg.norm(last[-1, 1:3] - last[0, 1:3]) * 100:.1f} cm in the last second")
test("camera images arrive", images, f"{len(images)} images")
if first_view:
    from PIL import Image as Picture
    m = first_view
    out = Path(__file__).resolve().parent.parent / "runs/front_cam.png"
    Picture.fromarray(np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)).save(out)
    print("saved", out)
print(f"speed: {(everything[-1, 0] - everything[0, 0]) / wall:.2f}x real time")
sys.exit(0 if ok else 1)
