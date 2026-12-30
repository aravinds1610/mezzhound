"""Pass/fail test of the lidar, while ./run.sh --lidar is running:  /usr/bin/python3 scripts/check_lidar.py
Drives the robot in a curve near home and puts every measured point in its place in the building. Points must land on the floor and on
the hall's walls. A wrong mounting shows up as a shift, a wrong time stamp as a blur."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from cloud import place, unpack  # noqa: E402

hall = yaml.safe_load((ROOT / "config/layout.yaml").read_text())["hall"]
WALLS = {"east wall": (0, hall["x"][1] + 0.2), "south wall": (1, hall["y"][0] - 0.2), "north wall": (1, hall["y"][1] + 0.2)}  # above 3.1 m the walls are 20 cm thinner
SECONDS = 9.0
rclpy.init()
node = rclpy.create_node("check_lidar")
pub = node.create_publisher(Twist, "cmd_vel", 10)
poses, clouds, mount = [], [], []


def on_odom(m):
    p, o, s = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
    poses.append((s.sec + s.nanosec * 1e-9, p.x, p.y, p.z, o.x, o.y, o.z, o.w))


node.create_subscription(Odometry, "odom", on_odom, 200)
node.create_subscription(PointCloud2, "points", clouds.append, 10)          # reliable: "best effort" loses a third of these big messages
node.create_subscription(TFMessage, "tf_static", lambda m: mount.extend((t.transform.translation.x, t.transform.translation.y, t.transform.translation.z)
                         for t in m.transforms if t.child_frame_id == "lidar"), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))


def spin_until(done, limit, twist=(0.0, 0.0)):
    end, last = time.time() + limit, 0
    while not done() and time.time() < end:
        if time.time() - last > 0.1:
            m, last = Twist(), time.time()
            m.linear.x, m.angular.z = twist
            pub.publish(m)
        rclpy.spin_once(node, timeout_sec=0.02)
    return done()


ok = True


def test(name, good, detail=""):
    global ok
    ok &= bool(good)
    print("PASS" if good else "FAIL", name, detail, flush=True)


if not spin_until(lambda: poses and clouds and mount, 60):
    sys.exit(f"FAIL after 60 s: {len(poses)} odom, {len(clouds)} clouds, {len(mount)} mountings. Is ./run.sh --lidar running?")
spin_until(lambda: False, 1)
clouds.clear()
begin, wall = poses[-1][0], time.time()
spin_until(lambda: poses[-1][0] - begin > SECONDS, 90, (0.4, 0.5))
span, wall = poses[-1][0] - begin, time.time() - wall
spin_until(lambda: False, 0.5)
P = np.array(sorted(poses))
parts = [unpack(c) for c in clouds]
test("clouds arrive", len(clouds) > 0.8 * 10 * span and parts, f"{len(clouds) / span:.1f} per second of robot time, {np.mean([len(t) for _, t in parts] or [0]):.0f} points each")
print(f"     simulator speed {span / wall:.2f} x real time")
if not parts:
    sys.exit(1)
moving = P[P[:, 0] > begin]
yaw = np.unwrap(np.arctan2(2 * (moving[:, 7] * moving[:, 6] + moving[:, 4] * moving[:, 5]), 1 - 2 * (moving[:, 5]**2 + moving[:, 6]**2)))
test("the robot turned meanwhile", abs(yaw[-1] - yaw[0]) > 1.5, f"{math.degrees(yaw[-1] - yaw[0]):.0f} degrees")
xyz, t = np.vstack([a for a, _ in parts]), np.concatenate([b for _, b in parts])
inside = (t > begin + 1.5) & (t < P[-1, 0])
xyz, t = xyz[inside], t[inside]


def errors(**kw):
    q = place(xyz, t, P, mount, **kw)
    out = {"floor": q[(np.abs(q[:, 2]) < 0.15) & (np.hypot(q[:, 0] - P[-1, 1], q[:, 1] - P[-1, 2]) < 4)][:, 2]}
    high = q[(q[:, 2] > 3.8) & (q[:, 2] < 6)]              # above the racks and the upper floor's edge
    for name, (axis, at) in WALLS.items():
        d = high[:, axis] - at
        out[name] = d[np.abs(d) < 0.6]
    return out


for name, d in errors().items():
    middle, spread = (np.median(d), np.percentile(np.abs(d - np.median(d)), 80)) if len(d) else (9, 9)
    test(f"{name}: points lie on it", len(d) > 1000 and abs(middle) < 0.04 and spread < 0.07, f"{len(d)} points, {middle * 100:+.1f} cm off, 80% within {spread * 100:.1f} cm")
sys.exit(0 if ok else 1)
