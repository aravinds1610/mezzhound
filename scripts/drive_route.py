"""Drive the robot along a route of config/routes.yaml, turning in curves, while run_sim.py is running:
  /usr/bin/python3 scripts/drive_route.py short [--speed 0.6]
  /usr/bin/python3 scripts/drive_route.py short --check      only check the route's distance to everything solid (maps/truth.npz)
The same way of driving as climb_test.py: it follows the line between two points and aims 0.6 m ahead. Exit code 0 only if it arrives."""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
ROOM = 0.45                                   # the lines must stay this far from anything solid (m); the robot is 0.20 m to each side
AHEAD, TURN, NEXT = 0.6, 0.5, 0.15            # aim this far ahead (m); fastest turn (rad/s); go on to the next line this far before the end (m)

ap = argparse.ArgumentParser()
ap.add_argument("route")
ap.add_argument("--speed", type=float, default=0.6)
ap.add_argument("--check", action="store_true")
args = ap.parse_args()
route = yaml.safe_load((ROOT / "config/routes.yaml").read_text())[args.route]
home = yaml.safe_load((ROOT / "config/layout.yaml").read_text())["ground"]["places"]["home"][:2]


def check():
    from scipy import ndimage
    t = np.load(ROOT / "maps/truth.npz")
    x0, y0, res = float(t["x0"]), float(t["y0"]), float(t["res"])
    room = [ndimage.distance_transform_edt(s != 100) * res for s in t["state"]]      # distance to something solid, per layer
    near_ramp = ndimage.distance_transform_edt(np.isnan(t["height"][1])) * res < 0.5
    ok, last = True, [*home, 0.0]
    for x, y, z in route:
        n = max(2, round(math.hypot(x - last[0], y - last[1]) / 0.05))
        worst = (9.0, 0, 0)
        for s in np.linspace(0, 1, n):
            px, py = last[0] + s * (x - last[0]), last[1] + s * (y - last[1])
            j, i = int((py - y0) / res), int((px - x0) / res)
            low, high = min(last[2], z) - 0.1, max(last[2], z) + 0.1                  # which floors this line can be on
            here = [room[k][j, i] for k in range(3) if low <= t["height"][k][j, i] <= high]
            if not here:
                print(f"FAIL no floor at x {px:.2f}, y {py:.2f}")
                return False
            # on a line up or down the ramp, and just before it, its railings count; for the ground floor the ramp itself is solid
            k = 1 if abs(z - last[2]) > 0.1 and near_ramp[j, i] else None
            worst = min(worst, (room[1][j, i] if k else max(here), px, py))
        good = worst[0] >= ROOM
        ok &= good
        print("PASS" if good else "FAIL", f"to ({x:.2f}, {y:.2f}, {z:.2f}): {worst[0]:.2f} m of room at x {worst[1]:.2f}, y {worst[2]:.2f}")
        last = [x, y, z]
    return ok


if args.check:
    sys.exit(0 if check() else 1)

import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402

rclpy.init()
node = rclpy.create_node("drive_route")
pub, pose = node.create_publisher(Twist, "cmd_vel", 10), {}


def on_odom(m):
    p, o, s = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
    pose.update(t=s.sec + s.nanosec * 1e-9, x=p.x, y=p.y, z=p.z, up=1 - 2 * (o.x**2 + o.y**2),
                yaw=math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y**2 + o.z**2)))


node.create_subscription(Odometry, "odom", on_odom, 10)


def drive(vx, wz):
    m = Twist()
    m.linear.x, m.angular.z = float(vx), float(wz)
    pub.publish(m)
    rclpy.spin_once(node, timeout_sec=0.1)


def stop(text):
    for _ in range(5):
        drive(0, 0)
    print(text, flush=True)
    sys.exit(0 if text.startswith("PASS") else 1)


wrap = lambda a: math.atan2(math.sin(a), math.cos(a))
clip = lambda v, a: max(-a, min(a, v))
wall = time.time()
while not pose:
    drive(0, 0)
    if time.time() - wall > 30:
        stop("FAIL no /odom: is the simulator running?")
begin, (x0, y0), widest_ever = pose["t"], (pose["x"], pose["y"]), 0.0
try:
    for number, (x, y, floor) in enumerate(route, 1):
        length, t0, widest, heard = math.hypot(x - x0, y - y0), pose["t"], 0.0, (pose["t"], time.time())
        ux, uy = (x - x0) / length, (y - y0) / length
        while True:
            dx, dy = pose["x"] - x0, pose["y"] - y0
            along, off = dx * ux + dy * uy, dy * ux - dx * uy
            widest = max(widest, abs(off))
            if along > length - NEXT:
                break
            where = f"on the way to point {number} ({x:.2f}, {y:.2f}): x {pose['x']:.2f}, y {pose['y']:.2f}, height {pose['z']:.2f}"
            if pose["up"] < 0.5:
                stop(f"FAIL fell over {where}")
            if pose["t"] > heard[0]:
                heard = (pose["t"], time.time())
            if time.time() - heard[1] > 10:
                stop(f"FAIL the simulator stopped {where}")
            if pose["t"] - t0 > 25 + 3 * length / args.speed:
                stop(f"FAIL stuck {where}")
            ahead = max(along, 0) + AHEAD
            error = wrap(math.atan2(y0 + ahead * uy - pose["y"], x0 + ahead * ux - pose["x"]) - pose["yaw"])
            drive(0.3 if abs(error) > 0.6 else args.speed * (1 - abs(error)), clip(2.0 * error, TURN))
        widest_ever = max(widest_ever, widest)
        if not 0.2 < pose["z"] - floor < 0.45:
            stop(f"FAIL wrong height {pose['z']:.2f} at point {number}, expected about {floor + 0.33:.2f}")
        print(f"point {number:2d} of {len(route)} ({x:.2f}, {y:.2f}, {floor:.2f}) after {pose['t'] - begin:.0f} s; at most {widest * 100:.0f} cm beside the line", flush=True)
        x0, y0 = x, y
except KeyboardInterrupt:
    stop("FAIL stopped with Ctrl+C")
stop(f"PASS route {args.route}: {len(route)} points in {pose['t'] - begin:.0f} s of robot time, at most {widest_ever * 100:.0f} cm beside a line")
