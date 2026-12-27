"""Pass/fail test over ROS 2, while run_sim.py is running:  /usr/bin/python3 scripts/climb_test.py [--trips 1] [--speed 0.6]
Drives the robot from home up the staircase to the upper floor and back down, by simple waypoints on /cmd_vel."""
import argparse
import math
import sys
import time
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry

ap = argparse.ArgumentParser()
ap.add_argument("--trips", type=int, default=1)
ap.add_argument("--speed", type=float, default=0.6)
args = ap.parse_args()
L = yaml.safe_load((Path(__file__).resolve().parent.parent / "config/layout.yaml").read_text())
S, DECK = L["stairs"], L["deck"]["z"]
y1, y2 = (S["at"][1] + sum(S[f]) / 2 for f in ("flight_1", "flight_2"))
turn_x = S["at"][0] - S["length"] + S["landing"] / 2                    # middle of the landing
foot = top = S["at"][0] + 2.6                               # room to turn around before the first step
home = L["ground"]["places"]["home"][:2]
around = (foot, L["deck"]["modules"][0][1] - L["deck"]["half"] - 1.6)       # not straight across: a column of the upper floor stands there
ROUTE = [("around the column", *around, 0), ("foot of the stairs", foot, y1, 0), ("landing", turn_x, y1, S["landing_z"]), ("landing, turned", turn_x, y2, S["landing_z"]), ("upper floor", top, y2, DECK),
         ("landing", turn_x, y2, S["landing_z"]), ("landing, turned", turn_x, y1, S["landing_z"]), ("foot of the stairs", foot, y1, 0), ("around the column", *around, 0), ("home", *home, 0)]

rclpy.init()
node = rclpy.create_node("climb_test")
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
    if pose.get("up", 1) < 0.5:
        print(f"FAIL fell over at x {pose['x']:.2f}, y {pose['y']:.2f}, height {pose['z']:.2f}")
        sys.exit(1)


wrap = lambda a: math.atan2(math.sin(a), math.cos(a))
clip = lambda v, a: max(-a, min(a, v))
wall = time.time()
while not pose:
    drive(0, 0)
    if time.time() - wall > 30:
        print("FAIL no /odom: is the simulator running?")
        sys.exit(1)
begin, (x0, y0) = pose["t"], (pose["x"], pose["y"])
for trip in range(args.trips):
    for name, x, y, floor in ROUTE:
        # follow the fixed line from the last waypoint to this one, always aiming at a point on it 0.6 m ahead
        line, length, t0, widest = math.atan2(y - y0, x - x0), math.hypot(x - x0, y - y0), pose["t"], 0.0
        ux, uy = math.cos(line), math.sin(line)
        while True:
            dx, dy = pose["x"] - x0, pose["y"] - y0
            along, off = dx * ux + dy * uy, dy * ux - dx * uy
            if S["at"][0] - S["length"] + S["landing"] < pose["x"] < S["at"][0] and pose["y"] > y1 - 1:
                widest = max(widest, abs(off))                                   # on the steps: how far from the middle
            if along > length - 0.15:
                break
            if pose["t"] - t0 > 25 + 3 * length / args.speed:
                print(f"FAIL stuck on the way to {name}: x {pose['x']:.2f}, y {pose['y']:.2f}, height {pose['z']:.2f}")
                sys.exit(1)
            ahead = max(along, 0) + 0.6
            error = wrap(math.atan2(y0 + ahead * uy - pose["y"], x0 + ahead * ux - pose["x"]) - pose["yaw"])
            # wide turns while walking: told to turn on the spot, the policy may stand still, or fall afterwards
            drive(0.3 if abs(error) > 0.6 else args.speed * (1 - abs(error)), clip(2.0 * error, 0.5))
        height = pose["z"] - floor
        good = 0.2 < height < 0.45
        print("PASS" if good else "FAIL", f"trip {trip + 1}: {name}, {pose['z']:.2f} m up, {pose['t'] - t0:.0f} s"
              + (f", at most {widest * 100:.0f} cm from the middle of the steps" if widest else ""), flush=True)
        if not good:
            sys.exit(1)
        x0, y0 = x, y
for _ in range(5):
    drive(0, 0)
print(f"PASS {args.trips} round trip(s), {pose['t'] - begin:.0f} s of robot time")
