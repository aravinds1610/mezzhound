"""Pass/fail test of the stops and of Nav2's routes, without a simulator:  /usr/bin/python3 scripts/check_routes.py [--stops]
1. Can the robot curve away from every stop?  2. Does Nav2 find a good route between every two places of a floor? (--stops: only 1)"""
import argparse
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from outline import Clearance  # noqa: E402
from places import PLACES, pose, way_to  # noqa: E402

RADIUS, ROUTE_ROOM = 0.8, 0.10       # tightest curve allowed on a route; room needed there (m)
LEAVE, PAST, STOP_ROOM = 0.9, 0.25, 0.15          # Nav2's own curve; the robot may stand this far past a stop, and must still get away with this room
ap = argparse.ArgumentParser()
ap.add_argument("--stops", action="store_true")
args = ap.parse_args()
rooms, ok = {f: Clearance(f) for f in PLACES}, True


def test(good, text):
    global ok
    ok &= bool(good)
    print("PASS" if good else "FAIL", text, flush=True)


for floor, places in PLACES.items():
    for name, (x, y, deg) in places.items():
        a, way = math.radians(deg), []
        for side in (1, -1):
            t = np.linspace(0, math.pi, 90)                                    # half a circle, forwards, to the left or right
            along, across = PAST + LEAVE * np.sin(t), side * LEAVE * (1 - np.cos(t))
            way.append(rooms[floor](x + along * math.cos(a) - across * math.sin(a), y + along * math.sin(a) + across * math.cos(a), a + side * t).min())
        test(max(way) >= STOP_ROOM, f"{floor:6s} {name:13s} curving away from {PAST} m past it leaves {way[0]:.2f} m to the left, {way[1]:.2f} m to the right (one side needs {STOP_ROOM})")
if args.stops:
    sys.exit(0 if ok else 1)

os.environ["ROS_DOMAIN_ID"] = "42"                        # away from a running simulator
import rclpy  # noqa: E402
from nav2_msgs.action import ComputePathThroughPoses  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

rclpy.init()
for floor, places in PLACES.items():
    log = open(ROOT / f"runs/check_routes_{floor}.log", "w")
    nav = subprocess.Popen(["ros2", "launch", str(ROOT / "launch/nav.launch.py"), f"floor:={floor}", "routes_only:=true"], stdout=log, stderr=log, start_new_session=True)
    node = rclpy.create_node(f"check_routes_{floor}")
    try:
        client, active = ActionClient(node, ComputePathThroughPoses, "compute_path_through_poses"), node.create_client(Trigger, "lifecycle_manager/is_active")
        wait, ready = time.time() + 30, False
        while not ready and time.time() < wait:
            if active.service_is_ready() and client.server_is_ready():
                answer = active.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(node, answer, timeout_sec=2)
                ready = answer.done() and answer.result().success
            rclpy.spin_once(node, timeout_sec=0.2)
        if not ready:
            test(False, f"{floor}: the planner did not start, see {log.name}")
            continue
        time.sleep(2)                                     # the map must have reached the costmap
        found, tight, near, longest, slow = 0, (9.0, ""), (9.0, ""), 0.0, 0.0
        for a, b, past in [(a, b, d) for a in places for b in places if a != b for d in (0, PAST)]:
            goal = ComputePathThroughPoses.Goal(use_start=True, planner_id="GridBased", start=pose(floor, a, past), goals=way_to(floor, b))
            sent = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(node, sent, timeout_sec=5)
            result = sent.result().get_result_async() if sent.done() and sent.result().accepted else None
            if result:
                rclpy.spin_until_future_complete(node, result, timeout_sec=10)
            path = result.result().result.path.poses if result and result.done() else []
            if len(path) < 5:
                test(False, f"{floor}: no route {a} -> {b}" + (f", starting {past} m past the stop" if past else ""))
                continue
            found += 1
            slow = max(slow, (lambda d: d.sec + d.nanosec * 1e-9)(result.result().result.planning_time))
            p = np.array([(q.pose.position.x, q.pose.position.y, 2 * math.atan2(q.pose.orientation.z, q.pose.orientation.w)) for q in path])
            yaw, way = np.unwrap(p[:, 2]), np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))])
            at = np.arange(0, way[-1], 0.05)          # evenly spaced, and the turning measured over 0.5 m
            heading = np.interp(at, way, yaw)
            turn = np.abs(heading[10:] - heading[:-10]).max(initial=1e-6)
            forwards = np.diff(p[:, 0]) * np.cos(yaw[:-1]) + np.diff(p[:, 1]) * np.sin(yaw[:-1])
            if (forwards < -0.01).any():
                test(False, f"{floor}: {a} -> {b} goes backwards")
            tight, near = min(tight, (0.5 / turn, f"{a} -> {b}")), min(near, (float(rooms[floor](*p.T).min()), f"{a} -> {b}"))
            longest = max(longest, way[-1])
        n = 2 * len(places) * (len(places) - 1)
        test(found == n, f"{floor}: {found} of {n} routes found (each from the stop itself and from {PAST} m past it), longest {longest:.1f} m, slowest took {slow:.2f} s to plan")
        test(tight[0] >= RADIUS, f"{floor}: tightest curve {tight[0]:.2f} m ({tight[1]}), needs {RADIUS}")
        test(near[0] >= ROUTE_ROOM, f"{floor}: closest to anything solid {near[0]:.2f} m ({near[1]}), needs {ROUTE_ROOM:.2f}")
    finally:
        os.killpg(nav.pid, signal.SIGINT)
        try:
            nav.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(nav.pid, signal.SIGKILL)
        node.destroy_node()
print("RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
