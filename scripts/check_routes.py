"""Pass/fail test of the stops and of Nav2's routes, without a simulator:  /usr/bin/python3 scripts/check_routes.py [--stops]
1. Can the robot turn on the spot at every stop?  2. Does Nav2 find a good route between every two places of a floor, without detours? (--stops: only 1)"""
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

DETOUR, ROUTE_ROOM = 1.15, 0.10      # where the straight line is free, a route may be this much longer; room needed on a route (m)
PAST, STOP_ROOM = 0.25, 0.10         # the robot may stand this far past a stop, and must still be able to turn with this room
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
        a, every = math.radians(deg), np.linspace(0, 2 * math.pi, 72)
        room = [float(rooms[floor](x + d * math.cos(a) + 0 * every, y + d * math.sin(a) + 0 * every, every).min()) for d in (0, PAST)]
        test(min(room) >= STOP_ROOM, f"{floor:6s} {name:13s} turning on the spot leaves {room[0]:.2f} m, and {room[1]:.2f} m when {PAST} m past it (needs {STOP_ROOM})")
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
        found, long, near, longest, slow = 0, (0.0, ""), (9.0, ""), 0.0, 0.0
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
            p = np.array([(q.pose.position.x, q.pose.position.y) for q in path])
            way = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            at = np.arange(0, way[-1], 0.05)          # evenly spaced; the robot faces the way it walks
            x, y = np.interp(at, way, p[:, 0]), np.interp(at, way, p[:, 1])
            near = min(near, (float(rooms[floor](x[:-4], y[:-4], np.arctan2(y[4:] - y[:-4], x[4:] - x[:-4])).min()), f"{a} -> {b}"))
            (x0, y0), (x1, y1) = p[0], p[-1]
            straight, t = math.hypot(x1 - x0, y1 - y0), np.linspace(0, 1, 200)
            if rooms[floor](x0 + t * (x1 - x0), y0 + t * (y1 - y0), 0 * t + math.atan2(y1 - y0, x1 - x0)).min() > 0.5:
                long = max(long, (way[-1] / straight, f"{a} -> {b}"))
            longest = max(longest, way[-1])
        n = 2 * len(places) * (len(places) - 1)
        test(found == n, f"{floor}: {found} of {n} routes found (each from the stop itself and from {PAST} m past it), longest {longest:.1f} m, slowest took {slow:.2f} s to plan")
        test(long[0] <= DETOUR, f"{floor}: where the way is free, a route is at most {(long[0] - 1) * 100:.0f}% longer than the straight line ({long[1]}), allowed {(DETOUR - 1) * 100:.0f}%")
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
