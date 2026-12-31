"""Send the robot to named places on its own floor with Nav2, one after another, and measure how well it got there:
  /usr/bin/python3 scripts/go_to.py dock home        (the simulator and launch/nav.launch.py must be running)
  /usr/bin/python3 scripts/go_to.py --need 9 dock rack_G1 ...        PASS when at least 9 places are reached
Reached = within 0.25 m and 20 degrees, measured from /odom after it stands still. A fall or a touch fails everything."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateThroughPoses
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as Route
from rclpy.action import ActionClient
from std_srvs.srv import Trigger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from outline import Clearance  # noqa: E402
from places import PLACES, way_to  # noqa: E402

NEAR, ANGLE, TIMEOUT = 0.25, 20.0, 150.0                    # metres, degrees, seconds of robot time for one place
ap = argparse.ArgumentParser()
ap.add_argument("places", nargs="+")
ap.add_argument("--need", type=int, help="how many must be reached (default: all)")
ap.add_argument("--beside", type=float, help="also fail if it is ever further than this beside its route (m)")
args = ap.parse_args()
floor = next((f for f in PLACES if all(p in PLACES[f] for p in args.places)), None)
if floor is None:
    sys.exit(f"The places must all be on one floor. Ground: {', '.join(PLACES['ground'])}. Upper: {', '.join(PLACES['upper'])}")
level, room = {"ground": 0.0, "upper": 3.3}[floor], Clearance(floor)

rclpy.init()
node = rclpy.create_node("go_to")
now, trail, route = {}, [], {}


def on_odom(m):
    p, o, t = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
    now.update(t=t.sec + t.nanosec * 1e-9, x=p.x, y=p.y, z=p.z, up=1 - 2 * (o.x**2 + o.y**2), wall=time.time(),
               yaw=math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y**2 + o.z**2)))
    trail.append((now["t"], p.x, p.y, now["yaw"], route.get("number", 0)))


def on_route(m):
    if len(m.poses) > 1:
        route.update(number=route.get("number", 0) + 1)
        route[route["number"]] = np.array([(q.pose.position.x, q.pose.position.y) for q in m.poses])


def beside(points, line):
    """How far each point is from a line made of short pieces."""
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.clip(((points[:, None] - a) * d).sum(2) / np.maximum((d**2).sum(1), 1e-9), 0, 1)
    return np.hypot(*np.moveaxis(points[:, None] - a - t[..., None] * d, 2, 0)).min(1)


def spin(seconds=0.1):
    rclpy.spin_once(node, timeout_sec=seconds)
    return now.get("up", 1) > 0.5 and time.time() - now.get("wall", time.time()) < 10          # not fallen, simulator alive


node.create_subscription(Odometry, "odom", on_odom, 50)
node.create_subscription(Route, "plan", on_route, 10)
client, active = ActionClient(node, NavigateThroughPoses, "navigate_through_poses"), node.create_client(Trigger, "lifecycle_manager/is_active")


def nav2_active():
    """Nav2 refuses goals until all its servers are switched on, so ask first."""
    if not active.service_is_ready() or not client.server_is_ready():
        return False
    answer = active.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, answer, timeout_sec=1)
    return answer.done() and answer.result().success


begin = time.time()
while not now or not nav2_active():
    spin()
    if time.time() - begin > 40:
        sys.exit("FAIL no /odom or no Nav2 after 40 s: are run.sh and launch/nav.launch.py running?")
if not 0.15 < now["z"] - level < 0.5:
    sys.exit(f"FAIL the robot is not on the {floor} floor (height {now['z']:.2f} m)")

reached, bad, log = 0, "", []
for number, name in enumerate(args.places, 1):
    x, y, deg = PLACES[floor][name]
    goal = NavigateThroughPoses.Goal(poses=way_to(floor, name))
    trail.clear()
    first, start = route.get("number", 0), now["t"]
    sent, fine, status = client.send_goal_async(goal), True, "timed out"
    while not sent.done() and time.time() - now["wall"] < 10:
        spin()
    handle = sent.result() if sent.done() else None
    if handle is None or not handle.accepted:
        bad = f"Nav2 did not accept {name}"
        break
    result = handle.get_result_async()
    while fine and not result.done() and now["t"] - start < TIMEOUT:
        fine = spin()
    if result.done():
        status = "arrived" if result.result().status == GoalStatus.STATUS_SUCCEEDED else "Nav2 gave up"
    else:
        rclpy.spin_until_future_complete(node, handle.cancel_goal_async(), timeout_sec=5)
    took, rest = now["t"] - start, now["t"]
    while fine and now["t"] - rest < 1.5:                    # let it come to rest
        fine = spin()
    way = np.array(trail)
    off, turn = math.hypot(now["x"] - x, now["y"] - y), abs(math.degrees(math.remainder(now["yaw"] - math.radians(deg), 2 * math.pi)))
    closest = float(room(way[:, 1], way[:, 2], way[:, 3]).min())
    side = [beside(way[way[:, 4] == k][:, 1:3], route[k]).max() for k in range(first + 1, route.get("number", 0) + 1) if (way[:, 4] == k).any()]
    side, plans = max(side, default=math.nan), route.get("number", 0) - first
    good = fine and status == "arrived" and off <= NEAR and turn <= ANGLE and (args.beside is None or side <= args.beside)
    reached += good
    log.append(dict(place=name, good=bool(good), status=status, seconds=round(took, 1), off=round(off, 3), degrees=round(turn, 1), closest=round(closest, 3),
                    beside=round(float(side), 3), plans=plans, trail=way[::5, 1:4].round(3).tolist(), route=[route[k].round(3).tolist() for k in range(first + 1, first + plans + 1)]))
    print(f"{'PASS' if good else 'FAIL'} {number:2d} {name:13s} {status} after {took:3.0f} s, off by {off * 100:3.0f} cm and {turn:3.0f} deg; at most {side * 100:.0f} cm beside "
          f"the route, closest to anything solid {closest * 100:.0f} cm" + (f"; planned {plans} times" if plans != 1 else ""), flush=True)
    if not fine:
        bad = "the robot fell" if now["up"] <= 0.5 else "the simulator stopped"
    elif closest <= 0:
        bad = f"it touched something on the way to {name}"
    if bad:
        break
(ROOT / "runs").mkdir(exist_ok=True)
(ROOT / f"runs/go_to_{floor}.json").write_text(json.dumps(log))
need = args.need or len(args.places)
print(f"RESULT: {'PASS' if reached >= need and not bad else 'FAIL'}, {reached} of {len(args.places)} places reached, {need} needed" + (f"; {bad}" if bad else ""))
sys.exit(0 if reached >= need and not bad else 1)
