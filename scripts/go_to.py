"""Send Spot to named places from config/locations.yaml, one after another, and check where it ends up.
  python3 scripts/go_to.py shelf_A3
  python3 scripts/go_to.py shelf_A3 shelf_B1 dock home
PASS = within 0.15 m and 10 degrees of the place, and Spot's outline never touched a shelf or table on the way."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from std_srvs.srv import Trigger

ROOT = Path(__file__).resolve().parent.parent
PLACES = yaml.safe_load((ROOT / "config/locations.yaml").read_text())
RECTS = yaml.safe_load((ROOT / "worlds/obstacles.yaml").read_text())
FRONT, BACK, SIDE = 0.65, 0.62, 0.28  # Spot's outline, as in config/nav2.yaml
SIM_TIMEOUT = 90.0                    # seconds of sim time per place

# Points around the outline, in Spot's own frame
s = np.linspace(0, 1, 27)[:, None]
corners = np.array([[FRONT, SIDE], [FRONT, -SIDE], [-BACK, -SIDE], [-BACK, SIDE], [FRONT, SIDE]])
OUTLINE = np.concatenate([a + s * (b - a) for a, b in zip(corners[:-1], corners[1:])])


def clearance(x, y, yaw):
    """Smallest distance (m) from Spot's outline to any fixed object; 0 = touching."""
    c, n = math.cos(yaw), math.sin(yaw)
    p = OUTLINE @ np.array([[c, n], [-n, c]]) + (x, y)
    return min(np.hypot(np.maximum(np.maximum(x0 - p[:, 0], p[:, 0] - x1), 0),
                        np.maximum(np.maximum(y0 - p[:, 1], p[:, 1] - y1), 0)).min() for x0, y0, x1, y1 in RECTS.values())


names = sys.argv[1:]
if not names or any(n not in PLACES for n in names):
    sys.exit(f"Give one or more places: {', '.join(PLACES)}")

rclpy.init()
node = rclpy.create_node("go_to")
pose, closest = [None], [math.inf]


def on_odom(m):
    p, o, t = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
    yaw = math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y**2 + o.z**2))
    pose[0] = (t.sec + t.nanosec * 1e-9, p.x, p.y, yaw)
    closest[0] = min(closest[0], clearance(p.x, p.y, yaw))


node.create_subscription(Odometry, "odom", on_odom, 50)
client = ActionClient(node, NavigateToPose, "navigate_to_pose")
active = node.create_client(Trigger, "lifecycle_manager/is_active")


def nav2_active():
    """Nav2 refuses goals until all its servers are switched on, so ask first."""
    if not active.service_is_ready():
        return False
    answer = active.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, answer, timeout_sec=1)
    return answer.done() and answer.result().success


wall = time.time()
while pose[0] is None or not client.server_is_ready() or not nav2_active():
    rclpy.spin_once(node, timeout_sec=0.1)
    if time.time() - wall > 40:
        sys.exit("FAIL no /odom or no Nav2 after 40 s: are run.sh and nav.launch.py running?")

ok = True
for name in names:
    x, y, deg = PLACES[name]
    yaw = math.radians(deg)
    goal = NavigateToPose.Goal()
    goal.pose.header.frame_id = "map"
    goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
    goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    closest[0], start = math.inf, pose[0][0]
    sent = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, sent, timeout_sec=10)
    handle = sent.result()
    if handle is None or not handle.accepted:
        print(f"FAIL {name}: Nav2 did not accept the goal")
        ok = False
        break
    result = handle.get_result_async()
    wall = time.time()
    while not result.done() and pose[0][0] - start < SIM_TIMEOUT and time.time() - wall < 3 * SIM_TIMEOUT:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not result.done():
        rclpy.spin_until_future_complete(node, handle.cancel_goal_async(), timeout_sec=5)
        status = "timed out"
    else:
        status = "arrived" if result.result().status == GoalStatus.STATUS_SUCCEEDED else "Nav2 gave up"
    took, settle = pose[0][0] - start, pose[0][0]
    while pose[0][0] - settle < 1.0 and time.time() - wall < 3 * SIM_TIMEOUT + 10:  # let it come to rest
        rclpy.spin_once(node, timeout_sec=0.1)
    d = math.hypot(pose[0][1] - x, pose[0][2] - y)
    a = abs(math.degrees(math.remainder(pose[0][3] - yaw, 2 * math.pi)))
    good = status == "arrived" and d <= 0.15 and a <= 10 and closest[0] > 0
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: {status} in {took:.0f} s, off by {d * 100:.0f} cm and {a:.0f} deg, "
          f"closest to an object {closest[0] * 100:.0f} cm", flush=True)
sys.exit(0 if ok else 1)
