"""Pass/fail: does the hand get to where the inverse kinematics says, on the real (simulated) robot, and how still is it there?
  ./run.sh --headless --arm --test --start 6.86 4.4 90     then:  /usr/bin/python3 scripts/reach_test.py [--pictures FOLDER]
The rack is on the robot's right. Nothing is gripped. The shelf's place is known here: this tests the arm, not the eyes."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_ik  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pictures", type=Path)
args = ap.parse_args()
rclpy.init()
node, now = rclpy.create_node("reach_test"), {}
pub = node.create_publisher(JointState, "arm_command", 10)


def quat(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def on_odom(m):
    p, o = m.pose.pose.position, m.pose.pose.orientation
    now.update(t=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, at=np.array([p.x, p.y, p.z]), R=quat(o.x, o.y, o.z, o.w))


def on_joints(m):
    q = dict(zip(m.name, m.position))
    now["q"] = np.array([q[n] for n in arm_ik.NAMES])


node.create_subscription(Odometry, "odom", on_odom, 10)
node.create_subscription(JointState, "joint_states", on_joints, 10)
node.create_subscription(String, "/truth/hand", lambda m: now.update(hand=np.array(json.loads(m.data)), hand_t=now.get("t")), 10)
for n in ("front_cam/image_raw", "front_cam/depth"):
    node.create_subscription(Image, n, lambda m, n=n: now.update({n: m}), 2)
end = time.time() + 40
while not {"at", "q", "hand"} <= now.keys() and time.time() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
if "hand" not in now:
    sys.exit(f"FAIL only got {list(now)}: is the simulator running with --arm --test?")


def go(q, rest=1.0):
    """Moves the arm there in a straight line of joint angles, and lets it come to rest. Returns what was seen in the last `rest` seconds."""
    q0, start, seen = now["q"].copy(), now["t"], []
    lasts = max(0.3, np.abs(q - q0).max() / 0.45)
    while now["t"] - start < lasts + 0.8 + rest:
        pub.publish(JointState(name=arm_ik.NAMES, position=[float(v) for v in q]))
        rclpy.spin_once(node, timeout_sec=0.02)
        if now["t"] - start > lasts + 0.8:
            seen.append((now["at"].copy(), now["R"].copy(), now["q"].copy(), now["hand"].copy()))
    return seen


bad = 0
EDGE, TOP, UP = 7.162, 0.70, np.array([0, -0.4, 0.8, 0, 0, 0])
go(UP)
print("stands at", now["at"].round(3), "robot height", round(float(now["at"][2]), 3), flush=True)
for name, deep, along in (("10 cm in", 0.10, 0.0), ("19 cm in", 0.19, 0.0), ("16 cm in, 10 cm to the left", 0.16, 0.10), ("16 cm in, 10 cm to the right", 0.16, -0.10)):
    start = now["at"].copy()
    goal, into = np.array([EDGE + deep, start[1] + along, TOP + 0.05]), np.array([1.0, 0, 0])
    body = lambda p: now["R"].T @ (p - now["at"])
    approach = now["R"].T @ into
    across = np.cross(now["R"].T @ [0, 0, 1], approach)
    before = arm_ik.solve(body(goal - 0.12 * into), approach, across)
    line = None if before is None else arm_ik.straight(before, body(goal), 6)
    if line is None:
        print(f"FAIL {name}: no way there, seen from the body {body(goal).round(2)}", flush=True)
        bad += 1
        continue
    go(np.array([before[0], *UP[1:]]), 0.2)
    go(before, 0.2)
    for q in line:
        seen = go(q, 0.1)
    seen = go(line[-1], 3.0)
    hand = lambda s: s[0] + s[1] @ arm_ik.forward(s[2])[0][6]
    truth = np.array([s[3][:3] + quat(*s[3][3:]) @ [0, 0, arm_ik.GRIP] for s in seen])
    felt = np.array([hand(s) for s in seen])
    off, sway, model = np.linalg.norm(truth.mean(0) - goal), np.ptp(truth, axis=0).max(), np.linalg.norm((truth - felt).mean(0))
    tilt = math.degrees(math.acos(min(1, now["R"][2, 2])))
    good = off < 0.03 and sway < 0.01 and model < 0.005 and tilt < 15
    bad += not good
    print(f"{'PASS' if good else 'FAIL'} {name}: hand {off * 100:.1f} cm off ({((truth.mean(0) - goal) * 100).round(1)}), sways {sway * 1000:.1f} mm in 3 s, "
          f"geometry and simulator differ by {model * 1000:.1f} mm; body tilted {tilt:.0f} degrees, moved {np.linalg.norm(now['at'] - start) * 100:.1f} cm", flush=True)
    if args.pictures and name == "10 cm in":
        go(before, 1.5)
        args.pictures.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.pictures / "views.npz", at=now["at"], R=now["R"], q=now["q"], **{n.replace("/", "_"): np.frombuffer(bytes(now[n].data), np.float32 if "depth" in n
                            else np.uint8).reshape(now[n].height, now[n].width, -1) for n in now if "cam/" in n})
        print("pictures:", [n for n in now if "cam/" in n], flush=True)
    for q in line[::-2]:
        go(q, 0.0)
    go(before, 0.0)
go(np.array([now["q"][0], *UP[1:]]), 0.0)
go(UP, 0.0)
go(arm_ik.FOLDED)
print("RESULT:", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
