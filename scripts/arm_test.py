"""Pass/fail test of the arm over ROS 2, while run_sim.py is running and the robot stands:  /usr/bin/python3 scripts/arm_test.py
Sends the arm through a few poses its motors can hold (shoulder: 3.3 Nm; reaching far or low needs more) and folds it again."""
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState

FOLD = dict(Joint1=0.0, Joint2=-1.5, Joint3=1.5, Joint4=0.0, Joint5=0.0, Joint6=0.0, Joint7_1=0.0, Joint7_2=0.0)
UP = dict(FOLD, Joint2=-0.4, Joint3=0.8)
POSES = [("lifted", dict(FOLD, Joint2=-1.2, Joint3=1.0)), ("raised", UP), ("turned left", dict(UP, Joint1=0.8)), ("turned right", dict(UP, Joint1=-0.8)),
         ("reaching forward", dict(FOLD, Joint2=0.0, Joint3=0.0)), ("forward and lower", dict(FOLD, Joint2=0.0, Joint3=0.8)),
         ("wrist turned", dict(UP, Joint4=0.6, Joint5=0.5, Joint6=0.8)), ("gripper open", dict(UP, Joint7_1=0.03, Joint7_2=-0.03)),
         ("gripper closed", UP), ("folded", FOLD)]
if "--load" in sys.argv:    # with ./run.sh --payload KG: from easy to hard for the shoulder; "stretched level" should be too much for 0.3 kg

    FOLD = dict(FOLD, Joint7_1=0.016, Joint7_2=-0.016)
    POSES = [("raised", dict(FOLD, Joint2=-0.4, Joint3=0.8)), ("reaching forward", dict(FOLD, Joint2=0.0, Joint3=0.0)),
             ("forward and lower", dict(FOLD, Joint2=0.0, Joint3=0.8)), ("low forward", dict(FOLD, Joint2=0.4, Joint3=0.4)),
             ("raised again", dict(FOLD, Joint2=-0.4, Joint3=0.8)), ("stretched level", dict(FOLD, Joint2=1.2, Joint3=0.0)),
             ("raised at last", dict(FOLD, Joint2=-0.4, Joint3=0.8))]
rclpy.init()
node = rclpy.create_node("arm_test")
pub, now, body = node.create_publisher(JointState, "arm_command", 10), {}, {}
node.create_subscription(JointState, "joint_states", lambda m: now.update(zip(m.name, m.position), t=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9), 10)


def on_odom(m):
    p, o = m.pose.pose.position, m.pose.pose.orientation
    body.update(x=p.x, y=p.y, tilt=math.degrees(math.acos(max(-1, min(1, 1 - 2 * (o.x**2 + o.y**2))))))


node.create_subscription(Odometry, "odom", on_odom, 10)
wall = time.time()
while not (now and body) and time.time() - wall < 30:
    rclpy.spin_once(node, timeout_sec=0.1)
if not (now and body):
    sys.exit("FAIL no /joint_states or /odom: is the simulator running?")
x0, y0, bad = body["x"], body["y"], 0
for name, pose in POSES:
    start = now["t"]
    travel = max(abs(pose[j] - now[j]) / (0.02 if j.startswith("Joint7") else 0.5) for j in pose)
    worst = 0.0
    while now["t"] - start < travel + 2.0:
        pub.publish(JointState(name=list(pose), position=list(pose.values())))
        rclpy.spin_once(node, timeout_sec=0.1)
        worst = max(worst, body["tilt"])
        if worst > 60:
            sys.exit(f"FAIL {name}: the robot fell over")
    off = {j: abs(now[j] - pose[j]) for j in pose}
    turn, slide = max(v for j, v in off.items() if not j.startswith("Joint7")), max(off["Joint7_1"], off["Joint7_2"])
    moved = math.hypot(body["x"] - x0, body["y"] - y0)
    good = turn < 0.1 and slide < 0.003 and worst < 25 and moved < 0.5
    bad += not good
    print("PASS" if good else "FAIL", f"{name}: joints within {math.degrees(turn):.1f} degrees, gripper within {slide * 1000:.1f} mm, "
          f"body tilted at most {worst:.0f} degrees, moved {moved * 100:.0f} cm since the start", flush=True)
print("PASS arm" if not bad else f"FAIL {bad} of {len(POSES)} poses")
sys.exit(bool(bad))
