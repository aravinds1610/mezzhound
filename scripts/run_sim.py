"""Run the Go2 with its D1 arm in the two-floor warehouse, driven over ROS 2. Start it with ./run.sh [--headless] [--shots] [--record]

ROS 2 in:   /cmd_vel       geometry_msgs/Twist  (stops if nothing arrives for 0.5 s)
ROS 2 out:  /clock, /odom, /tf (odom -> base_link), /joint_states      50 Hz, sim time
            /front_cam/image_raw, /front_cam/camera_info               5 Hz
/odom is the simulator's true pose, so nothing drifts yet.

The walking policy and motor model are in go2_policy.py. The arm stays folded (its motors hold it there).
The policy needs the ground height around the robot: this script measures it with rays, which a real robot can't do.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--shots", action="store_true", help="save a picture of the robot every 4 s of sim time in runs/shots")
ap.add_argument("--record", action="store_true", help="save the path, command and ground heights the policy gets, 5 times a second, in runs/record.jsonl")
args, _ = ap.parse_known_args()
app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720, "multi_gpu": False})

import carb  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import warp as wp  # noqa: E402

for ext in ("isaacsim.pip.onnx", "isaacsim.ros2.bridge"):
    app_utils.enable_extension(ext)
app.update()

import omni.graph.core as og  # noqa: E402
import rclpy  # noqa: E402
import usdrt.Sdf  # noqa: E402
from geometry_msgs.msg import TransformStamped, Twist  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.time import Time  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from go2_policy import LEGS, STAND, Go2Policy, rotation, torque  # noqa: E402
from ground_rays import ground_height, hide_edges  # noqa: E402

ROBOT = "/World/robot/go2/"
BODY = ROBOT + "base"
FOLDED = {"Joint2": -1.5, "Joint3": 1.5}       # arm joints that are not at 0 when folded (as in build_robot.py)
LIMIT = np.array([1.0, 0.4, 0.5], np.float32)  # vx, vy (m/s), turn (rad/s). With the arm on it can fall when turning at 0.8 or more
PHYSICS_DT, FRAME_DT = 1 / 200, 1 / 20         # physics step, sim time per rendered frame
CAM_EVERY = 4                                  # one image every 4 frames = 5 Hz

if not omni.usd.get_context().open_stage(str(ROOT / "worlds/warehouse.usda")):
    print("[sim] could not open worlds/warehouse.usda: run scripts/build_world.py first", flush=True)
    os._exit(1)
for _ in range(20):
    app.update()


def camera_graph():
    keys = og.Controller.Keys
    og.Controller.edit({"graph_path": "/World/ROS2", "evaluator_name": "execution"}, {
        keys.CREATE_NODES: [
            ("tick", "omni.graph.action.OnPlaybackTick"),
            ("rp", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("rgb", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ("info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ],
        keys.CONNECT: [("tick.outputs:tick", "rp.inputs:execIn")] + [
            c for n in ("rgb", "info") for c in (
                ("rp.outputs:execOut", f"{n}.inputs:execIn"),
                ("rp.outputs:renderProductPath", f"{n}.inputs:renderProductPath"))],
        keys.SET_VALUES: [
            ("rp.inputs:cameraPrim", [usdrt.Sdf.Path(f"{BODY}/front_cam")]),
            ("rp.inputs:width", 640), ("rp.inputs:height", 480),
            ("rgb.inputs:type", "rgb"), ("rgb.inputs:topicName", "front_cam/image_raw"),
            ("info.inputs:topicName", "front_cam/camera_info"),
        ] + [v for n in ("rgb", "info") for v in (
            (f"{n}.inputs:frameId", "front_cam"), (f"{n}.inputs:frameSkipCount", CAM_EVERY - 1))],
    })


class Bridge:
    """ROS 2 side: receives /cmd_vel, publishes the robot's state."""

    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("go2_sim")
        self.cmd, self.cmd_time = np.zeros(3, np.float32), -1e9
        self.node.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.clock = self.node.create_publisher(Clock, "clock", 10)
        self.odom = self.node.create_publisher(Odometry, "odom", 10)
        self.tf = self.node.create_publisher(TFMessage, "tf", 10)
        self.joints = self.node.create_publisher(JointState, "joint_states", 10)

    def on_cmd(self, m):
        self.cmd = np.clip(np.array([m.linear.x, m.linear.y, m.angular.z], np.float32), -LIMIT, LIMIT)
        self.cmd_time = time.time()

    def command(self):
        if time.time() - self.cmd_time > 0.5:
            return np.zeros(3, np.float32)
        vx, vy, turn = self.cmd
        if abs(turn) > 0.05 and math.hypot(vx, vy) < 0.1:
            # Turning on the spot. The policy ignores slow right turns and swings up to 1 m wide in fast ones; measured best
            # with go2_stair_test.py --turns: 0.4 rad/s while creeping backward (goes on less than 0.1 m, same both ways).
            return np.array([-0.1, 0.0, math.copysign(0.4, turn)], np.float32)
        return self.cmd

    def publish(self, t, pos, quat, v_body, w_body, names, q, qd):
        stamp = Time(nanoseconds=round(t * 1e9)).to_msg()
        self.clock.publish(Clock(clock=stamp))
        tf, od = TransformStamped(), Odometry()
        for m in (tf, od):
            m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, "odom", "base_link"
        p, o = od.pose.pose.position, od.pose.pose.orientation
        p.x, p.y, p.z = map(float, pos)
        o.x, o.y, o.z, o.w = map(float, quat)
        tr = tf.transform
        tr.translation.x, tr.translation.y, tr.translation.z, tr.rotation = p.x, p.y, p.z, o
        lin, ang = od.twist.twist.linear, od.twist.twist.angular
        lin.x, lin.y, lin.z = map(float, v_body)
        ang.x, ang.y, ang.z = map(float, w_body)
        self.odom.publish(od)
        self.tf.publish(TFMessage(transforms=[tf]))
        js = JointState(name=names, position=q.tolist(), velocity=qd.tolist())
        js.header.stamp = stamp
        self.joints.publish(js)


class Robot:
    """Runs before every 5 ms physics step: policy at 50 Hz, motor torques at 200 Hz."""

    def __init__(self, bridge):
        self.bridge, self.art, self.n, self.fell = bridge, None, 0, False
        self.policy, self.target, self.seen = Go2Policy(1, self.look), STAND[None].copy(), None
        self.record = open(ROOT / "runs/record.jsonl", "w") if args.record else None

    def look(self, x, y, z):
        self.seen = hide_edges(ground_height(x, y, z))
        return self.seen

    def attach(self):
        view = SimulationManager.get_physics_simulation_view()
        if view is None:
            return False
        art = view.create_articulation_view(BODY)
        self.names, dev = list(art.shared_metatype.dof_names), art.get_dof_positions().device
        self.legs, self.device = np.array([self.names.index(j) for j in LEGS]), dev
        self.index = wp.array([0], dtype=wp.uint32, device=dev)
        # start cleanly: the model file has straight legs, so the floor has already pushed the robot by now
        q = np.zeros((1, len(self.names)), np.float32)
        q[:, self.legs] = STAND
        for j, a in FOLDED.items():
            q[0, self.names.index(j)] = a
        art.set_root_transforms(wp.array(START, dtype=wp.float32, device=dev), self.index)
        art.set_root_velocities(wp.zeros((1, 6), dtype=wp.float32, device=dev), self.index)
        art.set_dof_positions(wp.array(q, dtype=wp.float32, device=dev), self.index)
        art.set_dof_velocities(wp.zeros(q.shape, dtype=wp.float32, device=dev), self.index)
        self.art = art
        print(f"[sim] robot ready: {len(self.names)} joints, {art.get_masses().numpy().sum():.1f} kg, physics on {dev}", flush=True)
        return True

    def step(self, dt, context):
        try:
            self.control()
        except Exception:  # Kit would only log it and carry on without control: stop instead
            if rclpy.ok():
                import traceback
                traceback.print_exc()
            sys.stderr.flush()
            os._exit(1 if rclpy.ok() else 0)

    def control(self):
        if self.art is None:
            self.attach()
            return
        art = self.art
        q, qd = art.get_dof_positions().numpy(), art.get_dof_velocities().numpy()
        if self.n % 4 == 0:
            root, vel = art.get_root_transforms().numpy(), art.get_root_velocities().numpy()
            R = rotation(root[:, 3:7])[0]
            if self.n >= 100:  # hold the standing pose for the first 0.5 s
                self.target = self.policy.act(root, vel, q[:, self.legs], qd[:, self.legs], self.bridge.command()[None])
            if self.record and self.seen is not None and self.n % 40 == 0:
                self.record.write(json.dumps({"t": self.n * PHYSICS_DT, "pose": root[0].tolist(), "cmd": self.bridge.command().tolist(),
                                              "q": q[0, self.legs].tolist(), "seen": self.seen[0].round(3).tolist()}) + "\n")
                self.record.flush()
            self.bridge.publish(SimulationManager.get_simulation_time(), root[0, :3], root[0, 3:7], R.T @ vel[0, :3], R.T @ vel[0, 3:6],
                                self.names, q[0], qd[0])
            fell = bool(R[2, 2] < 0.5)
            if fell and not self.fell:
                print("[sim] ROBOT FELL: stop and restart", flush=True)
            self.fell = fell
        tau = np.zeros((1, len(self.names)), np.float32)
        tau[:, self.legs] = torque(self.target, q[:, self.legs], qd[:, self.legs])
        art.set_dof_actuation_forces(wp.array(tau, dtype=wp.float32, device=self.device), self.index)
        self.n += 1


from pxr import UsdGeom  # noqa: E402
at = UsdGeom.XformCache().GetLocalToWorldTransform(omni.usd.get_context().get_stage().GetPrimAtPath(BODY))
turn = at.ExtractRotationQuat()
START = np.array([[*at.ExtractTranslation(), *turn.GetImaginary(), turn.GetReal()]], np.float32)
camera_graph()
bridge = Bridge()
robot = Robot(bridge)
carb.settings.get_settings().set("/persistent/simulation/minFrameRate", 4)  # allow 10 physics steps per frame
SimulationManager.setup_simulation(dt=PHYSICS_DT)
callback = SimulationManager.register_callback(robot.step, event=SimulationEvent.PHYSICS_PRE_STEP)
RenderingManager.set_dt(FRAME_DT)
if args.shots:
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from pxr import Gf
    (ROOT / "runs/shots").mkdir(parents=True, exist_ok=True)
    for old in (ROOT / "runs/shots").glob("shot_*.png"):
        old.unlink()
    chase = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), "/World/chase_cam")
    chase.CreateFocalLengthAttr(16.0)
    chase_pose, shot = chase.AddTransformOp(), 0
    get_active_viewport().camera_path = "/World/chase_cam"
omni.timeline.get_timeline_interface().play()
print("[sim] playing", flush=True)
try:
    while app.is_running() and rclpy.ok():
        rclpy.spin_once(bridge.node, timeout_sec=0)
        app.update()
        if args.shots and robot.art is not None:
            x, y, z = robot.art.get_root_transforms().numpy()[0, :3].tolist()
            chase_pose.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(x - 1.2, y - 2.6, z + 1.3), Gf.Vec3d(x, y, z), Gf.Vec3d(0, 0, 1)).GetInverse())
            if robot.n >= shot * 800:
                capture_viewport_to_file(get_active_viewport(), str(ROOT / f"runs/shots/shot_{shot:03d}.png"))
                shot += 1
except KeyboardInterrupt:
    pass
sys.stdout.flush()
os._exit(0)  # Kit can hang on a normal close after a headless run
