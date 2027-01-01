"""Run the Go2 with its D1 arm in the two-floor warehouse, driven over ROS 2. Start it with ./run.sh [--headless] [--shots] [--clip NAME] [--record]

ROS 2 in:   /cmd_vel       geometry_msgs/Twist  (stops if nothing arrives for 0.5 s)
            /arm_command   sensor_msgs/JointState  names and wanted positions (rad; Joint7_1, Joint7_2: m). Moves there at a calm speed
Services:   /pause         std_srvs/SetBool   stops and starts the time, like the Pause and Play buttons
            /reset         std_srvs/Trigger   puts the robot back at `home` on its feet, such as after a fall. Needs the time running
ROS 2 out:  /clock, /odom, /tf (odom -> base_link, odom -> base_footprint), /joint_states      50 Hz, sim time
            /front_cam/image_raw, /front_cam/camera_info               5 Hz
            /points, /tf_static (base_link -> lidar)                   10 Hz, only with --lidar
            /front_cam/depth                                          5 Hz, for finding boxes and for seeing obstacles
With --test: /test/boxes (String, JSON {"box_red": [x, y, z, degrees] or null}) moves or removes boxes (also crate_1 and crate_2) while it runs, and /truth/boxes and /truth/hand
            (String, JSON) say where things really are. Only test scripts may read /truth: the robot has to find the boxes with its cameras.
/odom is the simulator's true pose, so nothing drifts yet.

Two walking policies take turns (go2_policy.py): one on the floors, one on the ramp and just before it. The arm starts folded; its motors hold it wherever it was sent.
Neither of them is told the ground's height. Older policies (--policy) may need it: then this script measures it with rays, which a real robot can't do.
"""
import argparse
import ctypes
import fcntl
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

ctypes.CDLL(None).prctl(1, signal.SIGKILL)     # ends with the script that started it, so that no second simulator is left running (Issue 5)
(Path(__file__).resolve().parent.parent / "runs").mkdir(exist_ok=True)
only_one = open(Path(__file__).resolve().parent.parent / "runs/sim.lock", "w")       # locked here and not in run.sh: there, Isaac Sim's helper programs kept the lock
try:
    fcntl.flock(only_one, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("[sim] a simulator is already running. Two at once would mix up every test.")

from isaacsim import SimulationApp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--shots", action="store_true", help="save a picture of the robot every 4 s of sim time in runs/shots")
ap.add_argument("--record", action="store_true", help="save the path, command and ground heights the policy gets, 5 times a second, in runs/record.jsonl")
ap.add_argument("--record-all", metavar="FILE", help="for finding faults: save every policy step (50 a second), with speeds and motor targets, in runs/FILE")
ap.add_argument("--clip", metavar="NAME", help="save a picture of every frame (20 per second of sim time) and the robot's place in runs/clips/NAME; scripts/make_clips.sh makes videos")
ap.add_argument("--camera", type=float, nargs=3, default=[-1.2, -2.6, 1.3], help="with --shots or --clip: where the camera is, seen from the robot (m)")
ap.add_argument("--follow", action="store_true", help="the camera in the window stays behind the robot (to look around freely: choose Perspective in the viewport's camera menu)")
ap.add_argument("--video", action="store_true", help="publish the view from behind the robot as /follow_cam/image_raw (1280x720, 20 per second), also without a window, for scripts/video.py")
ap.add_argument("--payload", type=float, default=0.0, metavar="KG", help="for testing: a small box of this weight, fixed in the gripper")
ap.add_argument("--lidar", action="store_true", help="put a 3D lidar (Ouster OS0) on the head and publish /points, for mapping")
ap.add_argument("--arm", action="store_true", help="no longer needed: the front camera always measures depth now, for picking and for Nav2")
ap.add_argument("--test", action="store_true", help="tests may move the boxes (/test/boxes) and see the truth (/truth/...)")
ap.add_argument("--start", type=float, nargs="+", metavar="N", help="X Y DEGREES [HEIGHT OF THE FLOOR, 3.3 is upstairs]: start here on the ground floor instead of at home")
ap.add_argument("--policy", type=Path, help="this policy.npz everywhere, instead of one for the floors and one for the ramp")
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
import yaml  # noqa: E402
from geometry_msgs.msg import TransformStamped, Twist  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from rclpy.time import Time  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import SetBool, Trigger  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from go2_policy import FLAT, LEGS, MOE, STAND, Go2Policy, rotation, SafeToStop  # noqa: E402
from ground_rays import ground_height, hide_edges  # noqa: E402

BOXES = ["box_red", "box_green", "box_blue", "box_yellow"]
CRATES, CRATE = ["crate_1", "crate_2"], (0.4, 0.4, 0.8)       # with --test: things in the way that no map knows (m), far below the floor until /test/boxes places them
THINGS = BOXES + CRATES
ROBOT = "/World/robot/go2/"
BODY = ROBOT + "base"
FOLDED = {"Joint2": -1.5, "Joint3": 1.5}       # arm joints that are not at 0 when folded (as in build_robot.py)
ARM_SPEED, GRIPPER_SPEED = 0.5, 0.02           # rad/s, m/s
LIMIT = np.array([1.0, 0.4, 0.5], np.float32)  # vx, vy (m/s), turn (rad/s). With the arm on it can fall when turning at 0.8 or more
BACK = -0.5                                    # m/s. Stopping hard from 0.8 backwards, it fell over
PHYSICS_DT, FRAME_DT = 1 / 200, 1 / 20         # physics step, sim time per rendered frame
CAM_EVERY = 4                                  # one image every 4 frames = 5 Hz
LEANS = math.cos(math.radians(6))                # standing, it normally leans by 1 to 3 degrees
RAMP_NEAR, RAMP_LEFT = 0.9, 1.2                # the ramp's policy takes over this far before the ramp's foot or top, and the floor's this far after it (m)
LIDAR_AT = (0.24, 0.0, 0.12)                   # foot of the lidar: on the head, seen from the body (m). It adds no weight to the robot

if not omni.usd.get_context().open_stage(str(ROOT / "worlds/warehouse.usda")):
    print("[sim] could not open worlds/warehouse.usda: run scripts/build_world.py first", flush=True)
    os._exit(1)
for _ in range(20):
    app.update()


def camera_graph(name, prim, depth=False, size=(640, 480), every=CAM_EVERY):
    """Publishes a camera's pictures as /NAME/image_raw and /NAME/camera_info, and with depth also /NAME/depth (metres along the view, 32FC1)."""
    keys, outputs = og.Controller.Keys, ("rgb", "info", "depth") if depth else ("rgb", "info")
    og.Controller.edit({"graph_path": f"/World/ROS2_{name}", "evaluator_name": "execution"}, {
        keys.CREATE_NODES: [
            ("tick", "omni.graph.action.OnPlaybackTick"),
            ("rp", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("rgb", "isaacsim.ros2.bridge.ROS2CameraHelper"),
            ("info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ] + ([("depth", "isaacsim.ros2.bridge.ROS2CameraHelper")] if depth else []),
        keys.CONNECT: [("tick.outputs:tick", "rp.inputs:execIn")] + [
            c for n in outputs for c in (
                ("rp.outputs:execOut", f"{n}.inputs:execIn"),
                ("rp.outputs:renderProductPath", f"{n}.inputs:renderProductPath"))],
        keys.SET_VALUES: [
            ("rp.inputs:cameraPrim", [usdrt.Sdf.Path(prim)]),
            ("rp.inputs:width", size[0]), ("rp.inputs:height", size[1]),
            ("rgb.inputs:type", "rgb"), ("rgb.inputs:topicName", f"{name}/image_raw"),
            ("info.inputs:topicName", f"{name}/camera_info"),
        ] + ([("depth.inputs:type", "depth"), ("depth.inputs:topicName", f"{name}/depth")] if depth else []) + [v for n in outputs for v in (
            (f"{n}.inputs:frameId", name), (f"{n}.inputs:frameSkipCount", every - 1))],
    })


def add_lidar():
    """Ouster OS0: 128 beams from 45 degrees down to 45 up, 512 directions, 10 turns a second. Every point carries its own time,
    because the robot moves during a turn. Returns the sensor and where its middle is, seen from the body."""
    from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor
    lidar = Lidar.create(f"{BODY}/lidar", usd_path=str(ROOT / "assets/nvidia/Isaac/Sensors/Ouster/OS0/OS0.usd"),
                         variant="OS0_REV7_128ch10hz512res", translations=[list(LIDAR_AT)])
    sensor = LidarSensor(lidar, annotators=[])
    keys = og.Controller.Keys
    og.Controller.edit({"graph_path": "/World/ROS2_lidar", "evaluator_name": "execution"}, {
        keys.CREATE_NODES: [
            ("tick", "omni.graph.action.OnPlaybackTick"),
            ("once", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
            ("fields", "isaacsim.ros2.bridge.ROS2RtxLidarPointCloudConfig"),
            ("points", "isaacsim.ros2.bridge.ROS2RtxLidarHelper"),
        ],
        keys.SET_VALUES: [
            ("fields.inputs:outputTimestamp", True),
            ("points.inputs:type", "point_cloud"), ("points.inputs:topicName", "points"), ("points.inputs:frameId", "lidar"),
            ("points.inputs:renderProductPath", str(sensor.render_product.GetPath())),
        ],
        keys.CONNECT: [("tick.outputs:tick", "once.inputs:execIn"), ("once.outputs:step", "points.inputs:execIn"),
                       ("fields.outputs:selectedMetadata", "points.inputs:selectedMetadata")],
    })
    stage, cache = omni.usd.get_context().get_stage(), UsdGeom.XformCache()
    place = [cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p)) for p in (lidar.paths[0], BODY)]
    at = [float(v) for v in (place[0] * place[1].GetInverse()).ExtractTranslation()]
    print(f"[sim] lidar {[round(v, 3) for v in at]} m from the middle of the body", flush=True)
    return sensor, at


class Bridge:
    """ROS 2 side: receives /cmd_vel, publishes the robot's state."""

    def __init__(self, lidar_at=None):
        rclpy.init()
        self.node = rclpy.create_node("go2_sim")
        self.cmd, self.cmd_time = np.zeros(3, np.float32), -1e9
        self.safe = SafeToStop()
        self.arm = {}                              # wanted arm positions, by joint name
        self.node.create_subscription(Twist, "cmd_vel", self.on_cmd, 1)       # only the newest counts
        self.node.create_subscription(JointState, "arm_command", self.on_arm, 10)
        self.node.create_service(SetBool, "pause", self.on_pause)
        self.node.create_service(Trigger, "reset", self.on_reset)
        self.again = False                         # put the robot back at the next physics step
        self.clock = self.node.create_publisher(Clock, "clock", 10)
        self.odom = self.node.create_publisher(Odometry, "odom", 10)
        self.tf = self.node.create_publisher(TFMessage, "tf", 10)
        self.joints = self.node.create_publisher(JointState, "joint_states", 10)
        if lidar_at:
            t = TransformStamped()
            t.header.frame_id, t.child_frame_id = "base_link", "lidar"
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = lidar_at
            self.fixed = self.node.create_publisher(TFMessage, "tf_static", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.fixed.publish(TFMessage(transforms=[t]))

    def start_test(self):
        self.boxes, self.moves = None, {}
        self.node.create_subscription(String, "/test/boxes", lambda m: self.moves.update(json.loads(m.data)), 10)
        self.truth = {n: self.node.create_publisher(String, f"/truth/{n}", 10) for n in ("boxes", "hand")}

    def test(self, publish):
        """Moves boxes as told, and says where everything really is."""
        if self.boxes is None:
            view = SimulationManager.get_physics_simulation_view()
            self.boxes = view.create_rigid_body_view(["/World/pick/" + n for n in THINGS])
            self.hand = view.create_rigid_body_view(ROBOT + "arm_Link6")
        if self.moves:
            at, device = self.boxes.get_transforms().numpy(), self.boxes.get_transforms().device
            for name, to in self.moves.items():
                a = math.radians(to[3]) / 2 if to else 0
                at[THINGS.index(name)] = [*to[:3], 0, 0, math.sin(a), math.cos(a)] if to else [0, 60 + THINGS.index(name), -50, 0, 0, 0, 1]
            every = wp.array(np.arange(len(THINGS)), dtype=wp.uint32, device=device)
            self.boxes.set_transforms(wp.array(at, dtype=wp.float32, device=device), every)
            self.boxes.set_velocities(wp.zeros((len(THINGS), 6), dtype=wp.float32, device=device), every)
            self.moves = {}
        if publish:
            self.truth["boxes"].publish(String(data=json.dumps(dict(zip(THINGS, self.boxes.get_transforms().numpy().round(4).tolist())))))
            self.truth["hand"].publish(String(data=json.dumps(self.hand.get_transforms().numpy()[0].round(4).tolist())))

    def on_cmd(self, m):
        self.cmd = self.safe(np.clip(np.array([m.linear.x, m.linear.y, m.angular.z], np.float32), (BACK, *-LIMIT[1:]), LIMIT))
        self.cmd_time = time.time()

    def on_pause(self, request, answer):
        """The same as the Pause and Play buttons: the brain stops the time while Qwen thinks."""
        timeline = omni.timeline.get_timeline_interface()
        timeline.pause() if request.data else timeline.play()
        answer.success = True
        return answer

    def on_reset(self, request, answer):
        self.again, self.cmd_time, self.arm = True, -1e9, {}
        answer.success = True
        return answer

    def on_arm(self, m):
        known = {n: p for n, p in zip(m.name, m.position) if n.startswith("Joint") and math.isfinite(p)}
        if len(known) < len(m.name) or len(m.name) != len(m.position):
            print("[sim] /arm_command: ignored names or positions that are not the arm's:", list(m.name), flush=True)
        self.arm.update(known)

    def command(self, creep=True):
        if time.time() - self.cmd_time > 0.5:
            return np.zeros(3, np.float32)
        vx, vy, turn = self.cmd
        if creep and abs(turn) > 0.05 and math.hypot(vx, vy) < 0.1:
            # Turning on the spot. The ramp's policy ignores slow right turns and swings up to 1 m wide in fast ones; measured best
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
        # For Nav2: the same place on its flat map, upright and at height 0. Seen from the tilted body, a route 3.3 m below shifts by up to 0.7 m
        flat, yaw = TransformStamped(), math.atan2(2 * (float(quat[3]) * float(quat[2]) + float(quat[0]) * float(quat[1])),
                                                   1 - 2 * (float(quat[1])**2 + float(quat[2])**2))
        flat.header.stamp, flat.header.frame_id, flat.child_frame_id = stamp, "odom", "base_footprint"
        flat.transform.translation.x, flat.transform.translation.y = float(pos[0]), float(pos[1])
        flat.transform.rotation.z, flat.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf.publish(TFMessage(transforms=[tf, flat]))
        js = JointState(name=names, position=q.tolist(), velocity=qd.tolist())
        js.header.stamp = stamp
        self.joints.publish(js)


class Robot:
    """Runs before every 5 ms physics step: policy at 50 Hz, motor torques at 200 Hz."""

    def __init__(self, bridge):
        self.bridge, self.art, self.n, self.fell, self.stand_until = bridge, None, 0, False, 100
        self.policies = {where: Go2Policy(1, self.look, args.policy or file) for where, file in (("floor", FLAT), ("ramp", MOE))}
        self.idle, self.leaning, self.steps, self.way = 0, 0, 0, -1               # standing for so many steps of the policy; see steady()
        self.where, self.target, self.seen = "floor", STAND[None].copy(), None
        s = yaml.safe_load((ROOT / "config/layout.yaml").read_text())["stairs"]
        (x, y), self.ramp_x = s["at"], s["at"][0]
        self.ramp_y = y + s["flight_1"][0] - 0.1, y + s["flight_2"][1] + 0.1
        self.record = open(ROOT / "runs/record.jsonl", "w") if args.record else None
        self.record_all = open(ROOT / "runs" / args.record_all, "w") if args.record_all else None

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
        self.arm_ids = [i for i, name in enumerate(self.names) if name.startswith("Joint")]
        self.limits, self.art = art.get_dof_limits().numpy()[0], art
        self.put_back()       # start cleanly: the model file has straight legs, so the floor has already pushed the robot by now
        print(f"[sim] robot ready: {len(self.names)} joints, {art.get_masses().numpy().sum():.1f} kg, physics on {dev}", flush=True)
        return True

    def choose(self, x, y):
        """The policy for this spot. Two distances, so that it doesn't change back and forth on the border."""
        near = self.ramp_y[0] < y < self.ramp_y[1] and x < self.ramp_x + (RAMP_LEFT if self.where == "ramp" else RAMP_NEAR)
        where = "ramp" if near else "floor"
        if where != self.where:
            self.where, self.policies[where].last = where, np.zeros((1, 12), np.float32)
            print(f"[sim] walking policy for the {where}", flush=True)
        return self.policies[where]

    def steady(self, cmd, up):
        """The floor's policy stands so still that it takes no step when its feet are badly placed: it slowly sinks to one side and can't get up.
        So when it has stood for 1 s and leans, it takes a few steps, forward and back in turns. Also when a slow command doesn't make it step."""
        self.idle = 0 if np.abs(cmd).max() > 0.01 else self.idle + 1
        slow = math.hypot(*cmd[:2]) < 0.35 and abs(cmd[2]) < 0.45
        self.leaning = self.leaning + 1 if slow and up < LEANS else 0
        if self.where == "floor" and self.steps == 0 and up < LEANS and (self.idle > 50 or self.leaning > 15):
            self.steps, self.way = 30, -self.way
        if not slow or self.steps == 0:
            self.steps = 0
            return cmd
        self.steps -= 1
        return np.array([0.3 * self.way, 0.0, 0.0], np.float32)

    def put_back(self):
        """At the start place, standing, arm folded, nothing moving."""
        art, dev = self.art, self.device
        q = np.zeros((1, len(self.names)), np.float32)
        q[:, self.legs] = STAND
        for j, a in FOLDED.items():
            q[0, self.names.index(j)] = a
        art.set_root_transforms(wp.array(START, dtype=wp.float32, device=dev), self.index)
        art.set_root_velocities(wp.zeros((1, 6), dtype=wp.float32, device=dev), self.index)
        art.set_dof_positions(wp.array(q, dtype=wp.float32, device=dev), self.index)
        art.set_dof_velocities(wp.zeros(q.shape, dtype=wp.float32, device=dev), self.index)
        self.hold = q.copy()                                     # where the motors keep each joint
        art.set_dof_position_targets(wp.array(q, dtype=wp.float32, device=dev), self.index)
        self.target, self.stand_until = STAND[None].copy(), self.n + 100
        for policy in self.policies.values():
            policy.last = np.zeros((1, 12), np.float32)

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
        if self.bridge.again:
            self.bridge.again = False
            self.put_back()
            print("[sim] robot put back at its start", flush=True)
            return
        if args.test:
            self.bridge.test(publish=self.n % 20 == 0)
        art = self.art
        q, qd = art.get_dof_positions().numpy(), art.get_dof_velocities().numpy()
        if self.n % 4 == 0:
            root, vel = art.get_root_transforms().numpy(), art.get_root_velocities().numpy()
            R = rotation(root[:, 3:7])[0]
            if self.n >= self.stand_until:  # hold the standing pose for the first 0.5 s
                policy = self.choose(*root[0, :2])
                cmd = self.steady(self.bridge.command(creep=self.where == "ramp" or args.policy), R[2, 2])
                self.target = policy.act(root, vel, q[:, self.legs], qd[:, self.legs], cmd[None])
                if self.record_all:
                    g = self.seen[0] if self.seen is not None else np.zeros(1)          # the floor's policy doesn't look at the ground
                    self.record_all.write(json.dumps({
                        "t": self.n * PHYSICS_DT, "wall": time.time(), "cmd": cmd.tolist(), "pose": root[0].tolist(), "vel": vel[0].tolist(),
                        "policy": self.where, "q": q[0].tolist(), "qd": qd[0].tolist(), "target": self.target[0].tolist(), "ground": [float(g.min()), float(g.max())]}) + "\n")
                    self.record_all.flush()
            if self.record and self.seen is not None and self.n % 40 == 0:
                self.record.write(json.dumps({"t": self.n * PHYSICS_DT, "pose": root[0].tolist(), "cmd": self.bridge.command().tolist(),
                                              "q": q[0, self.legs].tolist(), "seen": self.seen[0].round(3).tolist()}) + "\n")
                self.record.flush()
            self.bridge.publish(SimulationManager.get_simulation_time(), root[0, :3], root[0, 3:7], R.T @ vel[0, :3], R.T @ vel[0, 3:6],
                                self.names, q[0], qd[0])
            fell = bool(R[2, 2] < 0.5)
            if fell and not self.fell:
                print("[sim] ROBOT FELL. Put it back:  ros2 service call /reset std_srvs/srv/Trigger", flush=True)
            self.fell = fell
        if self.bridge.arm and self.n % 4 == 0:
            for i in self.arm_ids:
                name = self.names[i]
                if name in self.bridge.arm:
                    step = (GRIPPER_SPEED if name.startswith("Joint7") else ARM_SPEED) * 4 * PHYSICS_DT
                    self.hold[0, i] += np.clip(np.clip(self.bridge.arm[name], *self.limits[i]) - self.hold[0, i], -step, step)
            art.set_dof_position_targets(wp.array(self.hold, dtype=wp.float32, device=self.device), self.index)
        tau = np.zeros((1, len(self.names)), np.float32)
        tau[:, self.legs] = self.policies[self.where].torque(self.target, q[:, self.legs], qd[:, self.legs])
        art.set_dof_actuation_forces(wp.array(tau, dtype=wp.float32, device=self.device), self.index)
        self.n += 1


from pxr import UsdGeom  # noqa: E402
at = UsdGeom.XformCache().GetLocalToWorldTransform(omni.usd.get_context().get_stage().GetPrimAtPath(BODY))
turn = at.ExtractRotationQuat()
START = np.array([[*at.ExtractTranslation(), *turn.GetImaginary(), turn.GetReal()]], np.float32)
if args.start:
    a = math.radians(args.start[2]) / 2
    START = np.array([[*args.start[:2], START[0, 2] + sum(args.start[3:]), 0, 0, math.sin(a), math.cos(a)]], np.float32)
if args.payload:                               # the box's weight becomes part of the hand; the green box is only for looks
    from pxr import Gf, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    m, at = UsdPhysics.MassAPI(stage.GetPrimAtPath(ROBOT + "arm_Link6")), np.array([0, 0, 0.095])
    kg, c, axes = m.GetMassAttr().Get(), np.array(m.GetCenterOfMassAttr().Get(), float), m.GetPrincipalAxesAttr().Get()
    P = np.array(Gf.Matrix3d(Gf.Quatd(axes))).T
    both, size = kg + args.payload, np.array([0.08, 0.05, 0.08])
    com = (kg * c + args.payload * at) / both
    shift = lambda mass, d: mass * (d @ d * np.eye(3) - np.outer(d, d))
    inertia = P @ np.diag(np.array(m.GetDiagonalInertiaAttr().Get(), float)) @ P.T + shift(kg, c - com) \
        + args.payload / 12 * np.diag((size**2).sum() - size**2) + shift(args.payload, at - com)
    w, V = np.linalg.eigh(inertia)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    m.GetMassAttr().Set(float(both))
    m.GetCenterOfMassAttr().Set(Gf.Vec3f(*map(float, com)))
    m.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, w)))
    m.GetPrincipalAxesAttr().Set(Gf.Quatf(Gf.Matrix3d(*V.T.ravel().tolist()).ExtractRotation().GetQuat()))
    held = UsdGeom.Cube.Define(stage, ROBOT + "arm_Link6/held_box")
    held.CreateSizeAttr(1.0)
    held.AddTranslateOp().Set(Gf.Vec3d(*at.tolist()))
    held.AddScaleOp().Set(Gf.Vec3f(*size.tolist()))
    held.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.6, 0.1)])
if args.test:
    from pxr import Gf, PhysxSchema, UsdPhysics
    for k, name in enumerate(CRATES):
        crate = UsdGeom.Cube.Define(omni.usd.get_context().get_stage(), "/World/pick/" + name)
        crate.CreateSizeAttr(1.0)
        crate.AddTranslateOp().Set(Gf.Vec3d(0, 70 + k, -50))
        crate.AddOrientOp().Set(Gf.Quatf(1))
        crate.AddScaleOp().Set(Gf.Vec3f(*CRATE))
        crate.CreateDisplayColorAttr([Gf.Vec3f(0.75, 0.3, 0.05)])
        UsdPhysics.CollisionAPI.Apply(crate.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(crate.GetPrim())
        UsdPhysics.MassAPI.Apply(crate.GetPrim()).CreateMassAttr(40.0)
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(crate.GetPrim())
        body.CreateDisableGravityAttr(True)
        body.CreateLinearDampingAttr(20.0)
        body.CreateAngularDampingAttr(20.0)
camera_graph("front_cam", f"{BODY}/front_cam", depth=True)
lidar, lidar_at = add_lidar() if args.lidar else (None, None)   # `lidar` is kept: it stops when Python throws it away
bridge = Bridge(lidar_at)
if args.test:
    bridge.start_test()
robot = Robot(bridge)
carb.settings.get_settings().set("/persistent/simulation/minFrameRate", 4)  # allow 10 physics steps per frame
SimulationManager.setup_simulation(dt=PHYSICS_DT)
callback = SimulationManager.register_callback(robot.step, event=SimulationEvent.PHYSICS_PRE_STEP)
RenderingManager.set_dt(FRAME_DT)
if args.shots or args.clip:
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from pxr import Gf
    folder = ROOT / "runs/clips" / args.clip if args.clip else ROOT / "runs/shots"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("shot_*.png"):
        old.unlink()
    places, every = open(folder / "places.csv", "w"), round(FRAME_DT / PHYSICS_DT) if args.clip else 800
    chase = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), "/World/chase_cam")
    chase.CreateFocalLengthAttr(16.0)
    chase_pose, shot = chase.AddTransformOp(), 0
    get_active_viewport().camera_path = "/World/chase_cam"
if args.follow or args.video:
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf
    follow = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), "/World/follow_cam")
    follow.CreateFocalLengthAttr(16.0)
    follow_pose, eye = follow.AddTransformOp(), None
    if args.follow:
        get_active_viewport().camera_path = "/World/follow_cam"
    if args.video:
        camera_graph("follow_cam", "/World/follow_cam", size=(1280, 720), every=1)
omni.timeline.get_timeline_interface().play()
print("[sim] playing", flush=True)
try:
    while app.is_running() and rclpy.ok():
        for _ in range(20):                            # everything that has come in. One message per frame was too few: they queued up, and the robot obeyed old commands
            rclpy.spin_once(bridge.node, timeout_sec=0)
        app.update()
        if not omni.timeline.get_timeline_interface().is_playing():
            time.sleep(0.05)                       # paused: leave the computer to Qwen
        if (args.shots or args.clip) and robot.art is not None:
            x, y, z = robot.art.get_root_transforms().numpy()[0, :3].tolist()
            chase_pose.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(x + args.camera[0], y + args.camera[1], z + args.camera[2]), Gf.Vec3d(x, y, z), Gf.Vec3d(0, 0, 1)).GetInverse())
            if robot.n >= shot * every:
                capture_viewport_to_file(get_active_viewport(), str(folder / f"shot_{shot:05d}.png"))
                print(shot, round(robot.n * PHYSICS_DT, 2), round(x, 3), round(y, 3), round(z, 3), sep=",", file=places, flush=True)
                shot += 1
        if (args.follow or args.video) and robot.art is not None:
            root = robot.art.get_root_transforms().numpy()
            at, ahead = root[0, :3].astype(float), rotation(root[:, 3:7])[0][:, 0]
            want = at + np.array([-2.4 * ahead[0], -2.4 * ahead[1], 1.3])            # behind and above, gliding there so that it doesn't shake
            eye = want if eye is None else eye + 0.08 * (want - eye)
            follow_pose.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()), Gf.Vec3d(*(at + (0, 0, 0.1)).tolist()), Gf.Vec3d(0, 0, 1)).GetInverse())
except KeyboardInterrupt:
    pass
sys.stdout.flush()
os._exit(0)  # Kit can hang on a normal close after a headless run
