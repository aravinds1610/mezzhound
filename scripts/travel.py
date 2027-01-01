"""Drive to any named place on either floor. Travel().go("rack_U1") is what the brain's go_to skill and scripts/go_to.py use.

Same floor: Nav2 drives. Other floor: Nav2 to the ramp, along the ramp by fixed points (Nav2's flat maps have no ramp), the other floor's
map is loaded on the landing, and Nav2 drives on. Needs the simulator and launch/nav.launch.py."""
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateThroughPoses
from nav2_msgs.srv import LoadMap
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as Route
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import Trigger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from places import PLACES, way_to  # noqa: E402

NEAR, ANGLE = 0.25, 20.0                     # reached: this close (m) and turned this well (degrees), once it stands still
NAV_TIME, RAMP_TIME = 150.0, 120.0           # longest time for one Nav2 drive and for the ramp (s of robot time)
BODY = 0.33                                  # the robot's middle above its feet
LEVEL = {"ground": 0.0, "upper": 3.3}
UP_Y, DOWN_Y, TURN_X, LANDING, END_X = 4.75, 6.25, -5.3, -4.1, 3.6                                     # middle of the lower and upper flight; where the turn begins; where the slopes meet the landing; off the ramp
half = np.linspace(-math.pi / 2, math.pi / 2, 40)                                        # the landing: half a circle, clear of both railings
MIDDLE = (UP_Y + DOWN_Y) / 2
WAY_UP = np.concatenate([np.column_stack([np.arange(END_X, TURN_X, -0.05), np.full(len(np.arange(END_X, TURN_X, -0.05)), UP_Y)]),
                         np.column_stack([TURN_X - (DOWN_Y - MIDDLE) * np.cos(half), MIDDLE + (DOWN_Y - MIDDLE) * np.sin(half)]),
                         np.column_stack([np.arange(TURN_X, END_X, 0.05), np.full(len(np.arange(TURN_X, END_X, 0.05)), DOWN_Y)])])
RAMP = {"upper": WAY_UP, "ground": WAY_UP[::-1]}                                         # the way over the ramp to that floor
FOOT = {"ground": "stairs_bottom", "upper": "stairs_top"}
SPEED, SLOPE, TURN, AHEAD, NEXT = 0.6, 0.8, 0.5, 0.6, 0.15                                         # on the ramp: speed on the landing and on the slopes (slower, the robot nearly stalls and rears up), fastest turn, aim this far ahead, done this far before the end

wrap = lambda a: math.atan2(math.sin(a), math.cos(a))
clip = lambda v, a: max(-a, min(a, v))


class Failed(Exception):
    """The trip can't go on; the text says why."""


@dataclass
class Trip:
    success: bool
    text: str
    off: float = math.nan                    # metres and degrees beside the place at the end
    degrees: float = math.nan
    seconds: float = 0.0
    trail: list = field(default_factory=list)        # (floor or "ramp", x, y, heading), 50 a second
    routes: list = field(default_factory=list)       # Nav2's routes, each an array of x, y


class Travel:
    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        self.node, self.executor = rclpy.create_node("travel"), SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.now, self.trail, self.routes, self.where, self.map_level, self.cancelled = {}, [], [], None, None, None
        node, kept = self.node, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(Odometry, "odom", self.on_odom, 50)
        node.create_subscription(Route, "plan", lambda m: self.routes.append(np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses])), 10)
        node.create_subscription(OccupancyGrid, "map", self.on_map, kept)
        self.wheel = node.create_publisher(Twist, "cmd_vel", 10)
        self.nav = ActionClient(node, NavigateThroughPoses, "navigate_through_poses")
        self.active = node.create_client(Trigger, "lifecycle_manager/is_active")
        self.load = node.create_client(LoadMap, "map_server/load_map")

    # ---- what comes in
    def on_odom(self, m):
        p, o, t = m.pose.pose.position, m.pose.pose.orientation, m.header.stamp
        self.now = dict(t=t.sec + t.nanosec * 1e-9, x=p.x, y=p.y, z=p.z, up=1 - 2 * (o.x**2 + o.y**2), wall=time.time(),
                        yaw=math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y**2 + o.z**2)))
        self.trail.append((self.where or self.floor(), p.x, p.y, self.now["yaw"]))

    def on_map(self, m):
        """Which floor's map is this? At x -2, y 9 the ground floor is free, and the upper floor's map knows nothing (it ends at x 1)."""
        i = m.info
        cell = m.data[int((9.0 - i.origin.position.y) / i.resolution) * i.width + int((-2.0 - i.origin.position.x) / i.resolution)]
        self.map_level = "ground" if cell == 0 else "upper"

    def floor(self):
        z = self.now["z"] - BODY
        return "ground" if z < 0.3 else "upper" if z > 3.0 else "ramp"

    def wait(self, seconds=0.05):
        """Lets messages in, and stops everything if the robot fell, the simulator is gone or somebody cancelled."""
        self.executor.spin_once(timeout_sec=seconds)
        if self.now.get("up", 1) < 0.5:
            raise Failed("the robot fell")
        if self.now and time.time() - self.now["wall"] > 10:
            raise Failed("the simulator stopped sending /odom")
        if self.cancelled is not None and self.cancelled.is_set():
            raise Failed("cancelled")

    def wait_for(self, done, seconds, what):
        end = time.time() + seconds
        while not done():
            self.wait()
            if time.time() > end:
                raise Failed(what)

    def ask(self, client, request, seconds, what):
        self.wait_for(client.service_is_ready, seconds, what)
        answer = client.call_async(request)
        self.wait_for(answer.done, seconds, what)
        return answer.result()

    # ---- the parts of a trip
    def ready(self):
        self.wait_for(lambda: self.now, 8, "no /odom: is the simulator running?")
        end = time.time() + 40
        while not (self.nav.server_is_ready() and self.ask(self.active, Trigger.Request(), 15, "Nav2 is not running (launch/nav.launch.py)").success):
            self.wait(0.2)
            if time.time() > end:
                raise Failed("Nav2 did not start")

    def use_map(self, floor):
        if self.map_level != floor:
            answer = self.ask(self.load, LoadMap.Request(map_url=str(ROOT / f"maps/{floor}.yaml")), 10, "the map server does not answer")
            if answer.result != LoadMap.Response.RESULT_SUCCESS:
                raise Failed(f"could not load the map of the {floor} floor")
            self.wait_for(lambda: self.map_level == floor, 10, f"the map of the {floor} floor did not arrive")

    def drive(self, floor, place):
        """Nav2 to a place on this floor."""
        sent = self.nav.send_goal_async(NavigateThroughPoses.Goal(poses=way_to(floor, place)))
        self.wait_for(sent.done, 10, "Nav2 does not answer")
        goal = sent.result()
        if not goal.accepted:
            raise Failed(f"Nav2 refused the way to {place}")
        result, start = goal.get_result_async(), self.now["t"]
        try:
            while not result.done():
                self.wait()
                if self.now["t"] - start > NAV_TIME:
                    raise Failed(f"{place} not reached in {NAV_TIME:.0f} s")
        except Failed:
            stop = goal.cancel_goal_async()
            end = time.time() + 3
            while not stop.done() and time.time() < end:
                self.executor.spin_once(timeout_sec=0.05)
            raise
        if result.result().status != GoalStatus.STATUS_SUCCEEDED:
            raise Failed(f"Nav2 found no way to {place}")

    def steer(self, forward, turn):
        m = Twist()
        m.linear.x, m.angular.z = float(forward), float(turn)
        self.wheel.publish(m)

    def on_ramp(self, to):
        """Where on the way over the ramp to the floor `to` the robot stands: (number of the point, metres beside it, radians turned away from it)."""
        way = RAMP[to]
        beside = np.hypot(way[:, 0] - self.now["x"], way[:, 1] - self.now["y"])
        at = int(beside.argmin())
        a, b = way[max(at - 1, 0)], way[min(at + 1, len(way) - 1)]
        return at, float(beside[at]), abs(wrap(math.atan2(b[1] - a[1], b[0] - a[0]) - self.now["yaw"]))

    def off_the_ramp(self):
        """After a stop on the ramp: walks on the way it faces, as there is no room to turn around. Returns the floor it gets to."""
        to = min(RAMP, key=lambda floor: self.on_ramp(floor)[2])
        at, beside, turned = self.on_ramp(to)
        if beside > 0.35 or turned > math.radians(50):
            raise Failed("the robot stands across the ramp and can't go on by itself")
        self.ramp(to, at)
        return to

    def ramp(self, to, at=0):
        """Up or down the ramp to the floor `to`, always aiming a bit ahead on the way over it. at: the point to start from."""
        way = RAMP[to]
        steps = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(way, axis=0).T))])
        if at == 0 and (abs(self.now["y"] - way[0, 1]) > 0.35 or abs(wrap(self.now["yaw"] - math.pi)) > math.radians(35)):
            raise Failed("not lined up with the ramp")
        start, asked = self.now["t"], False
        self.where = "ramp"
        try:
            while True:
                near = way[at:at + 20]                       # the closest point of the next metre: never jumps to the other flight
                at += int(np.hypot(near[:, 0] - self.now["x"], near[:, 1] - self.now["y"]).argmin())
                if steps[-1] - steps[at] < NEXT:
                    break
                if not asked and self.now["x"] < TURN_X:     # on the landing: the other floor's map, while walking on
                    self.load.call_async(LoadMap.Request(map_url=str(ROOT / f"maps/{to}.yaml")))
                    asked = True
                aim = way[min(int(np.searchsorted(steps, steps[at] + AHEAD)), len(way) - 1)]
                error = wrap(math.atan2(aim[1] - self.now["y"], aim[0] - self.now["x"]) - self.now["yaw"])
                speed = SLOPE if self.now["x"] > LANDING else SPEED
                self.steer(0.3 if abs(error) > 0.6 else speed * (1 - abs(error)), clip(2.0 * error, TURN))
                self.wait()
                if np.hypot(*(way[at] - (self.now["x"], self.now["y"]))) > 0.6 and at > 20:
                    raise Failed("too far from the middle of the ramp")
                if self.now["t"] - start > RAMP_TIME:
                    raise Failed("stuck on the ramp")
            if self.floor() != to:
                raise Failed(f"the ramp did not lead to the {to} floor (height {self.now['z']:.2f} m)")
        except Failed:
            self.steer(0, 0)
            raise
        finally:
            self.where = None
        self.use_map(to)                                     # normally there already

    # ---- the whole trip
    def go(self, place, cancelled=None):
        """Drives to the place and returns a Trip. cancelled: a threading.Event that stops it."""
        self.cancelled, self.trail, self.routes, self.where = cancelled, [], [], None
        self.now = {}                                        # the last trip may be long ago: wait for a fresh position
        goal = next((f for f in PLACES if place in PLACES[f]), None)
        if goal is None:
            return Trip(False, f"there is no place called {place}")
        begin = None
        try:
            self.ready()
            begin, here = self.now["t"], self.floor()
            if here == "ramp":
                here = self.off_the_ramp()
            self.use_map(here)
            if here != goal:
                self.drive(here, FOOT[here])
                self.ramp(goal)
            self.drive(goal, place)
            rest = self.now["t"]
            while self.now["t"] - rest < 1.5:                # let it come to rest
                self.wait()
            x, y, deg = PLACES[goal][place]
            off, turned = math.hypot(self.now["x"] - x, self.now["y"] - y), abs(math.degrees(wrap(self.now["yaw"] - math.radians(deg))))
            good = off <= NEAR and turned <= ANGLE
            text = f"arrived at {place} on the {goal} floor" if good else f"stopped {off:.2f} m from {place}, turned {turned:.0f} degrees wrong"
            return Trip(good, text, off, turned, self.now["t"] - begin, self.trail, self.routes)
        except Failed as reason:
            return Trip(False, str(reason), seconds=self.now["t"] - begin if begin else 0.0, trail=self.trail, routes=self.routes)
