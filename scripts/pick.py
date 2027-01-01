"""Pick up a small coloured box: look from a distance, remember where it is, walk in facing the rack, reach out, grip, lift, check.
  ./run.sh --arm     then, standing about 1.5 m in front of a rack:     /usr/bin/python3 scripts/pick.py red

The box's place comes from the front camera alone (find_box.py), the arm's angles from arm_ik.py. /odom tells the robot how far it has walked since it looked.
Close to the rack the camera is below the shelf: the robot then works from memory, and measures by the wall behind the rack how far it
really walked (same_wall.py). Picker().pick("red") is what other code uses."""
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image, JointState

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_ik  # noqa: E402
import find_box  # noqa: E402
import same_wall  # noqa: E402

LOOKS = 10                                       # pictures per look; their median takes out most of the noise
REACH, ROOM = 0.42, 0.22                         # the robot's middle stops this far before the box, but never closer than ROOM to the shelf's edge (m)
RUN_IN, LIFT = 0.12, 0.06                        # the last straight piece to the box, and how far it is lifted (m)
BESIDE, AWAY, PLACE_DOWN = 0.28, 1.0, 45                  # putting down: the robot's middle is this far from the pallet's edge, and afterwards this far (m); the hand points down by this much (degrees)
SPOTS = (0.0, 0.25, -0.25, 0.45, -0.45)          # where along the pallet's edge, seen from its middle; the first free one is used (m)
GRIP_BELOW_TOP = 0.025                           # grips near the top, which keeps the hand clear of the shelf
OPEN, SHUT, GAP = 0.03, 0.0, 0.0173              # finger positions, and the gap between the fingers when they are shut (m)
READY = arm_ik.solve([0.17, 0, 0.50], [1, 0, 0], [0, 1, 0], start=[0, -0.7, 0.9, 0, 0.2, 0])        # hand in front of the chest, high enough for the shelf; also for carrying
SPEED, SLOWEST, COAST = 0.4, 0.24, 0.05          # m/s; slower commands are ignored by the walking policy; it walks on this far after a stop (m)
BODY = 0.32                                      # the body's middle above the floor (m)
FINGERS = ["Joint7_1", "Joint7_2"]
wrap = lambda a: math.atan2(math.sin(a), math.cos(a))
clip = lambda v, a: max(-a, min(a, v))
stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


class Failed(Exception):
    """It can't go on; the text says why, for a person to read."""


class Over(Failed):
    """It can't even walk away: fallen, cancelled, or no simulator."""


@dataclass
class Target:
    box: find_box.Box
    edge: float              # x of the shelf's front edge in front of the box, along `ahead` (m)
    ahead: float             # the direction the robot looked (rad)


def matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Picker:
    def __init__(self, noise=True, drift=0.02, say=lambda text: print("  " + text, flush=True)):
        """noise: make the simulator's perfect depth as bad as a real camera's. drift: and its perfect position as bad as a walking robot's own
        estimate: wrong by up to this share of the way walked, and by half a degree, after every look.
        0.02 is about what a robot gets from its legs alone (assumed)."""
        if not rclpy.ok():
            rclpy.init()
        self.node, self.executor, self.cancelled, self.say = rclpy.create_node("pick"), SingleThreadedExecutor(), None, say
        self.executor.add_node(self.node)
        self.rng = np.random.default_rng() if noise else None
        self.drift, self.wrong, self.fix = drift, None, None               # wrong: (place of the last look, error per metre, angle); fix: what same_wall.py found against it (angle, shift)
        self.t, self.poses, self.q, self.fingers, self.rgb, self.depth, self.want = 0.0, {}, None, None, None, None, None
        self.node.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.node.create_subscription(JointState, "joint_states", self.on_joints, 10)
        self.wheel, self.arm = self.node.create_publisher(Twist, "cmd_vel", 10), self.node.create_publisher(JointState, "arm_command", 10)

    # ---- what comes in
    def on_odom(self, m):
        p, o = m.pose.pose.position, m.pose.pose.orientation
        self.t, self.at, self.R, self.wall = stamp(m), np.array([p.x, p.y, p.z]), matrix(o.x, o.y, o.z, o.w), time.time()
        if self.wrong is not None:
            since, share, angle = self.wrong
            self.at[:2] += share * np.linalg.norm(self.at[:2] - since)
            self.R = arm_ik.turn((0, 0, 1), angle) @ self.R
        if self.fix is not None:
            self.R = arm_ik.turn((0, 0, 1), self.fix[0]) @ self.R
            self.at[:2] += self.fix[1]
        self.yaw = math.atan2(self.R[1, 0], self.R[0, 0])
        self.poses[round(self.t, 3)] = self.at, self.R
        if len(self.poses) > 200:
            self.poses.pop(next(iter(self.poses)))

    def on_joints(self, m):
        now = dict(zip(m.name, m.position))
        self.q, self.fingers = np.array([now[n] for n in arm_ik.NAMES]), np.array([now[n] for n in FINGERS])

    def wait(self, seconds=0.0):
        """Lets messages in for some time of the robot's clock (at least one), and watches over the robot."""
        start = self.t
        while True:
            self.executor.spin_once(timeout_sec=0.05)
            if self.t and self.R[2, 2] < 0.5:
                raise Over("the robot fell")
            if self.t and time.time() - self.wall > 10:
                raise Over("the simulator stopped sending /odom")
            if self.cancelled is not None and self.cancelled.is_set():
                raise Over("cancelled")
            if self.t - start >= seconds:
                return

    def ready(self):
        """Waits for new messages: between two jobs nobody reads them, and the old ones say nothing about now."""
        end, self.t, self.q = time.time() + 15, 0.0, None
        while not (self.t and self.q is not None):
            self.executor.spin_once(timeout_sec=0.1)
            if time.time() > end:
                raise Failed("no position or arm: is the simulator running?")

    # ---- looking
    def look(self, colours=find_box.HUES, on_shelf=True):
        """All boxes on shelves that the camera sees now, as {colour: Target}. The biggest one of each colour. on_shelf False: boxes anywhere, as {colour: Box}."""
        self.wrong = self.fix = None
        color, depth, at, R = self.see()
        if self.drift and self.rng is not None:                  # from here on it only knows its place by its own steps
            self.wrong = at[:2].copy(), self.rng.uniform(-self.drift, self.drift, 2), self.rng.uniform(-0.009, 0.009)
        self.view = self.as_view(color, depth, at, R)
        R_cam, t_cam = self.view.R, self.view.t
        ahead, found = math.atan2(R[1, 0], R[0, 0]), {}
        cloud = find_box.points_of(np.isfinite(depth) & (depth > 0.05) & (depth < 4), depth, R_cam, t_cam)
        to, side = np.array([math.cos(ahead), math.sin(ahead)]), np.array([-math.sin(ahead), math.cos(ahead)])
        for box in find_box.find(color, depth, R_cam, t_cam, colours):
            if box.colour in found:
                continue
            if not on_shelf:
                found[box.colour] = box
                continue
            below = box.middle[2] - find_box.HIGH / 2
            rel = cloud - box.middle
            beam = rel[(np.abs(rel[:, :2] @ side) < 0.15) & (cloud[:, 2] < below - 0.01) & (cloud[:, 2] > below - 0.12) & (rel[:, :2] @ to < 0.05)]
            if len(beam) < 50:
                continue                                                     # it doesn't stand on a shelf
            found[box.colour] = Target(box, float(np.percentile(beam[:, :2] @ to, 20)), ahead)
        return found

    def see(self):
        """What the camera sees while the robot stands still: colour, depth, and the robot's place and directions as it believes them."""
        views, pose = [], None
        self.rgb = self.depth = None
        self.poses.clear()
        eyes = [self.node.create_subscription(Image, f"front_cam/{topic}", lambda m, name=name: setattr(self, name, m), 2)      # only now: pictures are a lot of data
                for topic, name in (("image_raw", "rgb"), ("depth", "depth"))]
        end = self.t + 8.0
        while len(views) < LOOKS:
            self.wait()
            if self.t > end:
                raise Failed("the camera sends no pictures with depth: is the simulator running with --arm?")
            if self.rgb is None or self.depth is None or abs(stamp(self.rgb) - stamp(self.depth)) > 0.001:
                continue
            m, when = self.depth, stamp(self.depth)
            if not self.poses or min(abs(t - when) for t in self.poses) > 0.03:             # where was the robot when it took this?
                continue
            depth = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
            views.append(depth if self.rng is None else find_box.like_a_real_camera(depth, self.rng))
            color = np.frombuffer(bytes(self.rgb.data), np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
            pose = self.poses[min(self.poses, key=lambda t: abs(t - when))]
            self.rgb = self.depth = None
        for eye in eyes:
            self.node.destroy_subscription(eye)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.nanmedian(np.array(views), 0).astype(np.float32)
        return color, depth, *pose

    def as_view(self, color, depth, at, R):
        return same_wall.View(color, depth, R @ find_box.FRONT_CAM[0], at + R @ find_box.FRONT_CAM[1], at[2] - BODY)

    def check_place(self):
        """At the shelf: where does it really stand? By the wall behind the rack, seen now and at the last look."""
        color, depth, at, R = self.see()
        found = same_wall.error(self.view, self.as_view(color, depth, at, R))
        if found is None:
            self.say("the wall behind the rack doesn't tell me where I am, I go by my steps")
            return
        turn, shift, _ = found
        eye = R @ find_box.FRONT_CAM[1]
        self.fix = turn, shift + (eye - arm_ik.turn((0, 0, 1), turn) @ eye)[:2]
        self.wait(0.1)
        self.say(f"by the wall I stand {np.hypot(*shift) * 100:.1f} cm and {math.degrees(abs(turn)):.1f} degrees from where I thought")

    # ---- walking
    def walk_to(self, x, y, yaw, near=0.035, seconds=25.0):
        """Steps to a place nearby in any direction, always facing `yaw`. For the last metres; Nav2 does the long ways."""
        end, goal = self.t + seconds, np.array([x, y])
        for _ in range(6):
            while True:
                error = goal - self.at[:2]
                off, turn = float(np.linalg.norm(error)), wrap(yaw - self.yaw)
                if (off < max(near, COAST) and abs(turn) < 0.06) or self.t > end:
                    break
                c, s = math.cos(self.yaw), math.sin(self.yaw)
                speed = 0.0 if off < max(near, COAST) else max(SLOWEST, min(SPEED, 1.0 * off))
                v = np.array([c * error[0] + s * error[1], -s * error[0] + c * error[1]]) / max(off, 1e-6) * speed
                self.drive(v[0], v[1], clip(1.5 * turn, 0.4))
                self.wait(0.1)                                               # the simulator reads 20 messages a second: faster, and it obeys old ones
            self.drive(0, 0, 0)
            self.wait(1.2)
            if np.linalg.norm(goal - self.at[:2]) < near + 0.02 or self.t > end:
                break
        return float(np.linalg.norm(goal - self.at[:2]))

    def drive(self, vx, vy, turn):
        m = Twist()
        m.linear.x, m.linear.y, m.angular.z = float(vx), float(vy), float(turn)
        self.wheel.publish(m)

    # ---- the arm
    def move(self, q, fingers=None, settle=0.15, seconds=None):
        """All joints at once to these angles; returns when they have arrived or stopped moving."""
        q = np.asarray(q, float)
        self.want = self.want if fingers is None else fingers
        grip = [] if self.want is None else [self.want, -self.want]
        lasts = max(np.abs(q - self.q).max() / 0.5, 0.0 if fingers is None else abs(abs(self.fingers[0]) - fingers) / 0.02) + 0.1
        m = JointState(name=arm_ik.NAMES + (FINGERS if grip else []), position=[float(v) for v in [*q, *grip]])
        end, late, told = self.t + (seconds or lasts), self.t + (seconds or lasts) + 2.0, -1.0
        while self.t < end or (seconds is None and np.abs(q - self.q).max() > 0.04 and self.t < late):
            if self.t - told > 0.1:
                self.arm.publish(m)
                told = self.t
            self.wait(0.02)
        self.wait(settle)

    def along(self, way):
        for q in way:
            self.move(q, settle=0.0)
        self.wait(0.3)

    def from_body(self, point):
        return self.R.T @ (np.asarray(point) - self.at)

    def opening(self):
        """The gap between the fingers (m)."""
        return GAP + float(np.abs(self.fingers).sum())

    def holds_a_box(self):
        return abs(self.opening() - find_box.WIDE) < 0.008

    # ---- the whole pick
    def plan(self, target):
        """Joint angles for: in front of the box, the straight way in, up, and straight back out. Worked out for where the robot stands now."""
        box = target.box
        turn = min((math.radians(box.yaw + k) for k in (0, 180, -180)), key=lambda a: abs(wrap(a - self.yaw)))
        if abs(wrap(turn - self.yaw)) > math.radians(50):
            raise Failed(f"the {box.colour} box stands with its wide side to me, and my gripper does not open that far")
        for down in (10, 0, 20):                                             # degrees the hand points down
            a, d = turn, math.radians(down)
            into = np.array([math.cos(a) * math.cos(d), math.sin(a) * math.cos(d), -math.sin(d)])
            grip = box.middle + [0, 0, find_box.HIGH / 2 - GRIP_BELOW_TOP]
            flat = np.array([math.cos(a), math.sin(a), 0])
            approach, across = self.R.T @ into, self.R.T @ np.array([-math.sin(a), math.cos(a), 0])
            first = self.from_body(grip - RUN_IN * flat)
            before = arm_ik.solve(first, approach, across, start=READY)                       # the nearest solution, without twisting the wrist
            before = arm_ik.solve(first, approach, across, tries=8) if before is None else before
            way_in = None if before is None else arm_ik.straight(before, self.from_body(grip), 8)
            up = None if way_in is None else arm_ik.straight(way_in[-1], self.from_body(grip + [0, 0, LIFT]), 4)
            out = None if up is None else arm_ik.straight(up[-1], self.from_body(grip + [0, 0, LIFT] - RUN_IN * flat), 6)
            if out is None or arm_ik.load_on_joints(way_in[-1], 0.3).max() > 0.9:
                continue
            hand = np.concatenate([arm_ik.hand(q) for q in [*np.linspace(READY, before, 12), *way_in, *up, *out]]) @ self.R.T + self.at
            over = (hand[:, :2] - box.middle[:2]) @ np.array([math.cos(target.ahead), math.sin(target.ahead)]) > target.edge - 0.03
            if not over.any() or hand[over, 2].min() > box.middle[2] - find_box.HIGH / 2 + 0.008:
                return before, way_in, up, out
        raise Failed(f"my arm can't reach the {box.colour} box from here")

    def find(self, colour):
        seen = self.look()
        if colour not in seen:
            raise Failed(f"I see no {colour} box from here" + (f", only {', '.join(seen)}" if seen else ""))
        target = seen[colour]
        self.say(f"{colour} box at {target.box.middle.round(3)}, turned {target.box.yaw:.0f} degrees, {-target.edge * 100:.0f} cm behind the shelf's edge")
        return target

    def stand_before(self, target, distance, near=0.035):
        """Walks to this far before the shelf's edge, in line with the box and facing the rack."""
        quarter = round(target.ahead / (math.pi / 2)) * math.pi / 2                              # racks stand square to the building
        face = quarter if abs(wrap(target.ahead - quarter)) < 0.3 else target.ahead
        to = np.array([math.cos(face), math.sin(face)])
        stop = target.box.middle[:2] + to * (target.edge - distance)
        beside = stop - to * max(0.0, float((stop - self.at[:2]) @ to))
        self.walk_to(*beside, face, near=0.06)                               # first sideways, then straight
        return self.walk_to(*stop, face, near)

    def grip(self, target):
        """From where it stands now. True if a box is between the fingers afterwards, lifted off the shelf."""
        self.move(READY, OPEN)
        before, *_ = self.plan(target)
        self.move(before, settle=0.4)
        before, way_in, up, out = self.plan(target)                          # once more, standing still with the arm stretched
        self.along(way_in)
        self.move(way_in[-1], SHUT, seconds=2.2)
        self.say(f"gripper closed, {self.opening() * 1000:.0f} mm open")
        if not self.holds_a_box():
            self.move(way_in[-1], OPEN, seconds=1.5)
            self.along(way_in[::-1])
            return False
        self.along(up)
        self.along(out)
        return True

    def pick(self, colour, cancelled=None, attempts=3):
        """Returns what happened, as text. Raises Failed."""
        self.cancelled = cancelled
        target = None
        try:
            self.ready()
            self.wait(0.5)
            target = self.find(colour)
            for attempt in range(1, attempts + 1):
                inside = -target.edge                                        # from too near it is above the picture; the further in it lies, the sooner the beam hides it
                closer = min(1.25, max(0.80 - inside, 7 * inside)) + float(find_box.FRONT_CAM[1][0])
                self.stand_before(target, closer, near=0.06)
                target = self.find(colour)                                   # a closer look: less to walk from memory, and it may have been moved
                off = self.stand_before(target, max(ROOM, REACH + target.edge))
                self.say(f"walked in, {off * 100:.0f} cm beside the planned spot")
                self.check_place()
                got = self.grip(target)
                self.stand_before(target, 1.25 + float(find_box.FRONT_CAM[1][0]), near=0.08)          # nearer, Nav2 takes the rack for a wall in its way
                if got and self.holds_a_box():
                    self.move(READY)
                    return f"I have the {colour} box in my gripper" + (f", at attempt {attempt}" if attempt > 1 else "")
                self.say("I had the box but lost it" if got else "nothing the size of a box between my fingers")
                self.move(READY, OPEN)
                if attempt < attempts:
                    target = self.find(colour)
            raise Failed(f"I tried {attempts} times and could not grip the {colour} box")
        except Over:
            raise
        except Failed:                                                       # never stay at the rack: from there Nav2 finds no way
            if target is not None:
                self.stand_before(target, max(1.6, float((target.box.middle[:2] - self.at[:2]) @ [math.cos(target.ahead), math.sin(target.ahead)]) + target.edge), near=0.08)
                self.move(arm_ik.FOLDED, SHUT)
            raise
        finally:
            self.drive(0, 0, 0)


    # ---- putting it down
    def place(self, edge, into, height, cancelled=None):
        """Puts the box down on something low, such as a pallet, on the robot's left. edge: a point on its edge (x, y), into: the direction from there onto it
        (degrees), height: its top (m). These come from the building's plan, like the places for Nav2. Returns what happened. Raises Failed."""
        self.cancelled = cancelled
        try:
            self.wrong = None                                                 # Nav2 brought it here, by the map: the errors since the last look are gone
            self.ready()
            self.wait(0.3)
            if not self.holds_a_box():
                raise Failed("I have no box to put down")
            a = math.radians(into)
            to = np.array([math.cos(a), math.sin(a)])
            along, edge = np.array([-to[1], to[0]]), np.asarray(edge, float)
            taken = [(b.middle[:2] - edge) @ along for b in self.look(on_shelf=False).values()
                     if abs(b.middle[2] - height) < 0.12 and -0.05 < (b.middle[:2] - edge) @ to < 0.4]
            free = [s for s in SPOTS if all(abs(s - t) > 0.2 for t in taken)]
            if not free:
                raise Failed("there is no free spot left to put the box")
            self.say(f"{len(taken)} boxes stand there already, I use the spot {free[0] * 100:+.0f} cm from the middle")
            edge = edge + free[0] * along
            face = wrap(a - math.pi / 2)                                      # its left side towards the pallet
            self.walk_to(*(edge - to * BESIDE), face, near=0.05, seconds=60)
            down = math.radians(PLACE_DOWN)
            approach = self.R.T @ np.array([*(to * math.cos(down)), -math.sin(down)])
            across = self.R.T @ np.array([*along, 0])
            spot = np.array([*(edge + to * 0.10), height + 0.09])                # the grip is 9 cm above the box's lowest corner, tilted like this
            spot[:2] += (self.at[:2] - edge) @ along * along          # straight beside the shoulder
            low = arm_ik.solve(self.from_body(spot), approach, across, tries=12)
            way = None if low is None else arm_ik.straight(low, self.from_body(spot + [0, 0, 0.14]), 7)
            if way is None:
                raise Failed("my arm can't reach the place to put it down from here")
            turned = READY.copy()
            turned[0] = way[-1][0]
            for q in (turned, way[-1]):
                self.move(q)
            self.along([*way[::-1][1:], low])
            self.move(low, OPEN, seconds=1.8)
            self.along(way)
            self.move(turned)
            self.move(arm_ik.FOLDED, SHUT)
            self.walk_to(*(edge - to * AWAY), face, near=0.08)     # this near to the pallet, Nav2 finds no way out
            return "I have put the box down"
        finally:
            self.drive(0, 0, 0)


def main():
    picker = Picker()
    try:
        print("PASS", picker.pick(sys.argv[1] if len(sys.argv) > 1 else "red"))
        return 0
    except Failed as reason:
        print("FAIL", reason)
        return 1


if __name__ == "__main__":
    sys.exit(main())
