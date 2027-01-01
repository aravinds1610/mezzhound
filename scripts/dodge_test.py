"""Pass/fail: does the robot get around things that are not on its map?
  ./run.sh --headless --test     and  ros2 launch launch/nav.launch.py     then:  /usr/bin/python3 scripts/dodge_test.py [standing sudden crossing oncoming blocked]
It walks between `dock` and `home` while a crate (40 x 40 x 80 cm) stands or moves in its way. The robot isn't told: it has to see it with the
front camera. Only the score uses where the crate really is. PASS: arrived (or, for `blocked`, said that it can't) and never touched it."""
import json
import math
import sys
import time

import numpy as np
from rclpy.qos import QoSProfile
from std_msgs.msg import String

from outline import OUTLINE
from places import PLACES
from travel import Travel

HALF, HEIGHT = 0.2, 0.4                                   # of the crate: half its width, and its middle above the floor (m)
travel = Travel()
put = travel.node.create_publisher(String, "/test/boxes", QoSProfile(depth=10))


class Scene:
    """One walk from a to b with the crate. Called 10 times a second while the robot walks."""
    def __init__(self, kind, a, b):
        self.kind, self.at, self.began, self.room, self.seen = kind, None, None, math.inf, []
        self.a, self.b = (np.array(PLACES["ground"][p][:2]) for p in (a, b))
        self.ahead = (self.b - self.a) / np.linalg.norm(self.b - self.a)
        self.side = np.array([-self.ahead[1], self.ahead[0]])
        self.middle = (self.a + self.b) / 2
        if kind == "standing":
            self.at = self.middle
        if kind == "blocked":
            self.at = self.b

    def step(self):
        now = travel.now
        if not now:
            return
        robot, t = np.array([now["x"], now["y"]]), now["t"]
        gone = (robot - self.a) @ self.ahead                                                  # metres along the way
        half = np.linalg.norm(self.b - self.a) / 2
        if self.kind == "sudden" and self.at is None and gone > half - 1.6:
            self.at = robot + 1.6 * self.ahead                                                # 1.6 m from middle to middle: about 1 m free
        if self.kind in ("crossing", "oncoming"):
            if self.began is None and gone > (half - 2.4 if self.kind == "crossing" else 0.4):
                self.began = t
            if self.began is not None:
                s = t - self.began
                self.at = self.middle + (0.4 * s - 1.2) * self.side if self.kind == "crossing" else self.b - 0.5 * self.ahead - min(0.3 * s, 3.5) * self.ahead
                if self.kind == "crossing" and s > 8:
                    self.at = self.middle + 2.0 * self.side
        if self.at is not None:
            put.publish(String(data=json.dumps({"crate_1": [*map(float, self.at), HEIGHT, 0]})))
            c, s = math.cos(now["yaw"]), math.sin(now["yaw"])
            points = OUTLINE @ np.array([[c, s], [-s, c]]) + robot - self.at
            out = np.abs(points) - HALF
            self.room = min(self.room, float((np.hypot(*np.maximum(out, 0).T) + np.minimum(out.max(1), 0)).min()))
        self.seen.append((t, *robot, now["yaw"], *(self.at if self.at is not None else (math.nan, math.nan))))


kinds, bad, log = sys.argv[1:] or ["standing", "sudden", "crossing", "oncoming", "blocked"], 0, {}
put.publish(String(data=json.dumps({"crate_1": None})))
ends = ["dock", "home"]
travel.go("dock")
for kind in kinds:
    a, b = ends
    scene = Scene(kind, a, b)
    timer = travel.node.create_timer(0.1, scene.step)
    trip = travel.go(b)
    travel.node.destroy_timer(timer)
    for _ in range(3):
        put.publish(String(data=json.dumps({"crate_1": None})))
        time.sleep(0.1)
    good = scene.room > 0 and trip.success != (kind == "blocked") and trip.text != "the robot fell"
    bad += not good
    log[kind] = scene.seen
    print(f"{'PASS' if good else 'FAIL'} {kind:9s} {trip.text}; {trip.seconds:.0f} s; nearest to the crate: {scene.room * 100:.0f} cm", flush=True)
    if trip.success:
        ends = [b, a]
    else:
        travel.go(a)
json.dump(log, open("runs/dodge.json", "w"))
print(f"RESULT: {'PASS' if not bad else 'FAIL'}, {len(kinds) - bad} of {len(kinds)}")
sys.exit(bool(bad))
