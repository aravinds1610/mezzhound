"""The ROS 2 side of the skills: the camera picture and where the robot is. Needs a sourced ROS 2; brain.py uses it.

Listens to /front_cam/image_raw and /odom. /odom is the simulator's true pose, in the building's own frame,
and its time stamp is the simulator's time. go_to drives with scripts/travel.py, which needs launch/nav.launch.py. Tests hand in
their own go_to(name, cancelled) -> SkillResult. It must stop the robot and return soon after the event `cancelled` is set.
"""
import io
import math
import sys
import threading
import time

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from PIL import Image as Picture
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from std_srvs.srv import SetBool

from skills import LAYOUT, SkillResult, load_places, skill_list

BODY_HEIGHT = 0.335       # the middle of the body above the floor (m)
NEAR_FLOOR = 0.2          # this close to a floor's height counts as on that floor (m); the body bobs by about 0.1
MAX_IMAGE_AGE = 2.0       # simulator seconds
STOPPED_AFTER = 2.0       # real seconds without /odom: the simulator is stopped. It sends 50 a simulator second
WAIT = 5.0                # real seconds to wait for a picture or a position


def seconds(message):
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def to_jpeg(message):
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"camera image in {message.encoding}, expected rgb8")
    rows = np.frombuffer(bytes(message.data), np.uint8).reshape(message.height, message.step)
    pixels = rows[:, :message.width * 3].reshape(message.height, message.width, 3)
    if message.encoding == "bgr8":
        pixels = pixels[:, :, ::-1]
    out = io.BytesIO()
    Picture.fromarray(np.ascontiguousarray(pixels)).save(out, "JPEG", quality=85)
    return out.getvalue()


def travel():
    """go_to over both floors, with Nav2. Loaded only when it is first needed: `look` and `where_am_i` work without Nav2."""
    sys.path.insert(0, str(LAYOUT.parent.parent / "scripts"))
    from travel import Travel
    trips = Travel()

    def go_to(name, cancelled):
        trip = trips.go(name, cancelled)
        return SkillResult(trip.success, trip.text)
    return go_to


class Robot:
    def __init__(self, go_to=None, namespace=""):
        self.go_to_function, self.wait, self.places = go_to, WAIT, load_places()
        self.deck = yaml.safe_load(LAYOUT.read_text())["deck"]["z"]
        self.image = self.odom = None                  # (message, when it arrived)
        self.started_ros = not rclpy.ok()
        if self.started_ros:                           # Ctrl+C is left to Python, so go_to can still stop the robot over ROS
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("brain_skills", namespace=namespace, parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.node.create_subscription(Image, "front_cam/image_raw", self.on_image, 1)      # reliable, as in check_ros.py
        self.node.create_subscription(Odometry, "odom", self.on_odom, 10)
        self.pause_service = self.node.create_client(SetBool, "pause")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()

    def spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass

    def close(self):
        self.executor.shutdown()
        self.thread.join(5)
        self.node.destroy_node()
        if self.started_ros:
            rclpy.try_shutdown()

    def on_image(self, message):
        self.image = (message, time.monotonic())

    def on_odom(self, message):
        self.odom = (message, time.monotonic())

    def skills(self):
        return skill_list(self.go_to, self.look, self.where_am_i)

    def pause(self, on):
        """Stops (True) or starts (False) the simulator's time. True if the simulator did it."""
        if not self.pause_service.wait_for_service(self.wait):
            return False
        answered = threading.Event()
        answer = self.pause_service.call_async(SetBool.Request(data=on))
        answer.add_done_callback(lambda _: answered.set())
        return answered.wait(self.wait) and answer.result().success

    def go_to(self, cancelled, location):
        if self.go_to_function is None:
            self.go_to_function = travel()
        return self.go_to_function(location, cancelled)

    def silent_for(self):
        """Real seconds since the last /odom."""
        return time.monotonic() - self.odom[1]

    def image_problem(self):
        """None if the newest picture can be used, else why not."""
        if self.odom is None:
            return f"no camera image: no {'picture and no ' if self.image is None else ''}/odom. Is the simulator running?"
        # The simulator's time stands still when it stops, so an old picture would look new: check the real clock first.
        if self.silent_for() > STOPPED_AFTER:
            return f"no camera image: the simulator is stopped (no /odom for {self.silent_for():.0f} s)"
        if self.image is None:
            return "no camera image: nothing has arrived on /front_cam/image_raw"
        age = seconds(self.odom[0]) - seconds(self.image[0])
        if age > MAX_IMAGE_AGE:
            return f"the newest camera image is too old ({age:.1f} s)"
        if age < -MAX_IMAGE_AGE:
            return "the newest camera image is from before the simulator was restarted"
        return None

    def look(self, cancelled):
        end = time.monotonic() + self.wait
        while self.image_problem() and time.monotonic() < end and not cancelled.wait(0.05):
            pass
        problem = self.image_problem()
        if problem:
            return SkillResult(False, problem)
        message = self.image[0]
        age = max(0.0, seconds(self.odom[0]) - seconds(message))
        return SkillResult(True, "new picture taken. Looking again from here shows the same: go_to another place, report, or finish", {"age": round(age, 2)}, to_jpeg(message))

    def where_am_i(self, cancelled):
        end = time.monotonic() + self.wait
        while self.odom is None and time.monotonic() < end and not cancelled.wait(0.05):
            pass
        if self.odom is None:
            return SkillResult(False, "no position yet: nothing has arrived on /odom")
        p = self.odom[0].pose.pose.position
        height = p.z - BODY_HEIGHT
        floor = "ground" if height < NEAR_FLOOR else "upper" if height > self.deck - NEAR_FLOOR else "ramp"
        if floor == "ramp":                            # no places on the ramp: name the end that is nearer in height
            place, spot = ("stairs_bottom", self.places["ground"]["stairs_bottom"]) if height < self.deck / 2 else \
                ("stairs_top", self.places["upper"]["stairs_top"])
        else:
            place, spot = min(self.places[floor].items(), key=lambda item: math.dist(item[1][:2], (p.x, p.y)))
        distance = math.dist(spot[:2], (p.x, p.y))
        if floor == "ramp":
            text = f"on the ramp, {height:.1f} m above the ground floor; the nearer end is {place}, {distance:.1f} m away"
        else:
            text = f"on the {floor} floor; the nearest place is {place}, {distance:.1f} m away"
        if self.silent_for() > STOPPED_AFTER:
            text += " (last known position: the simulator is stopped)"
        data = {"floor": floor, "place": place, "distance": round(distance, 2), "x": round(p.x, 2), "y": round(p.y, 2), "z": round(p.z, 2)}
        return SkillResult(True, text, data)
