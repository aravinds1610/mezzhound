"""The named places of config/layout.yaml as goals for Nav2. Used by go_to.py and check_routes.py."""
import math
from pathlib import Path

import yaml
from geometry_msgs.msg import PoseStamped

ROOT = Path(__file__).resolve().parent.parent
PLACES = {floor: yaml.safe_load((ROOT / "config/layout.yaml").read_text())[floor]["places"] for floor in ("ground", "upper")}
RUN_IN = 1.2         # the last metres before a stop are straight. From a curve the robot arrives still turning and overshoots by up to 60 cm


def pose(floor, name, ahead=0.0):
    """The place, or a point `ahead` metres in front of it (negative: behind it), facing the same way."""
    x, y, deg = PLACES[floor][name]
    a, p = math.radians(deg), PoseStamped()
    p.header.frame_id = "map"
    p.pose.position.x, p.pose.position.y = x + ahead * math.cos(a), y + ahead * math.sin(a)
    p.pose.orientation.z, p.pose.orientation.w = math.sin(a / 2), math.cos(a / 2)
    return p


def way_to(floor, name):
    """The poses Nav2 has to pass: the start of the run-in, then the place."""
    return [pose(floor, name, -RUN_IN), pose(floor, name)]
