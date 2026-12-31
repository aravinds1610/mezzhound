"""For RViz2: both floors and the ramp together in 3D, with Nav2's route and the driven path at their real heights.
Started by launch/nav.launch.py with rviz:=true. It only shows things: nothing depends on it.
Nav2's own maps are flat, one per floor, and lie at height 0. This lifts what it plans to the floor the robot is on."""
import array
import sys
from pathlib import Path as File

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray

ROOT = File(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from places import PLACES  # noqa: E402
from travel import LEVEL, WAY_UP  # noqa: E402

COLOURS, BLOCKED = np.array([0x3A5A46, 0xB08A2E, 0x35588C], np.uint32), 0xB84848      # free floor: ground, ramp, upper; anything solid
WALL = np.arange(0, 0.51, 0.1)                                                        # solid cells are drawn half a metre high
LIFT = 0.06                                                                           # lines lie just above the floor


def colour(marker, r, g, b, a=1.0):
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = r, g, b, a


class Show:
    def __init__(self):
        self.node = rclpy.create_node("show_3d")
        kept = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_out, self.marks_out = self.node.create_publisher(PointCloud2, "layered_map", kept), self.node.create_publisher(MarkerArray, "show_3d/marks", kept)
        self.route_out, self.path_out = self.node.create_publisher(Path, "show_3d/route", kept), self.node.create_publisher(Path, "show_3d/driven", kept)
        self.z, self.driven = 0.33, Path()
        self.driven.header.frame_id = "map"
        self.show_map()
        self.show_marks()
        self.node.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.node.create_subscription(Path, "plan", self.on_plan, 10)
        self.node.create_timer(0.5, lambda: self.path_out.publish(self.driven))

    def show_map(self):
        with np.load(ROOT / "maps/layered.npz") as d:
            state, height, x0, y0, res = d["state"], d["height"], float(d["x0"]), float(d["y0"]), float(d["res"])
        layer, row, col = np.nonzero((state != -1) & np.isfinite(height))
        solid = state[layer, row, col] == 100
        xyz = np.column_stack([x0 + (col + 0.5) * res, y0 + (row + 0.5) * res, height[layer, row, col]])
        walls = np.repeat(xyz[solid], len(WALL), axis=0)
        walls[:, 2] += np.tile(WALL, int(solid.sum()))
        points = np.zeros((~solid).sum() + len(walls), [("p", "<f4", 3), ("rgb", "<u4")])
        points["p"], points["rgb"] = np.vstack([xyz[~solid], walls]), np.concatenate([COLOURS[layer[~solid]], np.full(len(walls), BLOCKED, np.uint32)])
        cloud = PointCloud2(height=1, width=len(points), point_step=16, row_step=16 * len(points), is_dense=True)
        cloud.header.frame_id = "map"
        cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "rgb"))]
        cloud.data = array.array("B", points.tobytes())
        self.map_out.publish(cloud)

    def show_marks(self):
        """The robot as a body with a head and its folded arm, the places with their names, and the way over the ramp."""
        marks = []

        def mark(kind, group, frame="map"):
            m = Marker(type=kind, ns=group, id=len(marks), frame_locked=True)
            m.header.frame_id, m.pose.orientation.w = frame, 1.0
            marks.append(m)
            return m
        for (x, z), size, shade in (((-0.02, 0.0), (0.62, 0.30, 0.16), (1.0, 0.75, 0.1)), ((0.32, 0.03), (0.10, 0.22, 0.12), (1.0, 0.45, 0.1)),
                                    ((-0.10, 0.18), (0.40, 0.08, 0.10), (0.85, 0.85, 0.9)), ((-0.02, -0.18), (0.45, 0.30, 0.20), (0.5, 0.38, 0.08))):
            m = mark(Marker.CUBE, "robot", "base_link")
            m.pose.position.x, m.pose.position.z = x, z
            m.scale.x, m.scale.y, m.scale.z = size
            colour(m, *shade)
        for floor, places in PLACES.items():
            for name, (x, y, _) in places.items():
                spot, text = mark(Marker.CYLINDER, "places"), mark(Marker.TEXT_VIEW_FACING, "names")
                spot.pose.position.x, spot.pose.position.y, spot.pose.position.z = float(x), float(y), LEVEL[floor] + 0.02
                spot.scale.x, spot.scale.y, spot.scale.z = 0.35, 0.35, 0.04
                colour(spot, 0.9, 0.9, 0.95, 0.9)
                text.pose.position.x, text.pose.position.y, text.pose.position.z = float(x), float(y), LEVEL[floor] + 0.7
                text.text, text.scale.z = name, 0.4
                colour(text, 1.0, 1.0, 1.0)
        ramp = mark(Marker.LINE_STRIP, "ramp")
        ramp.scale.x = 0.04
        colour(ramp, 0.25, 0.9, 0.4, 0.6)
        ramp.points = [Point(x=float(x), y=float(y), z=self.ramp_height(x, y) + LIFT) for x, y in WAY_UP]
        self.marks_out.publish(MarkerArray(markers=marks))

    @staticmethod
    def ramp_height(x, y):
        """Two flights between x -4.15 and 1.25 with a landing at 1.65 m."""
        done = min(max((1.25 - x) / 5.4, 0.0), 1.0)
        return 1.65 * done if y < 5.5 else 3.3 - 1.65 * done

    def on_odom(self, m):
        self.z, p = m.pose.pose.position.z, m.pose.pose.position
        last = self.driven.poses[-1].pose.position if self.driven.poses else None
        if last is None or (p.x - last.x)**2 + (p.y - last.y)**2 + (p.z - 0.33 + LIFT - last.z)**2 > 0.1**2:
            step = PoseStamped()
            step.header.frame_id = "map"
            step.pose.position.x, step.pose.position.y, step.pose.position.z = p.x, p.y, p.z - 0.33 + LIFT
            step.pose.orientation.w = 1.0
            self.driven.poses.append(step)

    def on_plan(self, m):
        floor = 3.3 if self.z > 2.0 else 0.0
        for p in m.poses:
            p.pose.position.z = floor + LIFT
        m.header.frame_id = "map"
        self.route_out.publish(m)


if __name__ == "__main__":
    rclpy.init()
    try:
        rclpy.spin(Show().node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
