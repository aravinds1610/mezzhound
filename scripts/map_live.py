"""The layered map, live, while the simulator runs (./run.sh --lidar):  ros2 launch launch/map_view.launch.py
Takes /points, /odom and /tf_static, puts every point in its place in the building (cloud.py) and builds the map (layered_map.py).
Publishes about once a second, and keeps the last one for late subscribers:
  /layered_map                one point per known cell at its true height (free: green ground, yellow ramp, blue upper; blocked: red)
  /map_ground, /map_upper     the two flat maps, at their floor's height
  /robot_marker, /robot_path  for RViz
ros2 service call /save_map std_srvs/srv/Trigger writes layered.npz, ground.pgm/.yaml and upper.pgm/.yaml into maps/.
They are also written when the node is stopped with Ctrl+C."""
import array
import signal
import sys
import threading
import time
from collections import deque
from pathlib import Path as File

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import PointCloud2, PointField
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker

ROOT = File(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import layered_map as lm  # noqa: E402
from cloud import place, seen_from, unpack  # noqa: E402

FREE_COLOURS = np.array([0x3CBE6E, 0xF0B428, 0x508CF0], np.uint32)    # ground, ramp, upper
BLOCKED_COLOUR = 0xDC3C3C
ROBOT_SIZE = (0.70, 0.40, 0.40)                                       # Go2 standing: length, width, height (m)


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class MapNode:
    def __init__(self):
        self.node = rclpy.create_node("map_live", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.folder = File(self.node.declare_parameter("maps_dir", str(ROOT / "maps")).value)
        self.map, self.building = lm.LayeredMap(), threading.Lock()
        self.poses, self.waiting, self.mount = deque(maxlen=1500), deque(maxlen=50), None    # 30 s of poses, 5 s of clouds
        self.stamp, self.route, self.changed = None, [], False
        self.received, self.placed = 0, 0

        keep = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(PointCloud2, "points", self.on_points, 10)       # reliable: "best effort" loses a third
        self.node.create_subscription(Odometry, "odom", self.on_odom, 200)
        self.node.create_subscription(TFMessage, "tf_static", self.on_mount, keep)
        self.cloud_out = self.node.create_publisher(PointCloud2, "layered_map", keep)
        self.ground_out = self.node.create_publisher(OccupancyGrid, "map_ground", keep)
        self.upper_out = self.node.create_publisher(OccupancyGrid, "map_upper", keep)
        self.marker_out = self.node.create_publisher(Marker, "robot_marker", keep)
        self.path_out = self.node.create_publisher(Path, "robot_path", keep)
        self.node.create_service(Trigger, "save_map", self.on_save)
        self.publish_marker()

    # ---- what comes in
    def on_mount(self, m):
        for t in m.transforms:
            if t.child_frame_id == "lidar":
                v = t.transform.translation
                self.mount = (v.x, v.y, v.z)

    def on_odom(self, m):
        p, o, t = m.pose.pose.position, m.pose.pose.orientation, seconds(m.header.stamp)
        if self.poses and t < self.poses[-1][0] - 1.0:                 # the simulator was restarted
            self.poses.clear()
            self.waiting.clear()
        if self.poses and t <= self.poses[-1][0]:
            return
        self.poses.append((t, p.x, p.y, p.z, o.x, o.y, o.z, o.w))
        self.stamp = m.header.stamp
        last = self.route[-1].pose.position if self.route else None
        if last is None or (p.x - last.x)**2 + (p.y - last.y)**2 + (p.z - last.z)**2 > 0.05**2:
            step = PoseStamped()
            step.header, step.header.frame_id, step.pose = m.header, "map", m.pose.pose
            self.route.append(step)
            self.map.add_path([self.poses[-1]])
        self.place_waiting()

    def on_points(self, m):
        self.received += 1
        xyz, t = unpack(m)
        if len(t):
            self.waiting.append((xyz, t))
        self.place_waiting()

    def place_waiting(self):
        """A cloud can be placed once /odom covers the times of all its points."""
        while self.mount and self.waiting and self.poses and self.waiting[0][1].max() <= self.poses[-1][0]:
            xyz, t = self.waiting.popleft()
            poses = np.array(self.poses)
            covered = t >= poses[0, 0]
            xyz, t = xyz[covered], t[covered]
            if not len(t):
                continue
            points = place(xyz, t, poses, self.mount)
            when = seen_from(t)                                        # the same moments place() used
            robot = np.column_stack([np.interp(when, poses[:, 0], poses[:, j]) for j in (1, 2, 3)])
            self.map.add(points, robot=robot)
            self.placed += 1
            self.changed = True

    # ---- what goes out
    def publish_marker(self):
        m = Marker()
        m.header.frame_id, m.ns, m.type, m.frame_locked = "base_link", "robot", Marker.CUBE, True
        m.scale.x, m.scale.y, m.scale.z = ROBOT_SIZE
        m.pose.position.z, m.pose.orientation.w = ROBOT_SIZE[2] / 2 - lm.STAND, 1.0     # from the feet up
        m.color.r, m.color.g, m.color.b, m.color.a = 0.95, 0.8, 0.3, 0.7
        self.marker_out.publish(m)

    def publish(self):
        """Builds the map from everything so far and sends it out."""
        state, height = self.map.state, self.map.height
        layer, row, col = np.nonzero(state != lm.UNKNOWN)
        points = np.zeros(len(layer), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
        points["x"], points["y"] = lm.X0 + (col + 0.5) * lm.RES, lm.Y0 + (row + 0.5) * lm.RES
        points["z"] = height[layer, row, col]
        points["rgb"] = np.where(state[layer, row, col] == lm.BLOCKED, BLOCKED_COLOUR, FREE_COLOURS[layer])
        cloud = PointCloud2()
        cloud.header.frame_id, cloud.header.stamp = "map", self.stamp
        cloud.height, cloud.width, cloud.point_step, cloud.row_step = 1, len(points), 16, 16 * len(points)
        cloud.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "rgb"))]
        cloud.data, cloud.is_dense = array.array("B", points.tobytes()), True
        self.cloud_out.publish(cloud)
        for name, (grid, level) in self.map.flat_maps().items():
            if level is None:                                          # the upper floor has not been reached yet
                continue
            m = OccupancyGrid()
            m.header.frame_id, m.header.stamp = "map", self.stamp
            m.info.resolution, m.info.width, m.info.height = lm.RES, lm.NX, lm.NY
            m.info.origin.position.x, m.info.origin.position.y, m.info.origin.position.z = lm.X0, lm.Y0, float(level)
            m.info.origin.orientation.w = 1.0
            m.data = array.array("b", grid.tobytes())
            (self.ground_out if name == "ground" else self.upper_out).publish(m)

    def update(self):
        with self.building:
            self.changed = False
            self.map.build()
            self.publish()
            route = Path()
            route.header.frame_id, route.header.stamp, route.poses = "map", self.stamp, list(self.route)
            self.path_out.publish(route)

    def keep_publishing(self, stop):
        said = time.time()
        while not stop.is_set():
            start = time.time()
            if self.changed:
                self.update()
            took = time.time() - start
            if time.time() - said > 10:
                said = time.time()
                self.node.get_logger().info(f"clouds: {self.received} received, {self.placed} placed; last map took {took:.1f} s; "
                                            f"floors at {', '.join(f'{v:.2f} m' for v in self.map.levels.values()) or 'none yet'}")
            stop.wait(max(0.1, 1.0 - took))

    # ---- saving
    def save(self):
        if not self.placed:
            return False, f"nothing to save: {self.received} clouds received, none placed (is /odom there, and /tf_static?)"
        with self.building:
            self.map.build()
            self.folder.mkdir(parents=True, exist_ok=True)
            self.map.save(self.folder / "layered.npz")
            self.map.export_flat(self.folder)
        return True, f"saved to {self.folder}: {self.placed} clouds placed of {self.received} received"

    def on_save(self, _, response):
        response.success, response.message = self.save()
        self.node.get_logger().info(response.message)
        return response


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)        # Ctrl+C must not shut ROS down before the maps are saved
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    mapper = MapNode()
    ros = SingleThreadedExecutor()
    ros.add_node(mapper.node)
    worker = threading.Thread(target=mapper.keep_publishing, args=(stop,))   # building takes a while: clouds keep coming meanwhile
    worker.start()
    try:
        while not stop.is_set():
            ros.spin_once(timeout_sec=0.1)
    finally:
        stop.set()
        worker.join()
        print("[map_live]", mapper.save()[1], flush=True)
        mapper.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
