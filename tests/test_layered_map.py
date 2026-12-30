"""Tests of scripts/layered_map.py on the recorded `short` drive (runs/lidar_short.npz), checked against config/layout.yaml.
  /usr/bin/python3 -m pytest tests/test_layered_map.py -s      (-s shows the measured numbers)
With ROS sourced it also runs map_live.py on the recording, on ROS domain 41. No simulator is needed."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
import yaml
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import layered_map as lm  # noqa: E402
from cloud import seen_from  # noqa: E402
from draw_plan import COLUMNS, DECK, DX, DY, F1, F2, RACK, ST, SX, WEST, X0, X1, Y0, Y1, blocked  # noqa: E402

XS, YS = np.meshgrid(lm.X0 + (np.arange(lm.NX) + 0.5) * lm.RES, lm.Y0 + (np.arange(lm.NY) + 0.5) * lm.RES)
LANDING_X = WEST + ST["landing"]                                # where the flights meet the landing
FOOTPRINT = (WEST, F1[0], SX, F2[1])


def inside(rect):
    return (XS > rect[0]) & (XS < rect[2]) & (YS > rect[1]) & (YS < rect[3])


def cell(x, y):
    return int((y - lm.Y0) / lm.RES), int((x - lm.X0) / lm.RES)


def true_ramp():
    """Height of the ramp's surface from the layout, NaN off the ramp."""
    z = np.full(XS.shape, np.nan)
    run = SX - LANDING_X
    on = (XS > LANDING_X) & (XS < SX)
    f1 = on & (YS > F1[0]) & (YS < F1[1])
    f2 = on & (YS > F2[0]) & (YS < F2[1])
    z[f1] = (SX - XS[f1]) / run * ST["landing_z"]
    z[f2] = ST["landing_z"] + (XS[f2] - LANDING_X) / run * (DECK["z"] - ST["landing_z"])
    z[inside((WEST, F1[0], LANDING_X, F2[1]))] = ST["landing_z"]
    return z


@pytest.fixture(scope="module")
def data():
    with np.load(ROOT / "runs/lidar_short.npz") as d:
        return d["q"].astype(float), d["P"]


def build(points, poses, batches=1):
    m = lm.LayeredMap()
    m.add_path(poses)
    for part in np.array_split(points, batches):
        m.add(part)
    return m.build()


@pytest.fixture(scope="module")
def built():
    """The map from every point of the drive (97 million, stored counted per voxel). `data` holds one point in six: with that few,
    the edges of the upper floor and the top of the ramp come out worse (Issues.md)."""
    m = lm.LayeredMap()
    with np.load(ROOT / "runs/map_short.npz") as d:
        m.keys, m.path = d["keys"].astype(np.int64), [d["path"].astype(float)]
        m.counts[m.keys] = d["n"]
    return m.build()


def test_floor_levels(built):
    print("\nlevels", built.levels)
    assert abs(built.levels["ground"] - 0.0) < 0.03
    assert abs(built.levels["upper"] - DECK["z"]) < 0.03


def test_ramp_heights(built):
    free = built.state[lm.RAMP] == lm.FREE
    error = np.abs(built.height[lm.RAMP] - true_ramp())
    on = free & np.isfinite(error)
    outside = free & ~inside((WEST - 0.1, F1[0] - 0.1, SX + 0.1, F2[1] + 0.1))
    print(f"\nramp: {on.sum()} free cells on it, median error {np.median(error[on]) * 100:.2f} cm, 95% within "
          f"{np.percentile(error[on], 95) * 100:.2f} cm, {(error[on] > 0.10).sum()} cells off by over 10 cm, {outside.sum()} free cells outside it")
    assert np.median(error[on]) < 0.05
    assert outside.sum() == 0


def test_flights_and_landing_present_and_connected(built):
    parts = {"flight 1": (LANDING_X, F1[0] + 0.1, SX, F1[1] - 0.1), "landing": (WEST + 0.1, F1[0] + 0.1, LANDING_X, F2[1] - 0.1),
             "flight 2": (LANDING_X, F2[0] + 0.1, SX - 0.1, F2[1] - 0.1)}
    # every free cell of every layer, joined to its neighbours when the height step is small. 8 cm, because the deck's visible edge
    # hangs over the top of flight 2 and the lidar sees a step of about 7 cm there
    free = built.state == lm.FREE
    number = np.full(free.shape, -1)
    number[free] = np.arange(free.sum())
    pairs = []
    for k in range(3):
        for j in range(3):
            for dr, dc in ((0, 1), (1, 0)):
                a, b = number[k, :lm.NY - dr, :lm.NX - dc], number[j, dr:, dc:]
                za, zb = built.height[k, :lm.NY - dr, :lm.NX - dc], built.height[j, dr:, dc:]
                ok = (a >= 0) & (b >= 0) & (np.abs(za - zb) <= 0.08)
                pairs.append((a[ok], b[ok]))
    a, b = (np.concatenate(v) for v in zip(*pairs))
    label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(free.sum(),) * 2), directed=False)[1]
    piece = np.full(free.shape, -1)
    piece[free] = label
    home = piece[lm.GROUND][cell(-2.0, -2.0 + 0.6)]
    assert home >= 0
    print()
    for name, rect in parts.items():
        area = inside(rect)
        share = (free[lm.RAMP] & area).sum() / area.sum()
        joined = (piece[lm.RAMP][area & free[lm.RAMP]] == home).mean()
        print(f"{name}: {share:.1%} of its cells free, {joined:.1%} of those connected to home")
        assert share > 0.9 and joined > 0.99
    steps = []
    for r in range(cell(0, F2[0] + 0.2)[0], cell(0, F2[1] - 0.2)[0]):
        last = np.flatnonzero(free[lm.RAMP][r, :cell(SX, 0)[1] + 1]).max()                    # the ramp's last free cell in this row
        first = last + 1 + np.flatnonzero(free[lm.UPPER][r, last + 1:]).min()                 # and the next upper floor cell
        steps.append(built.height[lm.UPPER][r, first] - built.height[lm.RAMP][r, last])
    print(f"step from the ramp's last cell to the upper floor: median {np.median(steps) * 100:.1f} cm")
    top = (piece[lm.UPPER][inside((SX + 0.2, F2[0] + 0.2, SX + 1.5, F2[1] - 0.2))] == home).mean()
    print(f"upper floor past the top: {top:.1%} connected to home")
    assert top > 0.9


def test_ground_free_under_upper_floor(built):
    both = (built.state[lm.GROUND] == lm.FREE) & (built.state[lm.UPPER] == lm.FREE)
    print(f"\n{both.sum()} cells are free on the ground floor and on the upper floor above it")
    assert both.sum() > 100


def test_under_the_low_part_of_the_ramp_is_not_free(built):
    low = (true_ramp() > 0.15) & (true_ramp() < 0.70)
    free = built.state[lm.GROUND][low] == lm.FREE
    print(f"\nground cells under a 0.15-0.70 m high ramp: {low.sum()}, free {free.sum()}, blocked {(built.state[lm.GROUND][low] == lm.BLOCKED).sum()}")
    assert free.sum() == 0


@pytest.mark.parametrize("layer, floor_z", [(lm.GROUND, 0.0), (lm.UPPER, DECK["z"])])
def test_racks_and_columns_blocked_where_seen(built, data, layer, floor_z):
    q = data[0]
    solid = q[(q[:, 2] > floor_z + 0.12) & (q[:, 2] < floor_z + 0.73)]
    hits = np.zeros(XS.shape, int)
    np.add.at(hits, (((solid[:, 1] - lm.Y0) / lm.RES).astype(int).clip(0, lm.NY - 1), ((solid[:, 0] - lm.X0) / lm.RES).astype(int).clip(0, lm.NX - 1)), 1)
    things = {"racks": [RACK]}
    if layer == lm.GROUND:
        things["columns"] = [(x - 0.2, y - 0.2, x + 0.2, y + 0.2) for x, y in COLUMNS]
    print()
    for name, rects in things.items():
        area = np.any([inside(r) for r in rects], axis=0)
        seen = area & (hits >= 5)
        state = built.state[layer][seen]
        print(f"{lm.LAYERS[layer]} {name}: {seen.sum()} cells with something in them, {(state == lm.BLOCKED).mean():.1%} blocked, "
              f"{(state == lm.FREE).sum()} free")
        assert seen.sum() > 0
        assert (state == lm.FREE).sum() == 0
        assert (state == lm.BLOCKED).mean() > 0.95


def test_off_the_upper_floor_is_not_free(built):
    for x in (0.5, 1.0):
        state = built.state[lm.UPPER][cell(x, 9.0)]
        print(f"\nupper layer at x {x}, y 9: {state}", end="")
        assert state != lm.FREE


def test_free_along_the_robots_path(built, data):
    poses = data[1]
    feet = poses[:, 3] - lm.STAND
    rows = ((poses[:, 2] - lm.Y0) / lm.RES).astype(int)
    cols = ((poses[:, 1] - lm.X0) / lm.RES).astype(int)
    good = np.zeros(len(poses), bool)
    for k in range(3):
        good |= (built.state[k][rows, cols] == lm.FREE) & (np.abs(built.height[k][rows, cols] - feet) < 0.15)
    print(f"\npath: {good.mean():.2%} of {len(poses)} poses stand on a free cell of the right height")
    for i in np.flatnonzero(~good)[:: max(1, (~good).sum() // 10)]:
        r, c = rows[i], cols[i]
        print(f"  not at x {poses[i, 1]:.2f}, y {poses[i, 2]:.2f}, feet {feet[i]:.2f}: states {built.state[:, r, c].tolist()}, heights {np.round(built.height[:, r, c], 2).tolist()}")
    assert good.mean() >= 0.98


def false_free(built, floor, k):
    """Free cells where the building itself (maps/truth.npz, cut from its 3D model) has something solid. One cell is forgiven."""
    with np.load(ROOT / "maps/truth.npz") as d:
        solid = d["state"][k] == lm.BLOCKED
    free = built.state[k] == lm.FREE
    wrong = free & ndimage.binary_erosion(solid, np.ones((3, 3)))
    print(f"\n{floor}: {wrong.sum()} of {free.sum()} free cells are inside something solid: {wrong.sum() / free.sum():.3%}")
    return wrong.sum(), free.sum()


@pytest.mark.parametrize("floor, k", [("ground", lm.GROUND), ("upper", lm.UPPER)])
def test_little_false_free(built, floor, k):
    wrong, free = false_free(built, floor, k)
    assert wrong / free < 0.005


def test_nothing_free_beyond_the_railing(built):
    deck = (XS > DX[0]) & (XS < DX[1]) & (YS > DY[0]) & (YS < DY[1])
    off = (built.state[lm.UPPER] == lm.FREE) & ~deck
    opening = (YS > F2[0]) & (YS < F2[1])                              # where the ramp arrives there is no railing
    beyond = off & (XS < DX[0] - 0.2) & ~opening
    print(f"\nupper: {off.sum()} free cells outside the deck's 7.3 m modules, {beyond.sum()} more than 0.2 m past the west railing")
    assert beyond.sum() == 0


def test_flat_maps_block_the_ramp_only(built):
    flat = built.flat_maps()
    known = built.state[lm.RAMP] != lm.UNKNOWN
    foot = inside((SX + 0.1, F1[0] + 0.1, SX + 1.2, F1[1] - 0.1))
    top = inside((SX + 0.1, F2[0] + 0.1, SX + 1.2, F2[1] - 0.1))
    print()
    for name, front, area in (("ground", "foot", foot), ("upper", "top", top)):
        grid = flat[name][0]
        share = (grid[area] == lm.FREE).mean()
        print(f"{name}.pgm: {(grid[known] != lm.BLOCKED).sum()} ramp cells not blocked; in front of the ramp's {front}: {share:.1%} free")
        assert (grid[known] == lm.BLOCKED).all()
        assert share > 0.98
    # up to 0.25 m before the top: the last bit of flight 2 lies under the deck's own edge, which is upper floor
    inner = inside((WEST + 0.1, F1[0] + 0.1, SX - 0.25, F1[1] - 0.1)) | inside((WEST + 0.1, F2[0] + 0.1, SX - 0.25, F2[1] - 0.1))
    print(f"ground.pgm inside the ramp's footprint: {(flat['ground'][0][inner] == lm.FREE).sum()} free cells")
    assert (flat["ground"][0][inner] == lm.FREE).sum() == 0


def test_twenty_batches_give_the_same_map(data):
    built, other = build(*data), build(*data, batches=20)
    same_state = np.array_equal(other.state, built.state)
    same_height = np.array_equal(other.height, built.height, equal_nan=True)
    print(f"\nstate identical {same_state}, height identical {same_height}")
    assert same_state and same_height


def read_like_map_server(yaml_file, x, y):
    """The value map_server gives the cell at x, y (trinary mode)."""
    info = yaml.safe_load(yaml_file.read_text())
    raw = (yaml_file.parent / info["image"]).read_bytes()
    magic, size, top, pixels = raw.split(b"\n", 3)
    width, height = map(int, size.split())
    image = np.frombuffer(pixels, np.uint8).reshape(height, width)
    col = int((x - info["origin"][0]) / info["resolution"])
    row = height - 1 - int((y - info["origin"][1]) / info["resolution"])     # the picture's first row is the north edge
    dark = (255 - image[row, col]) / 255
    return 100 if dark > info["occupied_thresh"] else 0 if dark < info["free_thresh"] else -1


def test_export_and_reload(built, tmp_path):
    built.export_flat(tmp_path)
    built.save(tmp_path / "layered.npz")
    places = [("ground", -2.0, -1.4, 0), ("ground", 1.04, 1.23, 100), ("ground", -10.8, -12.8, -1), ("upper", 3.0, 6.25, 0), ("upper", -5.0, -5.0, -1)]
    print()
    for name, x, y, want in places:
        got = read_like_map_server(tmp_path / f"{name}.yaml", x, y)
        print(f"{name}.pgm at ({x}, {y}): {got}, expected {want}")
        assert got == want
    with np.load(tmp_path / "layered.npz") as d:
        assert d["layers"].tolist() == ["ground", "ramp", "upper"] and d["state"].dtype == np.int8 and d["height"].dtype == np.float32
        assert d["state"].shape == (3, 640, 430) and (float(d["x0"]), float(d["y0"]), float(d["res"])) == (-11.0, -13.0, 0.05)
        assert np.array_equal(d["state"], built.state) and np.isnan(d["height"][d["state"] == -1]).all()


def test_the_robot_itself_is_dropped():
    robot = np.array([[1.0, 2.0, 0.33]] * 4)
    points = np.array([[1.2, 2.0, 0.4],     # the robot's own back
                       [1.2, 2.0, 0.8],     # above it
                       [1.6, 2.0, 0.4],     # beside it, further than 0.45 m
                       [1.0, 2.0, 0.0]])    # floor under it: also dropped, it is seen at other times
    assert lm.self_points(points, robot).tolist() == [True, False, False, True]


def sheet(x0, x1, y0, y1, height):
    """Points 2.5 cm apart on a surface, with 3 mm of lidar noise; height(x) gives z."""
    x, y = (v.ravel() for v in np.meshgrid(np.arange(x0 + 0.0125, x1, 0.025), np.arange(y0 + 0.0125, y1, 0.025)))
    return np.column_stack([x, y, height(x) + np.random.default_rng(1).normal(0, 0.003, len(x))])


def test_made_up_building_with_an_open_edge():
    """A ramp up to a platform 2.2 m high with no railing: ground stays ground under both, and the platform's edge is a drop."""
    rise = 2.2 / 7.0
    slope = lambda x: (x + 6.0) * rise
    ramp = sheet(-6.0, 1.0, 0.0, 1.3, slope)
    platform = sheet(1.0, 4.0, -1.0, 3.0, lambda x: np.full(len(x), 2.2))
    floor = sheet(-8.0, 7.0, -4.0, 5.0, lambda x: np.zeros(len(x)))
    hidden = (floor[:, 0] > -6.0) & (floor[:, 0] < -5.0) & (floor[:, 1] > 0.0) & (floor[:, 1] < 1.3)   # under the ramp's foot
    x = np.linspace(-7.5, 2.5, 500)
    path = np.column_stack([np.arange(500), x, np.full(500, 0.65), np.where(x < -6, 0, np.where(x < 1, slope(x), 2.2)) + lm.STAND])
    m = build(np.vstack([floor[~hidden], ramp, platform]), path)
    state = lambda layer, x, y: int(m.state[layer][cell(x, y)])
    print(f"\nlevels {m.levels}")
    assert abs(m.levels["ground"]) < 0.02 and abs(m.levels["upper"] - 2.2) < 0.02
    assert state(lm.RAMP, -2.5, 0.65) == lm.FREE and state(lm.UPPER, 2.5, 1.0) == lm.FREE
    assert state(lm.GROUND, 2.5, 1.0) == lm.FREE                       # under the platform
    assert state(lm.GROUND, -0.5, 0.65) == lm.FREE                     # under the high end of the ramp
    assert state(lm.GROUND, -4.5, 0.65) == lm.BLOCKED                  # the ramp is 0.47 m high there
    assert state(lm.UPPER, 4.02, 1.0) == lm.BLOCKED                    # just past the open edge
    assert state(lm.UPPER, 2.5, -1.03) == lm.BLOCKED
    assert state(lm.UPPER, 5.0, 1.0) == lm.UNKNOWN                     # far out in the air
    flat = m.flat_maps()
    assert flat["ground"][0][cell(-0.5, 0.65)] == lm.BLOCKED and flat["upper"][0][cell(1.5, 0.65)] == lm.FREE


def test_only_small_holes_are_filled():
    state = np.zeros((30, 30), np.int8)
    height = np.zeros((30, 30), np.float32)
    state[5:8, 5:8] = -1                    # 3 x 3 hole
    state[12:17, 12:17] = -1                # 5 x 5 hole
    state[22:24, 22:24] = -1
    state[21, 22] = 100                     # a hole next to something solid
    height[state != 0] = np.nan
    lm.fill_holes(state, height)
    assert (state[5:8, 5:8] == 0).all() and (height[5:8, 5:8] == 0).all()
    assert (state[12:17, 12:17] == -1).all()
    assert (state[22:24, 22:24] == -1).all()


def test_speed(data):
    points, poses = data
    one_second = [points[i * 51_000:(i + 1) * 51_000] for i in range(16)]          # 816,000 points: a second at 1.6 x real time
    m = lm.LayeredMap()
    m.add_path(poses)
    m.add(points)                                                                  # a map that is already well filled
    start = time.perf_counter()
    for part in one_second:
        m.add(part)
    add = time.perf_counter() - start
    start = time.perf_counter()
    m.build()
    build_time = time.perf_counter() - start
    rate = sum(len(p) for p in one_second) / add
    print(f"\nadd: {rate / 1e6:.1f} million points per second (800,000 arrive); build: {build_time:.2f} s; {os.cpu_count()} CPUs")
    assert rate > 1.6e6
    assert build_time < 2.0                                                        # in the background: a new picture every 2 s


# ---- the ROS node, fed with the recorded trip. It runs on ROS domain 41, away from a running simulator.
DOMAIN, MOUNT = 41, (0.24, 0.0, 0.15)


def turn(q, v):
    """v turned by the quaternion q (x, y, z, w), row by row."""
    c = 2 * np.cross(q[:, :3], v)
    return v + q[:, 3:] * c + np.cross(q[:, :3], c)


def fake_drive(points, poses, clouds):
    """The recorded trip as the node's input: /odom rows at 50 Hz and lidar clouds of 51,000 points, ten a second.
    The trip is played faster than it was driven, so that all of it fits in `clouds` clouds."""
    span = clouds * 0.1
    old_t = poses[0, 0] + np.linspace(0, 1, int(span * 50) + 1) * (poses[-1, 0] - poses[0, 0])
    q = poses[:, 4:8].copy()
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
    odom = np.column_stack([100 + np.linspace(0, span, len(old_t))] + [np.interp(old_t, poses[:, 0], v) for v in (*poses[:, 1:4].T, *q.T)])
    odom[:, 4:8] /= np.linalg.norm(odom[:, 4:8], axis=1)[:, None]
    messages = []
    for i, part in enumerate(np.array_split(points, clouds)):
        part = np.resize(part, (51_000, 3))                                        # as many points as a real cloud
        t = 100 + i * 0.1 + np.linspace(0.001, 0.099, len(part))
        when = seen_from(t)                                                       # drawn in pieces, as Isaac Sim does
        at = np.column_stack([np.interp(when, odom[:, 0], odom[:, j]) for j in range(1, 8)])
        at[:, 3:] /= np.linalg.norm(at[:, 3:], axis=1)[:, None]
        seen = turn(at[:, 3:] * [-1, -1, -1, 1], part - at[:, :3]) - MOUNT         # back into the lidar's view
        raw = np.zeros(len(part), [("xyz", "<f4", 3), ("t", "<u8")])
        assert raw.dtype.itemsize == 20
        raw["xyz"], raw["t"] = seen, np.round(t * 1e9).astype(np.uint64)
        messages.append((100 + (i + 1) * 0.1, raw.tobytes()))
    return odom, messages


def run_node(folder, odom, messages, stop_with):
    """Starts map_live.py, plays the drive to it at 1.6 x real time, asks it to save, stops it with the signal."""
    rclpy = pytest.importorskip("rclpy")
    import array
    import signal
    import subprocess
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import PointCloud2, PointField
    from std_srvs.srv import Trigger
    from tf2_msgs.msg import TFMessage
    from geometry_msgs.msg import TransformStamped

    env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN), PYTHONDONTWRITEBYTECODE="1")
    rclpy.init(domain_id=DOMAIN)
    node = rclpy.create_node("map_test")
    log = open(folder / "node.log", "w")
    process = subprocess.Popen(["/usr/bin/python3", str(ROOT / "scripts/map_live.py"), "--ros-args", "-p", f"maps_dir:={folder}"],
                               env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        keep = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        points_out = node.create_publisher(PointCloud2, "points", 10)
        odom_out = node.create_publisher(Odometry, "odom", 200)
        mount_out = node.create_publisher(TFMessage, "tf_static", keep)
        got, times = {}, []
        node.create_subscription(PointCloud2, "layered_map", lambda m: (got.__setitem__("cloud", m), times.append(time.time())), keep)
        node.create_subscription(OccupancyGrid, "map_ground", lambda m: got.__setitem__("ground", m), keep)
        node.create_subscription(OccupancyGrid, "map_upper", lambda m: got.__setitem__("upper", m), keep)
        save = node.create_client(Trigger, "save_map")

        def spin(until):
            while time.time() < until:
                rclpy.spin_once(node, timeout_sec=max(0.0, min(0.02, until - time.time())))

        end = time.time() + 20
        while not (points_out.get_subscription_count() and odom_out.get_subscription_count() and mount_out.get_subscription_count() and save.service_is_ready()):
            assert time.time() < end and process.poll() is None, "the node did not start"
            spin(time.time() + 0.1)
        fixed = TransformStamped()
        fixed.header.frame_id, fixed.child_frame_id = "base_link", "lidar"
        fixed.transform.translation.x, fixed.transform.translation.y, fixed.transform.translation.z = MOUNT
        mount_out.publish(TFMessage(transforms=[fixed]))

        def send_odom(row):
            m = Odometry()
            m.header.stamp.sec, m.header.stamp.nanosec = int(row[0]), int(row[0] % 1 * 1e9)
            m.header.frame_id, m.child_frame_id = "odom", "base_link"
            p, o = m.pose.pose.position, m.pose.pose.orientation
            p.x, p.y, p.z, o.x, o.y, o.z, o.w = map(float, row[1:])
            odom_out.publish(m)

        start, sent = time.time(), 0
        for i, (end_of_sweep, data) in enumerate(messages):
            while sent < len(odom) and odom[sent, 0] <= end_of_sweep + 0.001:
                send_odom(odom[sent])
                sent += 1
            m = PointCloud2()
            m.header.frame_id, m.height, m.width, m.point_step = "lidar", 1, len(data) // 20, 20
            m.header.stamp.sec, m.header.stamp.nanosec = int(end_of_sweep), int(end_of_sweep % 1 * 1e9)
            m.fields = [PointField(name=n, offset=o, datatype=d, count=c) for n, o, d, c in
                        (("x", 0, 7, 1), ("y", 4, 7, 1), ("z", 8, 7, 1), ("timestamp", 12, 6, 2))]
            m.row_step, m.data = len(data), array.array("B", data)
            points_out.publish(m)
            spin(start + (i + 1) / 16)                      # 10 clouds per second of robot time, at 1.6 x real time
        sending = time.time() - start
        spin(time.time() + 4)
        reply = save.call_async(Trigger.Request())
        end = time.time() + 20
        while not reply.done():
            assert time.time() < end, "save_map did not answer"
            spin(time.time() + 0.1)
        saved_at = (folder / "layered.npz").stat().st_mtime_ns
        process.send_signal(getattr(signal, stop_with))
        assert process.wait(timeout=20) == 0
        assert (folder / "layered.npz").stat().st_mtime_ns > saved_at, "nothing was saved when the node was stopped"
        return got, reply.result(), times, sending
    finally:
        if process.poll() is None:
            process.kill()
        node.destroy_node()
        rclpy.shutdown()
        log.close()


def test_node(data, tmp_path):
    odom, messages = fake_drive(*data, clouds=320)
    got, reply, times, sending = run_node(tmp_path, odom, messages, "SIGINT")
    print(f"\nsent {len(messages)} clouds in {sending:.1f} s ({len(messages) * 51_000 / sending / 1e6:.2f} million points per second)")
    print("save_map:", reply.success, reply.message)
    print(f"map published {len(times)} times, median every {np.median(np.diff(times)):.1f} s")
    assert reply.success and f"{len(messages)} clouds placed of {len(messages)} received" in reply.message
    cloud = got["cloud"]
    p = np.frombuffer(bytes(cloud.data), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    with np.load(tmp_path / "layered.npz") as d:
        state = d["state"]
    print(f"/layered_map: {cloud.width} points, height {p['z'].min():.2f} to {p['z'].max():.2f} m, {len(set(p['rgb'].tolist()))} colours")
    assert cloud.header.frame_id == "map" and cloud.width == (state != -1).sum() and cloud.width > 50_000
    assert p["z"].min() > -0.1 and p["z"].max() < 3.4 and len(set(p["rgb"].tolist())) == 4
    for name, level in (("ground", 0.0), ("upper", DECK["z"])):
        m = got[name]
        grid = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        print(f"/map_{name}: {m.info.width} x {m.info.height}, height {m.info.origin.position.z:.3f} m, "
              f"{(grid == 0).sum()} free, {(grid == 100).sum()} blocked")
        assert (m.info.width, m.info.height) == (430, 640) and abs(m.info.origin.position.z - level) < 0.03
        assert (m.info.origin.position.x, m.info.origin.position.y) == (-11.0, -13.0) and set(np.unique(grid)) == {-1, 0, 100}
        for x, y in ([(-2.0, -1.4), (3.0, 2.0)] if name == "ground" else [(3.0, 6.25)]):
            assert grid[cell(x, y)] == 0
    assert (tmp_path / "ground.yaml").exists() and (tmp_path / "upper.pgm").exists()


def test_node_saves_on_sigterm(data, tmp_path):
    odom, messages = fake_drive(*data, clouds=40)
    _, reply, _, _ = run_node(tmp_path, odom, messages, "SIGTERM")
    print("\n" + reply.message)
    assert reply.success
