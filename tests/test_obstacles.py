"""What the robot takes for an obstacle, with pictures worked out here instead of a camera:  /usr/bin/python3 -m pytest tests/test_obstacles.py"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
see = pytest.importorskip("see_obstacles", reason="needs: source /opt/ros/jazzy/setup.bash")
W, H = 640, 480
F = W / 2 / math.tan(math.radians(36.8))
LENS = F, F, W / 2, H / 2


def quat(yaw=0.0, pitch=0.0, roll=0.0):
    (a, b, c), (d, e, f) = [[g(math.radians(v) / 2) for v in (roll, pitch, yaw)] for g in (math.sin, math.cos)]
    return a * e * f - d * b * c, d * b * f + a * e * c, d * e * c - a * b * f, d * e * f + a * b * c


def picture(boxes, q, height=0.33):
    """Depth picture of a floor with upright boxes (x, y, half width, height), seen by a body at (0, 0)."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - LENS[2]) / F, (v - LENS[3]) / F, np.ones((H, W))], -1) @ see.FRONT_CAM[0].T @ see.turn_of(q).T
    eye = see.turn_of(q) @ see.FRONT_CAM[1] + [0, 0, height]
    with np.errstate(divide="ignore", invalid="ignore"):
        best = np.where(rays[..., 2] < 0, -eye[2] / rays[..., 2], np.inf)
        for x, y, half, top in boxes:
            a, b = (np.array([x - half, y - half, 0]) - eye) / rays, (np.array([x + half, y + half, top]) - eye) / rays
            into, out = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            best = np.where((into < out) & (into > 0), np.minimum(best, into), best)
    return best.astype(np.float32)


@pytest.mark.parametrize("yaw, pitch, roll", [(0, 0, 0), (90, 0, 0), (-150, 1.0, 1.0), (30, -1.0, 0)])
def test_an_empty_floor_is_no_obstacle(yaw, pitch, roll):
    q = quat(yaw, pitch, roll)
    ranges, _ = see.nearest(picture([], q), LENS, 0.33, q)
    assert np.isinf(ranges).all()


@pytest.mark.parametrize("yaw", [0, 120])
def test_a_box_is_where_it_stands(yaw):
    a = math.radians(yaw)
    q = quat(yaw)
    ranges, half = see.nearest(picture([(2 * math.cos(a), 2 * math.sin(a), 0.2, 0.8)], q), LENS, 0.33, q)
    middle = len(ranges) // 2
    assert 1.3 < ranges[middle] < 1.55                                  # its near side, seen from the camera 0.35 m ahead of the body
    assert np.isinf(ranges[:middle - 12]).all() and np.isinf(ranges[middle + 12:]).all()


def test_left_is_left_and_the_nearest_counts():
    q = quat()
    ranges, half = see.nearest(picture([(2.0, 0.8, 0.2, 0.8), (3.0, 1.2, 0.2, 0.8)], q), LENS, 0.33, q)
    hit = np.flatnonzero(np.isfinite(ranges))
    assert (hit * see.STEP - half > 0).all() and ranges[hit].min() < 1.7


@pytest.mark.parametrize("top, seen", [(0.05, False), (0.3, True)])
def test_a_low_thing(top, seen):
    q = quat()
    ranges, _ = see.nearest(picture([(2.5, 0, 0.3, top)], q), LENS, 0.33, q)
    assert np.isfinite(ranges).any() == seen
