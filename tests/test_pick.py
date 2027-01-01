"""Tests of the picking code that need no simulator and no ROS:  python3 -m pytest tests/test_pick.py"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import arm_ik  # noqa: E402
import find_box  # noqa: E402
import same_wall  # noqa: E402

WALL = 9.0                                        # x of a made-up wall with blotches, 2 cm and bigger
PAINT = cv2.GaussianBlur(np.random.default_rng(0).random((200, 1200)).astype(np.float32), (0, 0), 2)
PAINT = ((PAINT - PAINT.min()) / np.ptp(PAINT) * 200 + 30).astype(np.float32)


def view(x, y, turn, plain=False):
    """What a camera at (x, y), 0.38 m up, sees of the wall and the floor."""
    c, s = math.cos(turn), math.sin(turn)
    R, t = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ find_box.FRONT_CAM[0], np.array([x, y, 0.38])
    u, v = np.meshgrid(np.arange(640), np.arange(480))
    rays = np.stack([(u + 0.5 - 320) / find_box.FOCAL, (v + 0.5 - 240) / find_box.FOCAL, np.ones(u.shape)], -1) @ R.T
    to_wall, to_floor = (WALL - x) / rays[..., 0], np.where(rays[..., 2] < 0, -0.38 / np.minimum(rays[..., 2], -1e-9), 1e9)
    depth = np.minimum(to_wall, to_floor).astype(np.float32)
    p = rays * depth[..., None] + t
    paint = cv2.remap(PAINT, ((p[..., 1] + 6) * 100).astype(np.float32), (p[..., 2] * 100).astype(np.float32), cv2.INTER_LINEAR)
    grey = np.where((to_wall < to_floor) & (not plain), paint, 90).astype(np.uint8)
    return same_wall.View(np.repeat(grey[..., None], 3, 2), depth, R, t)


def believed(seen, shift, turn):
    c, s = math.cos(turn), math.sin(turn)
    return same_wall.View(seen.colour, seen.depth, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ seen.R, seen.t + [*shift, 0])


@pytest.mark.parametrize("shift, turn", [((0, 0), 0), ((0.02, -0.025), 0.01), ((-0.03, 0.03), -0.015)])
def test_the_wall_tells_how_wrong_the_position_is(shift, turn):
    found = same_wall.error(view(6.4, 0.1, 0.01), believed(view(7.2, 0.0, -0.02), shift, turn))
    assert found is not None
    assert abs(found[0] + turn) < math.radians(0.1) and np.abs(found[1] + shift).max() < 0.004


def test_a_wall_without_a_pattern_tells_nothing():
    assert same_wall.error(view(6.4, 0, 0, plain=True), view(7.2, 0, 0, plain=True)) is None


def test_the_hand_goes_where_it_is_asked_to():
    rng, reached = np.random.default_rng(1), 0
    for _ in range(10):
        point = np.array([rng.uniform(0.30, 0.42), rng.uniform(-0.1, 0.1), rng.uniform(0.35, 0.45)])
        q = arm_ik.solve(point, [1, 0, 0], [0, 1, 0], tries=8)
        if q is not None:
            reached += 1
            assert np.linalg.norm(arm_ik.forward(q)[0][-1] - point) < 0.002
    assert reached >= 9
