"""The way off the ramp after a stop on it, without simulator:  /usr/bin/python3 -m pytest tests/test_travel.py"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
travel = pytest.importorskip("travel", reason="needs: source /opt/ros/jazzy/setup.bash")


def standing(x, y, degrees):
    """A Travel that stands there, without ROS. `ramp` only notes what it was told."""
    t = travel.Travel.__new__(travel.Travel)
    t.now, t.walked = dict(t=0.0, x=x, y=y, z=1.0, yaw=math.radians(degrees)), []
    t.ramp = lambda to, at=0: t.walked.append((to, at))
    return t


@pytest.mark.parametrize("x, y, degrees, to", [
    (0.0, 4.75, 180, "upper"),        # lower flight, on the way up
    (0.0, 4.75, 0, "ground"),         # lower flight, on the way down
    (0.0, 6.25, 0, "upper"),          # upper flight, on the way up
    (0.0, 6.25, 180, "ground"),
    (-6.05, 5.5, 90, "upper"),        # the middle of the landing
    (-6.05, 5.5, -90, "ground"),
    (1.0, 4.95, 150, "upper"),        # a bit beside the middle and turned
])
def test_it_goes_on_the_way_it_faces(x, y, degrees, to):
    t = standing(x, y, degrees)
    assert t.off_the_ramp() == to
    (floor, at), = t.walked
    assert floor == to and math.dist(travel.RAMP[to][at], (x, y)) < 0.25
    assert np.hypot(*np.diff(travel.RAMP[to][at:], axis=0).T).sum() > 1       # the rest of the way, not the start of it


@pytest.mark.parametrize("x, y, degrees", [(0.0, 4.75, 90), (0.0, 4.35, 180)])
def test_across_the_ramp_or_at_its_edge_it_does_not_walk(x, y, degrees):
    t = standing(x, y, degrees)
    with pytest.raises(travel.Failed, match="can't go on by itself"):
        t.off_the_ramp()
    assert not t.walked
