"""/usr/bin/python3 -m pytest tests/test_safe_to_stop.py"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from go2_policy import SafeToStop  # noqa: E402


def direction(cmd):
    return np.degrees(np.arctan2(cmd[1], cmd[0]))


@pytest.mark.parametrize("told", [(0, 0, 0.4), (0.9, 0.3, 0.2), (0.0, -0.4, 0.0), (-0.24, -0.32, 0.0), (-0.5, 0.0, 0.0)])
def test_other_directions_stay_as_they_are(told):
    assert SafeToStop()(np.array(told, np.float32)) == pytest.approx(told)


@pytest.mark.parametrize("told, way", [((-0.24, 0.32, 0.4), 85), ((-0.32, 0.24, 0.4), 172)])
def test_back_left_becomes_left_or_back_and_slow(told, way):
    sent = SafeToStop()(np.array(told, np.float32))
    assert direction(sent) == pytest.approx(way) and np.hypot(*sent[:2]) == pytest.approx(0.3) and sent[2] == pytest.approx(0.4)


def test_gets_to_a_place_back_and_left_with_few_changes():
    for goal in np.array([(-0.2, 0.3), (-0.3, 0.1), (-0.1, 0.1), (-0.35, 0.35)]):
        safe, at, ways = SafeToStop(), np.zeros(2), []
        for _ in range(200):                                        # as settle() and walk_to() do: aim again 10 times a second
            error = goal - at
            if np.hypot(*error) < 0.04:
                break
            sent = safe(np.array([*(error / np.hypot(*error) * 0.3), 0], np.float32))
            at, ways = at + sent[:2] * 0.1, ways + [round(direction(sent) / 20)]
        assert np.hypot(*(goal - at)) < 0.04
        assert np.count_nonzero(np.diff(ways)) <= 5, ways
