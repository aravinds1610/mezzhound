"""/usr/bin/python3 -m pytest tests/test_lift_speed.py"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from lift_speed import lift  # noqa: E402


@pytest.mark.parametrize("told, sent", [
    ((0, 0, 0), (0, 0, 0)),
    ((0.02, 0, 0.03), (0, 0, 0)),                      # as good as nothing: stand
    ((0.5, 0.1, 0.2), (0.5, 0.1, 0.2)),                # fast enough: as it is
    ((0.1, 0, 0), (0.3, 0, 0)),
    ((0, 0, -0.12), (0, 0, -0.4)),
    ((0.06, -0.08, 0), (0.18, -0.24, 0)),              # same direction
    ((0.15, 0, 0.1), (0.3, 0, 0.2)),                   # same curve
])
def test_slow_commands_become_just_fast_enough(told, sent):
    assert lift(*told) == pytest.approx(sent)
