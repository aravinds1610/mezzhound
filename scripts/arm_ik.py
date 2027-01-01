"""Inverse kinematics of the D1 arm: which joint angles bring the gripper to a wanted place? Plain geometry from assets/d1_arm/d1.urdf, numpy and scipy only.

Everything here is seen from the robot's body (x forward, y left, z up, metres; the origin is the middle of the body). The grip point lies between
the fingertips. `approach` is the direction the fingers point, `across` the direction in which they
open and close.
  python3 scripts/arm_ik.py        self-test"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
MOUNT = np.array([-0.019, 0.0, 0.058])        # the arm's foot on the back, as in build_robot.py
GRIP = 0.110                                  # from the last joint to the grip point: the fingers reach from 0.071 to 0.126 m
NAMES = [f"Joint{i}" for i in range(1, 7)]
FOLDED = np.array([0.0, -1.5, 1.5, 0.0, 0.0, 0.0])
BODY = np.array([[-0.36, -0.16, -0.10], [0.36, 0.16, 0.075]])          # the trunk with the hips and the head, as a box: the arm must stay out of it
numbers = lambda text: np.array([float(v) for v in text.split()])


def turn(axis, a):
    c, s = math.cos(a), math.sin(a)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def load():
    """[(rotation, place, axis)] of the six joints, each seen from the link before it, the limits, and (kg, centre) of what each joint carries."""
    urdf = ET.parse(ROOT / "assets/d1_arm/d1.urdf").getroot()
    joints, links = {j.get("name"): j for j in urdf.findall("joint")}, {l.get("name"): l for l in urdf.findall("link")}
    frame = lambda j: (lambda r: turn((0, 0, 1), r[2]) @ turn((0, 1, 0), r[1]) @ turn((1, 0, 0), r[0]))(numbers(j.find("origin").get("rpy")))
    chain = [(frame(joints[n]), numbers(joints[n].find("origin").get("xyz")), numbers(joints[n].find("axis").get("xyz"))) for n in NAMES]
    limits = np.array([[float(joints[n].find("limit").get(k)) for k in ("lower", "upper", "effort")] for n in NAMES])
    weights = [(float(links[f"Link{i}"].find("inertial/mass").get("value")), numbers(links[f"Link{i}"].find("inertial/origin").get("xyz"))) for i in range(1, 7)]
    fingers = sum(float(links[n].find("inertial/mass").get("value")) for n in ("Link7_1", "Link7_2"))
    return chain, limits[:, 0], limits[:, 1], limits[:, 2], weights, fingers


CHAIN, LOW, HIGH, EFFORT, WEIGHTS, FINGERS = load()


def forward(q):
    """Places (7, 3) of the six joints and the grip point, the hand's rotation, the joints' axes (6, 3), and the links' (rotation, place)."""
    R, p, places, axes, links = np.eye(3), MOUNT.copy(), [], [], []
    for (R0, p0, axis), a in zip(CHAIN, q):
        p, R = p + R @ p0, R @ R0
        places.append(p)
        axes.append(R @ axis)
        R = R @ turn(axis, a)
        links.append((R, p))
    return np.array(places + [p + R[:, 2] * GRIP]), R, np.array(axes), links


def load_on_joints(q, kg=0.0):
    """Torque (Nm) each joint needs to hold this pose level, with `kg` at the grip point, as a share of what its motor can give."""
    places, R, axes, links = forward(q)
    heavy = [(m, p + r @ c) for (m, c), (r, p) in zip(WEIGHTS, links)] + [(FINGERS + kg, places[6])]
    need = [sum(np.cross(at - places[i], [0, 0, -9.81 * m]) for m, at in heavy[i:]) @ axes[i] for i in range(6)]
    return np.abs(need) / EFFORT


def clear_of_body(q, room=0.02):
    """Forearm, wrist and hand are outside the trunk."""
    places, *_ = forward(q)
    line = np.concatenate([np.linspace(a, b, 8) for a, b in zip(places[2:-1], places[3:])])
    return not ((line > BODY[0] - room) & (line < BODY[1] + room)).all(1).any()


def hand(q):
    """Points on the outside of the hand, the open fingers, the wrist and the elbow, seen from the body."""
    places, R, *_ = forward(q)
    corners = [(x, y, z) for x in (-0.038, 0.019) for y in (-0.066, 0.066) for z in (0, 0.076)] + [(0, -0.05, 0.126), (0, 0.05, 0.126)]
    return np.concatenate([places[5] + np.array(corners) @ R.T, places[2:5]])


def solve(point, approach, across=None, start=None, tries=12, seed=0):
    """Joint angles (6,) that bring the grip point there, or None. Without `start`: the solution that is easiest on the motors."""
    point, approach = np.asarray(point, float), np.asarray(approach, float) / np.linalg.norm(approach)
    across = None if across is None else np.asarray(across, float) / np.linalg.norm(across)

    def miss(q):
        places, R, *_ = forward(q)
        side = [] if across is None else 0.15 * (R[:, 1] - across)
        return np.concatenate([places[6] - point, 0.15 * (R[:, 2] - approach), side])

    rng, good = np.random.default_rng(seed), []
    starts = [np.asarray(start)] if start is not None else [FOLDED, np.array([0, 0, 0.5, 0, 0.5, 0])] + list(rng.uniform(LOW, HIGH, (tries, 6)))
    for q0 in starts:
        r = least_squares(miss, np.clip(q0, LOW + 1e-3, HIGH - 1e-3), bounds=(LOW, HIGH), xtol=1e-10, ftol=1e-10, max_nfev=120)
        if np.linalg.norm(r.fun[:3]) < 1e-3 and np.linalg.norm(r.fun[3:]) < 0.15 * 0.02 and clear_of_body(r.x):
            good.append(r.x)
    return min(good, key=lambda q: load_on_joints(q).max()) if good else None


def straight(q, to, steps=10):
    """Joint angles along a straight line from where the hand is to the point `to`, without turning the hand. None if it can't."""
    places, R, *_ = forward(q)
    way = []
    for k in range(1, steps + 1):
        q_next = solve(places[6] + (np.asarray(to) - places[6]) * k / steps, R[:, 2], R[:, 1], start=q)
        if q_next is None or np.abs(q_next - q).max() > 0.35:
            return None
        way.append(q := q_next)
    return np.array(way)


def main():
    rng, missed, worst = np.random.default_rng(1), 0, 0.0
    for _ in range(100):                                            # reachable by construction, so it has to be found again
        while True:
            q = rng.uniform(LOW, HIGH)
            if clear_of_body(q):
                break
        places, R, *_ = forward(q)
        found = solve(places[6], R[:, 2], R[:, 1])
        missed += found is None
        worst = worst if found is None else max(worst, float(np.linalg.norm(forward(found)[0][6] - places[6])))
    print(f"{'PASS' if missed <= 2 else 'FAIL'} 100 reachable places: {100 - missed} found, at most {worst * 1000:.2f} mm off")
    return missed > 2


if __name__ == "__main__":
    sys.exit(main())
