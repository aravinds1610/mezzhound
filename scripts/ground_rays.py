"""Ground height around the robot, measured with rays in the simulator (Isaac Sim only)."""
import carb
import numpy as np
from omni.physx import get_physx_scene_query_interface


def ground_height(x, y, z, robot="/World/robot", above=0.5):
    """Height of the ground below each point (n, 187): the first thing a ray going down meets, starting `above` metres above the body
    (z, one per robot). Anything whose path starts with `robot` is skipped."""
    query, out = get_physx_scene_query_interface(), np.empty_like(x)
    for r in range(len(x)):
        top = float(z[r, 0]) + above
        for i, (px, py) in enumerate(zip(x[r].tolist(), y[r].tolist())):
            nearest = [3.0]

            def hit(h):
                if h.distance < nearest[0] and not h.rigid_body.startswith(robot):
                    nearest[0] = h.distance
                return True

            query.raycast_all(carb.Float3(px, py, top), carb.Float3(0, 0, -1), 3.0, hit)
            out[r, i] = top - nearest[0]
    return out


def hide_edges(height, limit=0.4):
    """The policy never saw a drop, railing or wall in training, and stops or falls when it does. So hide them, whichever side they
    are on: going outward from the body, a point that is more than `limit` above or below the last one keeps the last one's height.
    First along the middle line to the front and to the back, then from the middle line to both sides. Stair steps (0.15 m) stay."""
    rows = height.reshape(len(height), 11, 17).copy()       # left-right, back-front
    middle = rows[:, 5, :]
    for way in (range(9, 17), range(7, -1, -1)):
        last = middle[:, 8].copy()
        for k in way:
            last = middle[:, k] = np.where(np.abs(middle[:, k] - last) > limit, last, middle[:, k])
    middle = rows[:, 5:6, :]
    return np.where(np.abs(rows - middle) > limit, middle, rows).reshape(height.shape)
