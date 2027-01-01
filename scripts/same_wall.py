"""How far has the robot really walked since its last look? Worked out from two looks of the front camera, without asking the simulator.

Under the shelf the camera sees the wall behind the rack, from far and from near. The wall's distance and direction in the depth pictures give the way
ahead and the turn. The way sideways comes from things that stand in front of the wall, such as the posts of a railing, or else from the wall's
pattern in the colour pictures (bricks). Needs a flat wall, and one of these two; without them: None."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from find_box import FOCAL, MIDDLE, points_of

LOW, TOP = 0.10, 0.50                            # the part of the wall it uses: heights above the floor (m)
AT_MOST = 0.06                                   # looks for errors up to this (m). The bricks repeat every 20 cm or more
ALIKE = 0.5                                      # the patterns must match at least this well (1 = the same picture)
SHAPES = 0.002                                   # with this much difference (m) between the best place and the others, the shapes decide


@dataclass
class View:
    colour: np.ndarray        # picture
    depth: np.ndarray         # (m)
    R: np.ndarray             # the camera's directions as columns, as the robot believes them
    t: np.ndarray             # its place, as the robot believes it
    floor: float = 0.0        # the floor's height


def wall(view, to, side):
    """Points on the wall, and its line: distance along `to` = a + b * place along `side`."""
    p = points_of(np.isfinite(view.depth) & (view.depth > 0.3) & (view.depth < 4), view.depth, view.R, view.t)
    p = p[(p[:, 2] > view.floor + LOW) & (p[:, 2] < view.floor + TOP)]
    if len(p) < 3000:
        return None
    far = p[:, :2] @ to
    count, edges = np.histogram(far, np.arange(far.min(), far.max() + 0.1, 0.05))
    on = np.abs(far - edges[count.argmax()] - 0.025) < 0.10
    for _ in range(4):
        b, a = np.polyfit(p[on, :2] @ side, far[on], 1)
        off = far - a - b * (p[:, :2] @ side)
        on = np.abs(off) < max(0.01, 2.5 * np.median(np.abs(off[on])))
    return (p[on], a, b) if on.sum() > 3000 else None


def pattern(colour):
    """Grey picture without its slow changes of light, such as shadows."""
    grey = cv2.cvtColor(colour, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.log(cv2.GaussianBlur(grey, (0, 0), 1.0) + 4) - np.log(cv2.GaussianBlur(grey, (0, 0), 12) + 4)


def sample(picture, p, view):
    """The picture's values where these points are seen; NaN outside of it."""
    q = (p - view.t) @ view.R
    u, v = (FOCAL * q[:, i] / q[:, 2] + MIDDLE[i] - 0.5 for i in (0, 1))
    return cv2.remap(picture, u.astype(np.float32)[None], v.astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=float("nan"))[0]


def error(before, now):
    """How wrong the robot's idea of its place now is, compared with its idea at the look before: (turn in rad, shift (x, y) in m, likeness).
    Right is: turn the camera's R about the upright axis by `turn`, then add the shift to its place. None if the wall doesn't tell."""
    ahead = math.atan2(before.R[1, 2], before.R[0, 2])
    to, side = np.array([math.cos(ahead), math.sin(ahead)]), np.array([-math.sin(ahead), math.cos(ahead)])
    was, sees = wall(before, to, side), wall(now, to, side)
    if was is None or sees is None:
        return None
    turn = math.atan(sees[2]) - math.atan(was[2])                         # the wall can't have turned: the robot has
    c, s = math.cos(turn), math.sin(turn)
    fixed = View(now.colour, now.depth, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ now.R, now.t.copy(), now.floor)
    sees = wall(fixed, to, side)
    if sees is None:
        return None
    at = float(now.t[:2] @ side)
    fixed.t[:2] += to * (was[1] + was[2] * at - sees[1] - sees[2] * at)
    here, there, depth = pattern(now.colour), pattern(before.colour), np.nan_to_num(before.depth, nan=99, posinf=99).astype(np.float32)
    p = points_of(np.isfinite(now.depth) & (now.depth > 0.3) & (now.depth < 4), now.depth, fixed.R, fixed.t)
    p = p[(p[:, 2] > now.floor + LOW) & (p[:, 2] < now.floor + TOP)][::3]                  # the wall and everything in front of it
    mine, tries, like, gap = sample(here, p, fixed), np.arange(-AT_MOST, AT_MOST + 1e-9, 0.001), [], []
    for by in tries:                                                     # slide what it sees now sideways, until it fits what it saw before
        q = p + np.array([*(side * by), 0])
        was_there, other = sample(depth, q, before), sample(there, q, before)
        off = np.abs(was_there - ((q - before.t) @ before.R)[:, 2])
        seen = np.isfinite(was_there) & (was_there < 50)
        ok = seen & (off < 0.06) & np.isfinite(mine) & np.isfinite(other)                   # only where nothing else stands in the way
        flat = ok.sum() < 1000 or min(mine[ok].std(), other[ok].std()) < 1e-3              # nothing to compare
        like.append(-1.0 if flat else np.corrcoef(mine[ok], other[ok])[0, 1])
        gap.append(np.minimum(off[seen], 0.15).mean() if seen.sum() > 1000 else 0.15)
    by_shapes = np.median(gap) - min(gap) > SHAPES
    best = int(np.argmin(gap) if by_shapes else np.argmax(like))
    shift = fixed.t[:2] - now.t[:2] + side * tries[best]
    if best in (0, len(tries) - 1) or np.hypot(*shift) > 1.5 * AT_MOST or not (by_shapes or like[best] > ALIKE):
        return None
    return turn, shift, float(like[best])
