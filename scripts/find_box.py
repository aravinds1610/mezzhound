"""Where are the small coloured boxes? Worked out from one colour picture and its depth picture, without an AI model and without asking the simulator.

Colour finds the pixels, depth turns them into points, and the known size of a box (10 x 6 x 8 cm) gives its middle and its direction. Things of the same
colour but another size, such as the blue bin, are turned down. numpy, scipy and OpenCV only."""
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

LONG, WIDE, HIGH = 0.10, 0.06, 0.08                                       # a box (m)
FOCAL, MIDDLE = 14.0 / 20.955 * 640, (320.0, 240.0)                       # the camera: 640 x 480 pictures (also in /camera_info)
HUES = {"red": [(0, 6), (174, 180)], "yellow": [(20, 34)], "green": [(50, 85)], "blue": [(105, 125)]}       # OpenCV counts hues from 0 to 180
VIVID, BRIGHT = 150, 60                                                   # cardboard and wood are paler, orange paint has another hue, the rack's red guards are darker
NOISE = 0.005                                                             # a real depth camera's error per pixel: this x distance^2 (m), as an Intel RealSense's (assumed)
# The front camera seen from the body: its directions right, down and ahead as columns, and its place
FRONT_CAM = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]]), np.array([0.35, 0.0, 0.05])


@dataclass
class Box:
    colour: str
    middle: np.ndarray        # x, y, z
    yaw: float                # the long side's direction, -90 to 90 degrees
    pixels: int
    miss: float               # how well the known size fits the points (m)
    sure_of_yaw: bool         # False if just one side was seen: then it is assumed to face the camera


def like_a_real_camera(depth, rng):
    """The simulator's depth is perfect. This adds what a real camera gets wrong: noise that grows with the distance, steps of 1 mm, and no value at edges."""
    jump = cv2.morphologyEx(np.nan_to_num(depth, posinf=99), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0.05 * depth
    noisy = np.round(depth + rng.normal(size=depth.shape) * NOISE * depth**2, 3)
    return np.where(jump & (rng.random(depth.shape) < 0.5), np.nan, noisy).astype(np.float32)


def points_of(mask, depth, R, t):
    v, u = np.nonzero(mask)
    z = depth[v, u]
    return np.stack([(u + 0.5 - MIDDLE[0]) / FOCAL * z, (v + 0.5 - MIDDLE[1]) / FOCAL * z, z], 1) @ R.T + t


def fit(p, eye):
    """The place and direction (x, y, yaw) of a box of the known size that explains these points best."""
    top = np.percentile(p[:, 2], 98)
    sides = p[p[:, 2] < top - 0.008]
    roof = p[p[:, 2] >= top - 0.008]
    sides, roof = (s[:: max(1, len(s) // 300)] for s in (sides, roof))
    look = p[:, :2].mean(0) - eye[:2]
    look, half = look / np.linalg.norm(look), np.array([LONG, WIDE]) / 2

    def miss(v):
        c, s = math.cos(v[2]), math.sin(v[2])
        local = lambda q: np.abs(np.stack([(q[:, 0] - v[0]) * c + (q[:, 1] - v[1]) * s, -(q[:, 0] - v[0]) * s + (q[:, 1] - v[1]) * c], 1)) - half
        a, b = local(sides), local(roof)
        edge = np.where(a.max(1) > 0, np.hypot(*np.maximum(a, 0).T), a.max(1))            # the sides' points lie on the outline
        return np.concatenate([edge, np.hypot(*np.maximum(b, 0).T)])                      # the roof's anywhere inside

    best, facing = None, math.atan2(look[1], look[0])
    for turn in np.radians([0, 90, 30, -30, 60, -60]):
        deep = abs(math.cos(turn)) * LONG / 2 + abs(math.sin(turn)) * WIDE / 2
        near = p[:, :2][np.argsort(p[:, :2] @ look)[: max(5, len(p) // 10)]].mean(0)
        side = np.array([-look[1], look[0]])
        start = near + look * deep + side * (np.median(p[:, :2] @ side) - near @ side)
        r = least_squares(miss, [*start, facing + turn], loss="soft_l1", f_scale=0.003, x_scale=[0.01, 0.01, 0.2], max_nfev=60)
        ahead = (r.x[:2] - near) @ look > 0                                               # the middle lies behind what is seen
        score = float(np.sqrt(np.mean(r.fun**2))) + (0 if ahead else 1)
        if best is None or score < best[1] - 2e-4:
            best = r.x, score
    return best[0], best[1], top


def find(rgb, depth, R, t, colours=HUES, least=40):
    """Boxes in one picture. R, t: the camera's directions (columns right, down, ahead) and place, in any frame whose z points up."""
    hsv, found = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), []
    seen = np.isfinite(depth) & (depth > 0.05) & (depth < 4.0) & (hsv[..., 1] >= VIVID) & (hsv[..., 2] >= BRIGHT)
    for colour in colours:
        mask = np.any([(hsv[..., 0] >= a) & (hsv[..., 0] <= b) for a, b in HUES[colour]], axis=0) & seen
        count, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
        for k in range(1, count):
            if stats[k, cv2.CC_STAT_AREA] < least:
                continue
            x, y, w, h = stats[k, :4]
            if min(x, y) <= 0 or x + w >= 640 or y + h >= 480:                           # cut off by the picture's edge
                continue
            one = label == k
            inner = cv2.erode(one.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            p = points_of(inner if inner.sum() >= 20 else one, depth, R, t)
            p = p[np.abs(p - np.median(p, 0)).max(1) < 0.12]
            if len(p) < 15 or np.ptp(np.percentile(p[:, 2], [1, 99])) > HIGH + 0.05 or np.linalg.norm(np.ptp(np.percentile(p[:, :2], [2, 98], axis=0), axis=0)) > 0.16:
                continue                                                                  # too big
            (cx, cy, yaw), miss, top = fit(p, t)
            if miss > 0.006 + NOISE * np.linalg.norm(p.mean(0) - t)**2:
                continue
            flat = p[:, :2] - p[:, :2].mean(0)
            width = np.linalg.svd(flat[:: max(1, len(flat) // 500)], compute_uv=False) / math.sqrt(len(flat[:: max(1, len(flat) // 500)]))
            yaw = (math.degrees(yaw) + 90) % 180 - 90
            found.append(Box(colour, np.array([cx, cy, top - HIGH / 2]), yaw, int(stats[k, cv2.CC_STAT_AREA]), miss, bool(width[1] > 0.004)))
    return sorted(found, key=lambda b: -b.pixels)
