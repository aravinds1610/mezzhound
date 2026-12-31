"""How far is the robot from anything solid? Its outline from above against the building's 3D model (maps/truth.npz). numpy and scipy only."""
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
FRONT, BACK, SIDE = 0.36, 0.40, 0.22          # from the robot's middle (m), feet included; the same outline as in config/nav2.yaml
s = np.linspace(-1, 1, 16)
OUTLINE = np.concatenate([[[(FRONT + BACK) / 2 * k + (FRONT - BACK) / 2, side * SIDE] for k in s for side in (-1, 1)],
                          [[end, SIDE * k] for k in s for end in (FRONT, -BACK)]])


class Clearance:
    def __init__(self, floor):
        with np.load(ROOT / "maps/truth.npz") as t:
            self.x0, self.y0, self.res = float(t["x0"]), float(t["y0"]), float(t["res"])
            solid = t["state"][{"ground": 0, "upper": 2}[floor]] == 100
        self.room = np.maximum(ndimage.distance_transform_edt(~solid) * self.res - self.res / 2, 0)

    def __call__(self, x, y, yaw):
        """Smallest distance (m) from the outline to anything solid, for one or many poses. 0: touching."""
        x, y, yaw = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (x, y, yaw))
        px = x + np.cos(yaw) * OUTLINE[:, 0] - np.sin(yaw) * OUTLINE[:, 1]
        py = y + np.sin(yaw) * OUTLINE[:, 0] + np.cos(yaw) * OUTLINE[:, 1]
        i, j = np.floor((px - self.x0) / self.res).astype(int), np.floor((py - self.y0) / self.res).astype(int)
        inside = (i >= 0) & (i < self.room.shape[1]) & (j >= 0) & (j < self.room.shape[0])
        return np.where(inside, self.room[j.clip(0, self.room.shape[0] - 1), i.clip(0, self.room.shape[1] - 1)], 0).min(1)
