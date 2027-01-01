"""The Go2's walking policies for one or many robots: assets/policies/go2_stairs (FILE) climbs the ramp, go2_flat (FLAT) walks straight on the floors
and stands still, but can't climb. numpy only.
Every 20 ms it gets the body's motion, the 12 leg joints, the wanted speed and the ground height at 17 x 11 points around
the body, and returns 12 joint angles. torque() turns those into motor torques every 5 ms. Settings: the policy's training.
Another policy.npz may have 48 inputs (no ground heights) or 45 (no linear speed either), and may hold its own "stand", "scale",
"scan_offset", "order" (the policy's joints as indices into LEGS), "ang_vel_scale" and "joint_vel_scale"."""
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent.parent / "assets/policies/go2_stairs/policy.npz"
FLAT = FILE.parent.parent / "go2_flat/policy.npz"
LEGS = [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]  # joint order
STAND = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5], np.float32)
EFFORT, TOP_SPEED = np.array([23.7] * 8 + [45.43] * 4), np.array([30.1] * 8 + [15.7] * 4)
GX, GY = [v.ravel() for v in np.meshgrid(np.linspace(-0.8, 0.8, 17), np.linspace(-0.5, 0.5, 11))]


def rotation(quat):
    """Quaternions (n, 4) x y z w -> matrices (n, 3, 3)."""
    x, y, z, w = quat.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def torque(target, q, qd):
    """Motor model: less torque the faster the joint turns."""
    tau, v = 25.0 * (target - q) - 0.5 * qd, np.clip(qd, -2 * TOP_SPEED, 2 * TOP_SPEED)
    return np.clip(tau, np.maximum(EFFORT * (-1 - v / TOP_SPEED), -EFFORT), np.minimum(EFFORT * (1 - v / TOP_SPEED), EFFORT))


class Go2Policy:
    def __init__(self, n, ground, path=FILE):
        """ground(x, y, z): ground height at world positions (n, 187), for bodies at height z (n, 1)."""
        w = np.load(path)
        self.net = [(w[f"actor.{i}.weight"], w[f"actor.{i}.bias"]) for i in (0, 2, 4, 6)]
        self.ground, self.last = ground, np.zeros((n, 12), np.float32)
        self.inputs = self.net[0][0].shape[1]
        self.stand, self.scale, self.offset, self.order, self.spin, self.pace = (w[k] if k in w.files else d for k, d in (
            ("stand", STAND), ("scale", 0.25), ("scan_offset", 0.5), ("order", np.arange(12)), ("ang_vel_scale", 1.0), ("joint_vel_scale", 1.0)))

    def act(self, root, vel, q, qd, cmd):
        """root (n, 7) position + quaternion, vel (n, 6) world linear + angular, cmd (n, 3) vx vy turn -> joint angles (n, 12)."""
        R = rotation(root[:, 3:7])
        body = lambda v: np.einsum("nji,nj->ni", R, v)
        seen = [body(vel[:, 3:6]) * self.spin, -R[:, 2, :], cmd, (q - self.stand)[:, self.order], qd[:, self.order] * self.pace, self.last]
        if self.inputs > 45:
            seen.insert(0, body(vel[:, :3]))
        if self.inputs > 48:
            yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
            c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
            ground = self.ground(root[:, 0:1] + c * GX - s * GY, root[:, 1:2] + s * GX + c * GY, root[:, 2:3])
            seen.append(np.clip(root[:, 2:3] - ground - self.offset, -1, 1))
        h = np.concatenate(seen, 1).astype(np.float32)
        for k, (weight, bias) in enumerate(self.net):
            h = h @ weight.T + bias
            if k < 3:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        self.last = h
        move = np.empty_like(h)
        move[:, self.order] = self.scale * h
        return self.stand + move
