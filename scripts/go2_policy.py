"""The Go2's walking policies for one or many robots: assets/policies/go2_flat (FLAT) walks straight on the floors and stands still, but can't
climb. go2_moe (MOE) climbs the ramp, with its feet apart. go2_stairs (FILE) is the old one, which limps; kept for comparing. numpy only.
Every 20 ms it gets the body's motion, the 12 leg joints, the wanted speed and the ground height at 17 x 11 points around
the body, and returns 12 joint angles. torque() turns those into motor torques every 5 ms. Settings: the policy's training.
Another policy.npz may have 48 inputs (no ground heights) or 45 (no linear speed either), and may hold its own "stand", "scale",
"scan_offset", "order" (the policy's joints as indices into LEGS), "ang_vel_scale" and "joint_vel_scale".

Two other networks, named by "kind" in their policy.npz (assets/policies/go2_moe and go2_him; no ground heights, no body speed):
"moe" (wty-yy's MoE-CTS) looks at the last 10 observations, "him" (HIMLoco) at the last 6. Their gains and motor limits differ from
the others', so call policy.torque(), not torque(). reset() (or setting last) forgets the history."""
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent.parent / "assets/policies/go2_stairs/policy.npz"
FLAT = FILE.parent.parent / "go2_flat/policy.npz"
MOE = FILE.parent.parent / "go2_moe/policy.npz"
LEGS = [f"{leg}_{j}_joint" for j in ("hip", "thigh", "calf") for leg in ("FL", "FR", "RL", "RR")]  # joint order
STAND = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5], np.float32)
EFFORT, TOP_SPEED = np.array([23.7] * 8 + [45.43] * 4), np.array([30.1] * 8 + [15.7] * 4)
GX, GY = [v.ravel() for v in np.meshgrid(np.linspace(-0.8, 0.8, 17), np.linspace(-0.5, 0.5, 11))]
BY_LEG = np.array([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])  # "moe", "him": FL hip thigh calf, FR, RL, RR, as indices into LEGS


class SafeToStop:
    """The floors' policy, with the arm raised, often falls when it stops from walking back and left at once: 19 of 168 stops at 0.4 m/s, and now and
    then at 0.24. Other directions are fine. So it first walks left, then back (or the other way round), at 0.3 m/s at most.
    It keeps to one of the two until that part is done: changing many times a second would be walking back and left again."""
    LEFT, BACK, TOP = np.radians(85), np.radians(172), 0.3

    def __init__(self):
        self.way = None

    def __call__(self, cmd):
        speed, angle = float(np.hypot(*cmd[:2])), float(np.arctan2(cmd[1], cmd[0]))
        if speed < 0.01 or not self.LEFT < angle < self.BACK:
            self.way = None
            return cmd
        if self.way is None:
            self.way = self.LEFT if angle < np.radians(128) else self.BACK
        elif self.way == self.LEFT and angle > np.radians(162):
            self.way = self.BACK
        elif self.way == self.BACK and angle < np.radians(95):
            self.way = self.LEFT
        speed = min(speed, self.TOP)
        return np.array([speed * np.cos(self.way), speed * np.sin(self.way), cmd[2]], np.float32)


def rotation(quat):
    """Quaternions (n, 4) x y z w -> matrices (n, 3, 3)."""
    x, y, z, w = quat.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def elu(h):
    return np.where(h > 0, h, np.expm1(np.minimum(h, 0)))


def layers(w, name):
    return [(w[f"{name}.{i}.weight"], w[f"{name}.{i}.bias"]) for i in range(0, 8, 2) if f"{name}.{i}.weight" in w.files]


def mlp(net, h, last=False):
    """ELU between the layers; last: after the last one too."""
    for k, (weight, bias) in enumerate(net):
        h = h @ weight.T + bias
        if last or k < len(net) - 1:
            h = elu(h)
    return h


def torque(target, q, qd, kp=25.0, kd=0.5):
    """Motor model: less torque the faster the joint turns."""
    tau, v = kp * (target - q) - kd * qd, np.clip(qd, -2 * TOP_SPEED, 2 * TOP_SPEED)
    return np.clip(tau, np.maximum(EFFORT * (-1 - v / TOP_SPEED), -EFFORT), np.minimum(EFFORT * (1 - v / TOP_SPEED), EFFORT))


class Go2Policy:
    def __init__(self, n, ground, path=FILE):
        """ground(x, y, z): ground height at world positions (n, 187), for bodies at height z (n, 1)."""
        w = np.load(path)
        self.kind = str(w["kind"]) if "kind" in w.files else "mlp"
        self.n, self.ground = n, ground
        self.reset()
        self.kp, self.kd = (float(w[k]) if k in w.files else d for k, d in (("kp", 25.0), ("kd", 0.5)))
        self.motor = w["motor"] if "motor" in w.files else None
        self.stand, self.scale, self.offset, self.order, self.spin, self.pace = (w[k] if k in w.files else d for k, d in (
            ("stand", STAND), ("scale", 0.25), ("scan_offset", 0.5), ("order", np.arange(12)), ("ang_vel_scale", 1.0), ("joint_vel_scale", 1.0)))
        if self.kind == "mlp":
            self.net = [(w[f"actor.{i}.weight"], w[f"actor.{i}.bias"]) for i in (0, 2, 4, 6)]
            self.inputs = self.net[0][0].shape[1]
            return
        self.order, self.spin, self.pace, self.cmd_scale = BY_LEG, 0.25, 0.05, w["cmd_scale"]
        self.actor = layers(w, "actor")
        if self.kind == "moe":
            self.frames, self.gate, self.back = 10, layers(w, "gate"), layers(w, "back")
            self.experts = w["experts.weight"].reshape(8, 32, 256), w["experts.bias"].reshape(8, 32)
        else:
            assert self.kind == "him", self.kind
            self.frames, self.estimator = 6, layers(w, "estimator")

    @property
    def last(self):
        """The last action (n, 12). Setting it also forgets the earlier observations."""
        return self._last

    @last.setter
    def last(self, value):
        self._last, self.history = value, None

    def reset(self):
        self.last = np.zeros((self.n, 12), np.float32)

    def torque(self, target, q, qd):
        """Motor torques with this policy's gains and limits, every 5 ms."""
        if self.motor is None:
            return torque(target, q, qd, self.kp, self.kd)
        full, none, driving, braking = self.motor  # less than full torque above `full` rad/s, none at `none`
        tau = self.kp * (target - q) - self.kd * qd
        top = np.where(tau * qd > 0, driving, braking) * np.clip((none - np.abs(qd)) / (none - full), 0, 1)
        return np.clip(tau, -top, top)

    def network(self, now):
        """One observation (n, 45) -> action (n, 12), for the policies with a history."""
        if self.history is None:
            self.history = np.zeros((len(now), self.frames, 45), np.float32)  # oldest first, zeros as in training
        self.history = np.concatenate([self.history[:, 1:], now[:, None]], 1)
        if self.kind == "him":  # whole observations, newest first
            out = mlp(self.estimator, self.history[:, ::-1].reshape(len(now), -1))
            latent = out[:, 3:] / np.maximum(np.linalg.norm(out[:, 3:], axis=1, keepdims=True), 1e-12)
            return mlp(self.actor, np.concatenate([now, out[:, :3], latent], 1))
        edges = (0, 3, 6, 9, 21, 33, 45)  # each quantity's 10 values together, oldest first
        seen = np.concatenate([self.history[:, :, a:b].reshape(len(now), -1) for a, b in zip(edges, edges[1:])], 1)
        return self.moe(seen, now)

    def moe(self, seen, now):
        gate = mlp(self.gate, seen)
        gate = np.exp(gate - gate.max(1, keepdims=True))
        gate /= gate.sum(1, keepdims=True)
        shared = mlp(self.back, seen, last=True).reshape(len(now), 8, 256)
        latent = np.einsum("ne,neo->no", gate, np.einsum("eoi,nei->neo", self.experts[0], shared) + self.experts[1])
        latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1e-12)
        return mlp(self.actor, np.concatenate([latent, now], 1))

    def act(self, root, vel, q, qd, cmd):
        """root (n, 7) position + quaternion, vel (n, 6) world linear + angular, cmd (n, 3) vx vy turn -> joint angles (n, 12)."""
        R = rotation(root[:, 3:7])
        body = lambda v: np.einsum("nji,nj->ni", R, v)
        if self.kind == "mlp":
            seen = [body(vel[:, 3:6]) * self.spin, -R[:, 2, :], cmd, (q - self.stand)[:, self.order], qd[:, self.order] * self.pace, self.last]
            if self.inputs > 45:
                seen.insert(0, body(vel[:, :3]))
            if self.inputs > 48:
                yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
                c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
                ground = self.ground(root[:, 0:1] + c * GX - s * GY, root[:, 1:2] + s * GX + c * GY, root[:, 2:3])
                seen.append(np.clip(root[:, 2:3] - ground - self.offset, -1, 1))
            h = np.concatenate(seen, 1).astype(np.float32)
            h = mlp(self.net, h)
        else:
            now = [body(vel[:, 3:6]) * self.spin, -R[:, 2, :], cmd * self.cmd_scale, (q - self.stand)[:, self.order], qd[:, self.order] * self.pace, self.last]
            if self.kind == "him":  # the wanted speed comes first
                now.insert(0, now.pop(2))
            h = self.network(np.concatenate(now, 1).astype(np.float32))
            h = np.clip(h, -100, 100)
        self._last = h
        move = np.empty_like(h)
        move[:, self.order] = self.scale * h
        return self.stand + move
