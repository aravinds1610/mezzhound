"""Runs felipemohr's published Spot policies (third_party/IsaacLab-Quadruped-Tasks). Inputs follow their env.yaml.
"vision" policies also get a height map: how high the ground is at 17 x 11 points around the body."""
import numpy as np
import onnxruntime as ort

# Isaac Lab lists the joints as all hx, all hy, all kn; the simulator script lists them leg by leg
TO_LAB = np.array([0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11])
STAND = np.array([0.1, 0.9, -1.5, -0.1, 0.9, -1.5, 0.1, 1.1, -1.5, -0.1, 1.1, -1.5], np.float32)  # leg by leg
GX, GY = [g.ravel() for g in np.meshgrid(np.linspace(-0.8, 0.8, 17), np.linspace(-0.5, 0.5, 11))]


class StairPolicy:
    """ground(x, y) must return the ground height at arrays of world positions."""

    def __init__(self, path, ground):
        self.ground = ground
        if str(path).endswith(".npz"):  # plain network weights
            w = np.load(path)
            self.net, self.vision = [(w[f"actor.{i}.weight"], w[f"actor.{i}.bias"]) for i in (0, 2, 4, 6)], True
        else:
            self.net = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.vision = self.net.get_inputs()[0].shape[1] == 235
        self.reset()

    def reset(self):
        self.last, self.n, self.scan = np.zeros(12, np.float32), 0, None

    def query(self, cmd, v, w, g, q, qd, pos, yaw):
        """50 Hz. Body-frame velocities and gravity, 12 leg joints; returns 12 joint targets."""
        obs = [cmd, v, w, g, (q - STAND)[TO_LAB], qd[TO_LAB], self.last]
        if self.vision:
            if self.n % 5 == 0:  # the height map refreshes at 10 Hz, as in training
                c, s = np.cos(yaw), np.sin(yaw)
                self.scan = np.clip(pos[2] - self.ground(pos[0] + c * GX - s * GY, pos[1] + s * GX + c * GY) - 0.5, -1, 1)
            obs.append(self.scan)
        self.n += 1
        x = np.concatenate(obs).astype(np.float32)
        if isinstance(self.net, list):
            for i, (weight, bias) in enumerate(self.net):
                x = weight @ x + bias
                if i < 3:
                    x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
            self.last = x
        else:
            self.last = self.net.run(None, {"obs": x[None]})[0][0]
        target = STAND.copy()
        target[TO_LAB] += 0.2 * self.last
        return target
