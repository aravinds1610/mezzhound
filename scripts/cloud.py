"""Puts the lidar's points in their place in the building. Used by check_lidar.py and, later, the mapper. numpy only."""
import numpy as np

TURN = 0.1        # the lidar's turn (s). Isaac Sim draws it in pieces, each seen from one position of the robot. Measured on two drives
PIECES = ((0.0, 0.0), (0.010, 0.010), (0.060, 0.060))   # (31 Dec 2026): (beams fired from this moment of the turn on, robot position at)
# With other times the walking robot's rocking tilts far beams: floor 10 m away then looks like something solid.


def seen_from(t):
    """The moment whose robot position belongs to a beam fired at time t."""
    turn = np.floor(t / TURN + 1e-6) * TURN
    into, moment = t - turn, turn.copy()
    for begins, position in PIECES:
        moment = np.where(into >= begins - 1e-7, turn + position, moment)
    return moment


def unpack(msg):
    """PointCloud2 -> points seen from the lidar (n, 3) and the time of each one (s)."""
    at = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
    xyz = raw[:, at["x"]:at["x"] + 12].copy().view(np.float32).astype(float)
    t = raw[:, at["timestamp"]:at["timestamp"] + 8].copy().view(np.uint64)[:, 0] * 1e-9
    good = np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0.3)
    return xyz[good], t[good]


def place(xyz, t, poses, mount, by_frame=True):
    """poses: rows of time, x, y, z, qx, qy, qz, qw from /odom, in order. mount: base_link -> lidar (m). Returns points in the building."""
    if by_frame:
        t = seen_from(t)
    q = poses[:, 4:8].copy()
    flip = np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))      # q and -q are the same direction: keep one of them
    q[1:] *= flip[:, None]
    p = np.column_stack([np.interp(t, poses[:, 0], poses[:, j]) for j in (1, 2, 3)])
    q = np.column_stack([np.interp(t, poses[:, 0], q[:, j]) for j in range(4)])
    q /= np.linalg.norm(q, axis=1)[:, None]
    v, u, w = xyz + np.asarray(mount), q[:, :3], q[:, 3:]
    c = 2 * np.cross(u, v)
    return v + w * c + np.cross(u, c) + p
