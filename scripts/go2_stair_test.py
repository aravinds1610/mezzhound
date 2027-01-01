"""Can a Go2 climb stairs with a published policy? Many Go2s at once, each on its own staircase (up, 1.5 m landing, down).
  ~/isaacsim/python.sh scripts/go2_stair_test.py [--rises 0.15] [--arms none] [--repeat 8] [--out go2]
--arms real: the Go2 with the full D1 arm model (scripts/build_robot.py), not mixable with the others.
--arms d1 d1_heavy x5: only the arm's weight, fixed on the back, without a shape. Writes runs/OUT.json and runs/OUT.png
--policy A.npz B.npz: several policies in one start, each on its own robots, everything else the same.
--gait 6: flat ground, walk straight at --speeds for 6 s without steering and measure how it walks (--repeat robots). In the same start,
--curves N robots walk a 6 s curve and then stand, --spots N turn on the spot for 4 s and then stand. --shots: side and front pictures.
On a ramp or stairs the walk is also measured ON the slope, going up and going down separately; --shots: pictures of each policy's first robot there."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

# arm: kg, centre of mass above the body (m), size of the box it is treated as (m)
ARMS = {"none": None, "real": None, "real_5cm": None, "real_10cm": None,  # 5cm, 10cm: mounted further forward (build_robot.py --forward)
        "real_rigid": None,                                          # the arm as fixed weight in the body (training/build_training_robot.py)
        "d1": (2.37, (0.0, 0.0, 0.13), (0.35, 0.12, 0.12)),          # retailers' weight; position is a guess (folded)
        "d1_heavy": (3.15, (0.0, 0.0, 0.13), (0.35, 0.12, 0.12)),    # weight used by Lukasterixx/D1Training
        "x5": (3.99, (0.094, -0.001, 0.323), (0.30, 0.12, 0.30))}    # weight and centre from lemonoscar/go2-x5-stairs
ap = argparse.ArgumentParser()
ap.add_argument("--rises", type=float, nargs="*", default=[0.15])
ap.add_argument("--arms", nargs="*", default=["none"], choices=list(ARMS))
ap.add_argument("--repeat", type=int, default=8)
ap.add_argument("--speeds", type=float, nargs="*", default=[0.8, 0.5])
ap.add_argument("--turns", type=float, nargs="*", help="flat ground instead: walk --walk s at --speeds, then turn on the spot at these rates (rad/s); 0 with --creep 0: stop and stand")
ap.add_argument("--nvidia", choices=["open", "closed"], help="up the first flight of the warehouse staircase instead; closed: solid blocks under the steps")
ap.add_argument("--rays", action="store_true", help="measure the ground with rays, as run_sim.py does, instead of from known heights")
ap.add_argument("--above", type=float, default=0.5, help="with --rays: they start this far above the body")
ap.add_argument("--edges", choices=["seen", "hidden"], default="seen", help="hidden: use ground_rays.hide_edges")
ap.add_argument("--half-width", type=float, default=0.8, help="known heights: the stairs end this far from their middle")
ap.add_argument("--sharp", action="store_true", help="steer as climb_test.py does")
ap.add_argument("--creep", type=float, nargs="*", default=[0.0], help="forward speeds while turning, with --turns")
ap.add_argument("--turn-seconds", type=float, default=4.0, help="with --turns: how long to turn")
ap.add_argument("--walk", type=float, default=3.0, help="with --turns: how long to walk before the turn (s)")
ap.add_argument("--stagger", type=float, default=0.0, help="with --turns: spread the start of the turn over this many seconds, so robots turn at different moments in their step")
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--tread", type=float, default=0.4)
ap.add_argument("--then-stand", type=float, default=0.0, help="with --turns: stop after the turn and stand this long (s)")
ap.add_argument("--left-only", action="store_true", help="with --turns: everyone turns left, instead of every other robot right")
ap.add_argument("--window", action="store_true", help="show it in a window at normal speed; the window stays open at the end")
ap.add_argument("--pause", type=float, default=0.0, help="with --turns: stop and stand this long (s) before the turn")
ap.add_argument("--bursts", action="store_true", help="with --turns: turn 0.7 s, stand 0.5 s, and so on, as with a keyboard (--turn-seconds is the total)")
ap.add_argument("--ramp", type=float, nargs=2, metavar=("LENGTH", "HEIGHT"), help="a smooth ramp up and down instead of stairs (m)")
ap.add_argument("--policy", type=Path, nargs="*", help="other policy.npz files than go2_policy.FILE; several: each gets its own robots")
ap.add_argument("--from", dest="floor", type=Path, help="with a ramp or stairs: this policy until 0.5 m before it and again after it, --policy in between; the one taking over starts afresh, as in run_sim.py")
ap.add_argument("--out", default="go2")
ap.add_argument("--gait", type=float, default=0.0, help="flat ground instead: walk straight for this long (s), with no steering, and measure the walk")
ap.add_argument("--curves", type=int, default=0, help="with --gait: this many robots walk 0.3 m/s turning 0.5 rad/s for 6 s, then stand --then-stand s")
ap.add_argument("--spots", type=int, default=0, help="with --gait: this many robots turn on the spot at 0.5 rad/s for 4 s, then stand --then-stand s")
ap.add_argument("--shots", action="store_true", help="pictures of each policy's first robot, runs/OUT_P_side_N.png and OUT_P_front_N.png (on a slope: OUT_P_up_side_N.png ...)")
args, _ = ap.parse_known_args()
app = SimulationApp({"headless": not args.window, "width": 1280, "height": 720, "multi_gpu": False})

import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import warp as wp  # noqa: E402
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager  # noqa: E402
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ROBOTS = {a: ROOT / f"worlds/go2_d1{a[4:]}.usd" if a.startswith("real") else ROOT / "assets/nvidia/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd" for a in ARMS}
if len({a.startswith("real") for a in args.arms}) > 1:
    sys.exit("[go2] robots with and without the real arm model can't be mixed in one run")
FOLDED = {"Joint2": -1.5, "Joint3": 1.5}
sys.path.insert(0, str(ROOT / "scripts"))
from go2_policy import FILE, LEGS, STAND, Go2Policy, rotation  # noqa: E402
if args.ramp:                                                # handled as one very long and high step, with a slope for a front
    args.steps, args.tread, args.rises, args.half_width = 1, args.ramp[0], [args.ramp[1]], 0.9
LANDING, X0, LANE = 1.5, 1.2, 1.8 if args.window else 5.0 if args.gait else 3.6 if args.nvidia or args.turns else 2.2
LENGTH = 2 * args.steps * args.tread + LANDING
END = X0 + LENGTH + 0.5 if not args.nvidia else X0 + 11 * args.tread + 0.7  # there: on the landing
runs = [dict(rise=r, arm=a, speed=args.speeds[k % len(args.speeds)]) for r in args.rises for a in args.arms for k in range(args.repeat)]
if args.turns:
    runs = [dict(rise=0.0, arm=a, speed=args.speeds[0], turn=w * (1 if args.left_only else (-1) ** k), creep=c) for a in args.arms for w in args.turns for c in args.creep for k in range(args.repeat)]
    for j, r in enumerate(runs):                             # evenly spread; left and right turns get the same start times
        r["turn_start"] = 1 + args.walk + args.stagger * (j % args.repeat // 2) / max(1, (args.repeat + 1) // 2)
FILES = args.policy or [FILE]
if args.turns and len(FILES) > 1:
    sys.exit("[go2] --turns takes one policy at a time; use --gait with --curves and --spots to compare several")
NAMES = [f.stem if f.stem != "policy" else f.parent.name for f in map(Path, FILES)]
if args.gait:                                                # the command of a robot: what it does (kind) and when
    runs = []
    for a in args.arms:
        for kind, n, vx, w, seconds in (("gait", args.repeat, args.speeds[0], 0.0, 0.0), ("curve", args.curves, 0.3, 0.5, 6.0), ("spot", args.spots, 0.0, 0.5, 4.0)):
            for k in range(n):                               # walk straight 2 s, then turn; left and right alike
                start = 3.0 + 1.2 * (k // 2) / max(1, (n + 1) // 2)
                runs.append(dict(rise=0.0, arm=a, speed=args.speeds[0], kind=kind, creep=vx, turn=w * (-1) ** k, turn_start=start, stop=start + seconds))
one = len(runs)                                              # robots per policy
runs = [dict(r, policy=name) for name in NAMES for r in runs]
N = len(runs)
TURN_START, STOP = (np.array([r.get(k, 4.0) for r in runs]) for k in ("turn_start", "stop"))
KIND = np.array([r.get("kind", "") for r in runs])
T_END = max([3 + args.gait] + [r["stop"] + args.then_stand for r in runs if r.get("kind") in ("curve", "spot")])
TURN, CREEP = (np.array([r.get(k, 0.0) for r in runs]) for k in ("turn", "creep"))
RISE, SPEED = np.array([r["rise"] for r in runs]), np.array([r["speed"] for r in runs])
LANES = (np.arange(N) - (N - 1) / 2) * LANE
rng = np.random.default_rng(0)
Y_START, YAW_START = np.tile(rng.uniform(-0.05, 0.05, one), len(FILES)), np.tile(rng.uniform(-0.087, 0.087, one), len(FILES))  # not all start perfectly straight

# ---- stage
omni.usd.get_context().new_stage()
st = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
scene = UsdPhysics.Scene.Define(st, "/World/physicsScene").GetPrim()
scene.AddAppliedSchema("PhysxSceneAPI")
scene.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
scene.CreateAttribute("physxScene:broadphaseType", Sdf.ValueTypeNames.Token).Set("MBP")
grip = UsdShade.Material.Define(st, "/World/grip")          # training: feet 0.8 / 0.6 on ground 1.0, multiplied
g = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
g.CreateStaticFrictionAttr(0.8)
g.CreateDynamicFrictionAttr(0.6)
grip.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
grip.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("max")
light = UsdLux.DomeLight.Define(st, "/World/light")
light.CreateIntensityAttr(350)
light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)  # dark background


def box(path, lo, hi, shade):
    c = UsdGeom.Cube.Define(st, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*[(a + b) / 2 for a, b in zip(lo, hi)]))
    c.AddScaleOp().Set(Gf.Vec3f(*[b - a for a, b in zip(lo, hi)]))
    c.CreateDisplayColorAttr([Gf.Vec3f(shade)])
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(grip, UsdShade.Tokens.weakerThanDescendants, "physics")


def add_arm(base, kg, at, dims):
    """Add the arm's weight to the body: total mass, shifted centre of mass, combined inertia."""
    m = UsdPhysics.MassAPI(base)
    m0, c0 = m.GetMassAttr().Get(), np.array(m.GetCenterOfMassAttr().Get(), float)
    quat = m.GetPrincipalAxesAttr().Get()
    R = np.array(Gf.Matrix3d(Gf.Quatd(quat))).T              # USD matrices are for row vectors
    I0 = R @ np.diag(np.array(m.GetDiagonalInertiaAttr().Get(), float)) @ R.T
    a, b, c = dims
    I1, c1 = kg / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b]), np.array(at)
    total = m0 + kg
    com = (m0 * c0 + kg * c1) / total
    shift = lambda mass, d: mass * (d @ d * np.eye(3) - np.outer(d, d))
    w, V = np.linalg.eigh(I0 + shift(m0, c0 - com) + I1 + shift(kg, c1 - com))
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    m.GetMassAttr().Set(float(total))
    m.GetCenterOfMassAttr().Set(Gf.Vec3f(*map(float, com)))
    m.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, w)))
    m.GetPrincipalAxesAttr().Set(Gf.Quatf(Gf.Matrix3d(*V.T.ravel().tolist()).ExtractRotation().GetQuat()))


box("/World/floor", (-5, LANES[0] - 5, -0.2), (END + 5, LANES[-1] + 5, 0), 0.10)
for i, r in enumerate(runs):
    if args.ramp:
        m = UsdGeom.Mesh.Define(st, f"/World/stairs{i}/ramp")
        side = [(X0, 0.0), (X0 + args.tread, r["rise"]), (X0 + args.tread + LANDING, r["rise"]), (X0 + LENGTH, 0.0)]
        m.CreatePointsAttr([Gf.Vec3f(px, LANES[i] + dy, pz) for dy in (-0.9, 0.9) for px, pz in side])
        m.CreateFaceVertexCountsAttr([4] * 6)
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 7, 6, 5, 4, 0, 4, 5, 1, 1, 5, 6, 2, 2, 6, 7, 3, 3, 7, 4, 0])
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateDisplayColorAttr([Gf.Vec3f(0.2)])
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(grip, UsdShade.Tokens.weakerThanDescendants, "physics")
    for k in range(0 if args.turns or args.gait or args.nvidia or args.ramp else args.steps):
        box(f"/World/stairs{i}/s{k}", (X0 + k * args.tread, LANES[i] - 0.8, k * r["rise"]),
            (X0 + LENGTH - k * args.tread, LANES[i] + 0.8, (k + 1) * r["rise"]), 0.16 + 0.015 * k)
    if args.nvidia:                                          # turned round, so that the first flight goes up along +x
        x = UsdGeom.Xform.Define(st, f"/World/nv{i}")
        x.AddTranslateOp().Set(Gf.Vec3d(X0, LANES[i] + 0.75, 0))
        x.AddRotateZOp().Set(180.0)
        st.DefinePrim(f"/World/nv{i}/a").GetReferences().AddReference(str(ROOT / "assets/nvidia/Isaac/Environments/Office/Props/SM_StairsSmall.usd"))
        for k in range(11 if args.nvidia == "closed" else 0):
            box(f"/World/fill{i}/s{k}", (X0 + k * args.tread + 0.01, LANES[i] - 0.65, k * 0.15), (X0 + 11 * args.tread, LANES[i] + 0.65, (k + 1) * 0.15 - 0.005), 0.2)
    x = UsdGeom.Xform.Define(st, f"/World/robots/r{i:03d}")
    x.AddTranslateOp().Set(Gf.Vec3d(0, LANES[i] + Y_START[i], 0.335))
    x.AddRotateZOp().Set(math.degrees(YAW_START[i]))
    robot = st.DefinePrim(f"/World/robots/r{i:03d}/go2")
    robot.GetReferences().AddReference(str(ROBOTS[r["arm"]]))
    base = st.GetPrimAtPath(f"/World/robots/r{i:03d}/go2/base")
    base.AddAppliedSchema("PhysxArticulationAPI")
    base.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    base.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(4)
    base.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(0)
    if ARMS[r["arm"]]:
        add_arm(base, *ARMS[r["arm"]])
mid = N // 2
cam = UsdGeom.Camera.Define(st, "/World/cam")
cam.CreateFocalLengthAttr(18.0)
eye, at = ((-15.0, 0.0, 8.0), (1.5, 0.0, 0.0)) if args.window else ((-2.5, LANES[mid] - 5.5, 3.2), (4.0, LANES[mid] + 1.5, 0.8))
cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(0, 0, 1)).GetInverse())
for _ in range(10):
    app.update()

def ground(x, y, z):
    """Height of the ground under each scan point, per robot."""
    k = np.minimum(np.floor((x - X0) / args.tread) + 1, np.floor((X0 + LENGTH - x) / args.tread) + 1).clip(0, args.steps)
    if args.nvidia:
        k = np.floor((x - X0) / args.tread + 1).clip(0, 12)
    if args.ramp:
        k = (np.minimum(x - X0, X0 + LENGTH - x) / args.tread).clip(0, 1)
    near = np.round((y - LANES[0]) / LANE).astype(int).clip(0, N - 1)
    return np.where(np.abs(y - LANES[near]) <= args.half_width, k * RISE[near], 0.0)


S = {"art": None, "n": 0}
result, far, tilt, when = [None] * N, np.zeros(N), np.zeros(N), np.zeros(N)
turned, turn_at, dy_at, overshoot = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
nose = {"walking": [np.zeros(N), np.zeros(N)], "after": [np.zeros(N), np.zeros(N)]}  # sum and count of the nose-up angle (deg)
if args.rays:
    from ground_rays import ground_height, hide_edges
    known, wrong = ground, []

    def ground(x, y, z):
        out = ground_height(x, y, z, "/World/robots", args.above)
        d = out - known(x, y, z)
        wrong.append([(d > 0.1).mean(), (d < -0.1).mean(), d.max(), d.min()])
        return hide_edges(out) if args.edges == "hidden" else out
policies = [(slice(k * one, (k + 1) * one), Go2Policy(one, ground, f)) for k, f in enumerate(FILES)]
floors = [Go2Policy(one, ground, args.floor) for _ in FILES] if args.floor else []
on_floor = np.full(N, bool(args.floor))                      # --from: robots that the floor's policy is walking now
STANDS = np.concatenate([np.tile(p.stand, (one, 1)) for _, p in policies]).astype(np.float32)
target = STANDS.copy()
fell, fell_at = np.zeros(N, bool), np.zeros(N)                # ever, also after a result is in
stop_at, wander, heading = np.zeros((N, 2)), np.zeros(N), np.zeros((N, 2))  # --gait: where it stopped, how far it got, heading at start and end of the turn
gait = []                                                    # --gait: one sample per policy step
SLOPE_END = X0 + args.steps * args.tread                     # where the way up ends
ON = {"up": (X0 + 0.3, SLOPE_END - 0.3), "down": (SLOPE_END + LANDING + 0.3, X0 + LENGTH - 0.3)}  # the body is here: all feet on the slope
SLOPE = math.degrees(math.atan2(args.rises[0], args.tread)) if args.rises else 0.0
slope_walk, fell_x = [], np.full(N, np.nan)                  # one sample per policy step on a ramp or stairs; where each robot fell


def step(dt, ctx):
    try:
        control()
    except Exception:  # Kit would only log it and carry on: stop instead
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


def torques(q, qd):
    """Each policy's own gains and motor limits."""
    tau = np.concatenate([p.torque(target[k], q[k], qd[k]) for k, p in policies])
    for (k, _), p in zip(policies, floors):
        tau[k] = np.where(on_floor[k, None], p.torque(target[k], q[k], qd[k]), tau[k])
    return tau


def control():
    global target
    if S["art"] is None:
        view = SimulationManager.get_physics_simulation_view()
        if view is None:
            return
        art = view.create_articulation_view("/World/robots/*/go2/base")
        if art is None or art.shared_metatype is None:       # physics was restarted while the window was loading: try again
            S["retries"] = S.get("retries", 0) + 1
            if S["retries"] > 400:
                raise RuntimeError("could not connect to the robots")
            return
        names, dev = list(art.shared_metatype.dof_names), art.get_dof_positions().device
        assert art.count == N, art.count
        idx, legs = wp.array(np.arange(N), dtype=wp.uint32, device=dev), np.array([names.index(j) for j in LEGS])
        q = art.get_dof_positions().numpy().copy()
        q[:, legs] = STANDS
        for j, a in FOLDED.items():
            if j in names:
                q[:, names.index(j)] = a
        order = np.argsort(np.argsort(art.get_root_transforms().numpy()[:, 1]))
        assert (order == np.arange(N)).all(), "robots are not in lane order"
        root, vel = art.get_root_transforms().numpy().copy(), art.get_root_velocities().numpy()
        print(f"[go2] before the reset: height {root[:, 2].min():.2f}..{root[:, 2].max():.2f} m, speed up to {np.abs(vel[:, :3]).max():.1f} m/s, "
              f"{np.abs(vel[:, 3:]).max():.1f} rad/s", flush=True)
        # the model file has straight legs, longer than the start height: the floor has already pushed the robots by now
        root[:, 0], root[:, 1], root[:, 2] = 0, LANES + Y_START, 0.335
        root[:, 3:7] = np.stack([0 * YAW_START, 0 * YAW_START, np.sin(YAW_START / 2), np.cos(YAW_START / 2)], 1)
        art.set_root_transforms(wp.array(root, dtype=wp.float32, device=dev), idx)
        art.set_root_velocities(wp.zeros((N, 6), dtype=wp.float32, device=dev), idx)
        art.set_dof_positions(wp.array(q, dtype=wp.float32, device=dev), idx)
        art.set_dof_velocities(wp.zeros(q.shape, dtype=wp.float32, device=dev), idx)
        S.update(art=art, dev=dev, idx=idx, legs=legs, ndof=len(names))
        if not args.turns:
            links = list(art.shared_metatype.link_names)
            S["calf"] = "FL_foot" not in links
            S["feet"] = [links.index(f"{f}_calf" if S["calf"] else f"{f}_foot") for f in ("FL", "FR", "RL", "RR")]
        kg = art.get_masses().numpy().sum(1)
        print("[go2] weights:", {r["arm"]: round(float(m), 2) for r, m in zip(runs, kg)}, flush=True)
        return
    art, n = S["art"], S["n"]
    q, qd = art.get_dof_positions().numpy()[:, S["legs"]], art.get_dof_velocities().numpy()[:, S["legs"]]
    if n % 4 == 0:
        root, vel = art.get_root_transforms().numpy(), art.get_root_velocities().numpy()
        R = rotation(root[:, 3:7])
        grav = -R[:, 2, :]
        yaw, px, dy, t = np.arctan2(R[:, 1, 0], R[:, 0, 0]), root[:, 0], root[:, 1] - LANES, n / 200
        open_ = np.array([r is None for r in result])
        far[open_] = np.maximum(far, px)[open_]
        tilt[open_] = np.maximum(tilt, np.degrees(np.arccos(np.clip(-grav[:, 2], -1, 1))))[open_]
        now = (-grav[:, 2] < 0.5) & (t > 0.5) & ~fell
        fell[now], fell_at[now], fell_x[now] = True, t, px[now]
        for i in np.flatnonzero(open_ & (not args.gait)):
            r = ("FELL" if -grav[i, 2] < 0.5 else "OK" if px[i] > END else "WALKED OFF THE SIDE" if abs(dy[i]) > (0.65 if args.nvidia else 1.6 if args.turns else 0.8)
                 else ("OK" if t > TURN_START[i] + args.turn_seconds + args.then_stand else None) if args.turns else "STUCK" if t > 1 + 2 * END / SPEED[i] else None)
            if r:
                result[i], when[i] = r, t
        go = np.array([r is None for r in result]) & (t > 1)
        cmd = np.stack([SPEED * go, 0 * SPEED, np.clip(0.5 * (np.clip(-dy, -0.5, 0.5) - yaw), -1, 1) * go], 1)
        if args.sharp:
            error = np.arctan2(-dy, 0.6) - yaw
            cmd = np.stack([SPEED * (1 - np.abs(error)) * go, 0 * SPEED, np.clip(2 * error, -0.5, 0.5) * go], 1)
        if args.turns:
            turning, since = t > TURN_START, t - TURN_START
            up = np.degrees(np.arcsin(np.clip(R[:, 2, 0], -1, 1)))
            for key, now in (("walking", (t > 2) & ~turning), ("after", (since > 1) & open_)):
                nose[key][0] += np.where(now, up, 0)
                nose[key][1] += now
            turn_at[~turning], dy_at[~turning] = px[~turning], dy[~turning]
            tilt[~turning] = 0             # count the tilt from the start of the turn
            overshoot[turning] = np.maximum(overshoot, np.hypot(px - turn_at, dy - dy_at))[turning]
            turned[:] += np.where((since > 1) & (since <= 4), vel[:, 5] * 0.02 / 3, 0)  # mean turning speed over 3 s
            cmd = np.where(turning[:, None], np.stack([CREEP, 0 * TURN, TURN], 1) * (since <= args.turn_seconds)[:, None], cmd)
            if args.bursts:
                cmd = np.where((turning & (since % 1.2 > 0.7))[:, None], 0, cmd)
            cmd = np.where((~turning & (since > -args.pause))[:, None], 0, cmd)
        if not args.gait and not args.turns and not args.nvidia:
            on = (go & ~fell)[:, None] & np.stack([(px > a) & (px < b) for a, b in ON.values()], 1)  # robot, up/down
            if on.any():
                link = art.get_link_transforms().numpy()[:, S["feet"]]
                feet = link[..., :3].copy()
                if S["calf"]:
                    feet += -0.213 * np.stack([rotation(link[:, k, 3:7])[:, :, 2] for k in range(4)], 1)
                rel = feet - root[:, None, :3]
                turned_ = np.cos(yaw)[:, None] * rel[..., 1] - np.sin(yaw)[:, None] * rel[..., 0]  # to the left of the body's middle
                slope_walk.append(dict(on=on, x=px.copy(), dy=dy.copy(), yaw=yaw.copy(), pitch=np.degrees(np.arcsin(np.clip(R[:, 2, 0], -1, 1))),
                                       roll=np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2])), left=turned_, below=np.einsum("nki,ni->nk", rel, R[:, :, 2]),
                                       over=(root[:, 2] - ground(root[:, 0:1], root[:, 1:2], root[:, 2:3])[:, 0]) * math.cos(math.radians(SLOPE)),
                                       tilt=np.degrees(np.arccos(np.clip(-grav[:, 2], -1, 1)))))
        if args.gait:
            turning = (t > TURN_START) & (t <= STOP) & (KIND != "gait")
            cmd = np.where(turning[:, None], np.stack([CREEP, 0 * TURN, TURN], 1), np.stack([SPEED, 0 * SPEED, 0 * SPEED], 1))
            cmd = np.where(((t <= 1) | ((t > STOP) & (KIND != "gait")))[:, None], 0, cmd)
            at = root[:, :2]
            heading[t <= TURN_START, 0] = heading[t <= TURN_START, 1] = yaw[t <= TURN_START]
            heading[turning, 1] += np.angle(np.exp(1j * (yaw[turning] - heading[turning, 1])))  # unwrapped
            stop_at[t <= STOP + 1] = at[t <= STOP + 1]
            now = (t > STOP + 1) & (t <= STOP + args.then_stand) & (KIND != "gait")
            wander[now] = np.maximum(wander, np.hypot(*(at - stop_at).T))[now]
            if 3 <= t <= 3 + args.gait:                      # the first 2 s of walking are for getting going
                link = art.get_link_transforms().numpy()[:, S["feet"]]
                feet = link[..., :3].copy()
                if S["calf"]:                                # no foot bodies: the foot is 0.213 m down the calf
                    feet += -0.213 * np.stack([rotation(link[:, k, 3:7])[:, :, 2] for k in range(4)], 1)
                gait.append(dict(pos=root[:, :3].copy(), yaw=yaw.copy(), pitch=np.degrees(np.arcsin(np.clip(R[:, 2, 0], -1, 1))),
                                 roll=np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2])), feet=feet,
                                 load=(np.abs(torques(q, qd)) / np.array([23.7] * 8 + [45.43] * 4)).max(1)))
            if t >= T_END:
                result[:] = ["FELL" if f else "OK" for f in fell]
        if t >= 0.5:  # first just hold the standing pose, so the policy starts with all feet on the floor
            for k, p in policies:
                target[k] = p.act(root[k], vel[k], q[k], qd[k], cmd[k])
            for (k, p), floor in zip(policies, floors):      # --from: both run, and the one not walking forgets
                on_floor[k] = (px[k] < X0 - 0.5) | (px[k] > X0 + LENGTH + 0.2)
                target[k] = np.where(on_floor[k, None], floor.act(root[k], vel[k], q[k], qd[k], cmd[k]), target[k])
                for who, off in ((p, on_floor[k]), (floor, ~on_floor[k])):
                    who.last[off] = 0
                    if getattr(who, "history", None) is not None:
                        who.history[off] = 0
    tau = np.zeros((N, S["ndof"]), np.float32)
    tau[:, S["legs"]] = torques(q, qd)
    art.set_dof_actuation_forces(wp.array(tau, dtype=wp.float32, device=S["dev"]), S["idx"])
    S["n"] += 1


carb.settings.get_settings().set("/persistent/simulation/minFrameRate", 4)
SimulationManager.setup_simulation(dt=1 / 200)
cb = SimulationManager.register_callback(step, event=SimulationEvent.PHYSICS_PRE_STEP)
RenderingManager.set_dt(1 / 20 if args.window else 0.1)
vp = get_active_viewport()
vp.camera_path = "/World/cam"
shot = 0
def look(eye, at):
    cam.GetPrim().GetAttribute("xformOp:transform").Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, at)), Gf.Vec3d(0, 0, 1)).GetInverse())


taken = {}                                                   # pictures on a slope: (policy, up or down) -> updates so far
if args.shots:
    cam.GetFocalLengthAttr().Set(24.0)
    RenderingManager.set_dt(0.05)
omni.timeline.get_timeline_interface().play()
wall, snapped = time.time(), False
while None in result and time.time() - wall < (780 if args.gait else 240):
    app.update()
    if args.window:                            # not faster than real time
        time.sleep(max(0.0, S["n"] / 200 - (time.time() - wall)))
    if args.shots and not args.gait and S["art"] is not None:
        pos = S["art"].get_root_transforms().numpy()[:, :3]
        for p, name in enumerate(NAMES):
            x, y, z = map(float, pos[p * one])
            part = "up" if X0 + 0.4 * args.steps * args.tread < x < SLOPE_END else "down" if SLOPE_END + LANDING + 0.4 * args.steps * args.tread < x < X0 + LENGTH else None
            k = taken.get((name, part), 0)
            if part is None or k >= 32 or fell[p * one]:
                continue
            view, j = ("side", k) if k < 16 else ("front", k - 16)
            if view == "side":
                look((x + 0.05, y - 1.6, z + 0.15), (x, y, z - 0.08))
            else:
                ahead = float(ground(np.full((N, 1), x + 1.6), np.full((N, 1), y), None)[p * one, 0])
                look((x + 1.6, y, max(z + 0.15, ahead + 0.4)), (x, y, z - 0.06))
            if j >= 4 and j % 3 == 1:
                capture_viewport_to_file(vp, str(ROOT / f"runs/{args.out}_{name}_{part}_{view}_{(j - 4) // 3}.png"))
            taken[(name, part)] = k + 1
            break                                            # one camera: one robot at a time
    if args.shots and args.gait and S["n"] > 200 * 5 and shot < 32 * len(FILES):  # per policy: follow its first robot, 4 pictures from the side, 4 from the front
        p, k = divmod(shot, 32)
        x, y, _ = S["art"].get_root_transforms().numpy()[p * one, :3]
        view, k = ("side", k) if k < 16 else ("front", k - 16)
        eye = (x + 0.05, y - 1.5, 0.45) if view == "side" else (x + 1.6, y, 0.45)
        cam.GetPrim().GetAttribute("xformOp:transform").Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(float(x), float(y), 0.27), Gf.Vec3d(0, 0, 1)).GetInverse())
        if k >= 4 and k % 3 == 1:
            capture_viewport_to_file(vp, str(ROOT / f"runs/{args.out}_{NAMES[p]}_{view}_{(k - 4) // 3}.png"))
        shot += 1
    if not args.shots and not snapped and S["n"] > 200 * 6:
        snapped = True
        capture_viewport_to_file(vp, str(ROOT / f"runs/{args.out}.png"))
for i, r in enumerate(runs):
    r.update(result=result[i] or "NOT FINISHED", reached_m=round(float(far[i]), 2), of_m=round(END, 2), max_tilt_deg=round(float(tilt[i])), seconds=round(float(when[i]), 1))
(ROOT / f"runs/{args.out}.json").write_text(json.dumps({"steps": args.steps, "tread": args.tread, "runs": runs}, indent=1))


def walk_of(g):
    """How the --gait robots in g (time first, then robot) walked; left: positive."""
    yaw, T = np.unwrap(g["yaw"], axis=0), (len(g["yaw"]) - 1) * 0.02
    d = np.diff(g["pos"][..., :2], axis=0)
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    ahead, left = (c * d[..., 0] + s * d[..., 1]).sum(0), (c * d[..., 1] - s * d[..., 0]).sum(0)
    end = g["pos"][-1, :, :2] - g["pos"][0, :, :2]
    off = np.cos(yaw[0]) * end[:, 1] - np.sin(yaw[0]) * end[:, 0]  # beside the line it started on
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    rel = g["feet"][..., :2] - g["pos"][:, :, None, :2]
    fx, fy = c * rel[..., 0] + s * rel[..., 1], c * rel[..., 1] - s * rel[..., 0]
    lift = 100 * (np.percentile(g["feet"][..., 2], 98, axis=0) - np.percentile(g["feet"][..., 2], 2, axis=0))  # robot, foot
    return {"speed_m_s": ahead / T, "sideways_cm_per_m": 100 * off / np.maximum(np.hypot(*end.T), 0.1), "heading_drift_deg": np.degrees(yaw[-1] - yaw[0]),
            "crab_deg": np.degrees(np.arctan2(left, ahead)), "nose_up_deg": g["pitch"].mean(0), "pitch_swing_deg": g["pitch"].std(0),
            "roll_deg": g["roll"].mean(0), "roll_swing_deg": g["roll"].std(0), "height_cm": 100 * g["pos"][..., 2].mean(0), "motor_load_pct": 100 * np.percentile(g["load"], 98, axis=0),
            **{f"lift_{f}_cm": lift[:, k] for k, f in enumerate(("FL", "FR", "RL", "RR"))},
            "front_apart_cm": 100 * (fy[..., 0] - fy[..., 1]).mean(0), "hind_apart_cm": 100 * (fy[..., 2] - fy[..., 3]).mean(0),
            "front_pair_off_centre_cm": 100 * (fy[..., 0] + fy[..., 1]).mean(0) / 2, "hind_pair_off_centre_cm": 100 * (fy[..., 2] + fy[..., 3]).mean(0) / 2,
            "front_left_ahead_cm": 100 * (fx[..., 0] - fx[..., 1]).mean(0), "hind_left_ahead_cm": 100 * (fx[..., 2] - fx[..., 3]).mean(0),
            "front_lift_L_minus_R_cm": lift[:, 0] - lift[:, 1], "hind_lift_L_minus_R_cm": lift[:, 2] - lift[:, 3]}


if args.gait:
    for _ in range(10):                                      # lets the last picture be written
        app.update()
    g = {k: np.stack([s[k] for s in gait]) for k in gait[0]}
    table, falls = {}, {}
    for p, name in enumerate(NAMES):
        mine = np.arange(p * one, (p + 1) * one)
        walkers = mine[(KIND[mine] == "gait") & ~fell[mine]]
        table[name] = {k: float(v.mean()) for k, v in walk_of({k: v[:, walkers] for k, v in g.items()}).items()} if len(walkers) else {}
        for kind in ("gait", "curve", "spot"):
            i = mine[KIND[mine] == kind]
            if not len(i):
                continue
            up = i[~fell[i]]
            f = falls.setdefault(name, {})[kind] = {"robots": len(i), "fell": int(fell[i].sum()), "fell_while_standing": int((fell[i] & (fell_at[i] > STOP[i])).sum())}
            if kind != "gait" and len(up):
                w = wander[up]
                f.update(wander_median_m=float(np.median(w)), wander_worst_m=float(w.max()), over_30cm=int((w > 0.3).sum()), over_1m=int((w > 1).sum()),
                         turned_deg=float(np.degrees(np.abs(heading[up, 1] - heading[up, 0])).mean()), asked_deg=float(np.degrees(np.abs(TURN[up]) * (STOP - TURN_START)[up]).mean()))
    print(f"[go2] straight at {SPEED[0]} m/s for {args.gait:.0f} s, arm {args.arms}; mean over the robots still up. Left is positive.", flush=True)
    print(f"[go2]   {'':26s}" + "".join(f"{n[:14]:>15s}" for n in NAMES), flush=True)
    for k in next((v for v in table.values() if v), {}):
        print(f"[go2]   {k:26s}" + "".join(f"{table[n].get(k, float('nan')):15.2f}" for n in NAMES), flush=True)
    for name, kinds in falls.items():
        for kind, f in kinds.items():
            print(f"[go2] {name} {kind}: " + ", ".join(f"{k} {round(v, 2)}" for k, v in f.items()), flush=True)
    (ROOT / f"runs/{args.out}.json").write_text(json.dumps({"gait": table, "falls": falls, "runs": runs}, indent=1))
    print(f"[go2] {S['n'] / 200:.0f} s simulated in {time.time() - wall:.0f} s", flush=True)
    os._exit(0)
for w in args.turns or []:
    for a in args.arms:
        for c in args.creep:
            for s, side in ((1, "left"), (-1, "right")):
                k = [i for i, r in enumerate(runs) if (r["turn"], r["arm"], r["creep"]) == (s * w, a, c)]
                if not k:
                    continue
                ok = [i for i in k if result[i] == "OK"]
                print(f"[go2] turn {side} {args.turn_seconds:.0f} s at {w} rad/s, moving {c:+.1f} m/s, arm {a}: {len(ok)}/{len(k)} OK, tilt {np.median(tilt[k]):.0f} (worst {tilt[k].max():.0f}) deg, "
                      f"really turned at {np.mean(turned[ok]) if ok else np.nan:.2f} rad/s, moved {np.median(overshoot[k]):.2f} (worst {overshoot[k].max():.2f}) m", flush=True)
                print("[go2]   nose-up angle, mean (deg):", {key: round(float(a[k].sum() / max(1, b[k].sum())), 1) for key, (a, b) in nose.items()}, flush=True)
                if args.stagger:
                    print("[go2]   turn start (s): tilt (deg)", {round(float(TURN_START[i]), 2): f"{tilt[i]:.0f}" + ("" if result[i] == "OK" else f" {result[i]} at {when[i]:.1f}") for i in k}, flush=True)
while args.window and app.is_running():        # keep the window until it is closed
    app.update()
if args.turns:
    os._exit(0)
for rise, name in ((rise, name) for rise in args.rises for name in NAMES):
    for a in args.arms:
        rs = [r for r in runs if (r["rise"], r["arm"], r["policy"]) == (rise, a, name)]
        bad = {k: sum(r["result"] == k for r in rs) for k in sorted({r["result"] for r in rs} - {"OK"})}
        up = sum(r["reached_m"] > X0 + args.steps * args.tread + 0.4 for r in rs)
        print(f"[go2] {name}: {rise * 100:.0f} cm, arm {a}: up and down {len(rs) - sum(bad.values())}/{len(rs)}, reached the top {up}/{len(rs)}, worst tilt {max(r['max_tilt_deg'] for r in rs)} deg {bad or ''}", flush=True)
def on_slope(g, i, part):
    """How robot i walked ON the slope, going up or down (g: time first, then robot)."""
    m = g["on"][:, i, part]
    if m.sum() < 100:                                        # under 2 s there: not a walk
        return None
    x, dy, left = g["x"][m, i], g["dy"][m, i], g["left"][m, i]
    lift = 100 * (np.percentile(g["below"][m, i], 98, axis=0) - np.percentile(g["below"][m, i], 2, axis=0))  # foot travel towards the body
    return {"front_apart_cm": 100 * (left[:, 0] - left[:, 1]).mean(), "hind_apart_cm": 100 * (left[:, 2] - left[:, 3]).mean(),
            "lift_mean_cm": lift.mean(), "lift_least_foot_cm": lift.min(), "lift_front_L_minus_R_cm": lift[0] - lift[1], "lift_hind_L_minus_R_cm": lift[2] - lift[3],
            "pitch_to_slope_deg": g["pitch"][m, i].mean() - (SLOPE if part == 0 else -SLOPE), "pitch_swing_deg": g["pitch"][m, i].std(),
            "roll_deg": g["roll"][m, i].mean(), "roll_swing_deg": g["roll"][m, i].std(), "height_over_slope_cm": 100 * g["over"][m, i].mean(),
            "yaw_off_deg": np.degrees(np.abs(g["yaw"][m, i])).mean(), "sideways_cm_per_m": 100 * abs(dy[-1] - dy[0]) / max(abs(x[-1] - x[0]), 0.1),
            "off_middle_worst_m": np.abs(dy).max(), "speed_m_s": (x[-1] - x[0]) / (m.sum() * 0.02)}


slope_table = {}
if slope_walk:
    g = {k: np.stack([s[k] for s in slope_walk]) for k in slope_walk[0]}
    for part, side in enumerate(("up", "down")):
        for p, name in enumerate(NAMES):
            mine = range(p * one, (p + 1) * one)
            got = [w for w in (on_slope(g, i, part) for i in mine) if w]
            fallen = sum(bool(fell[i]) and (fell_x[i] < SLOPE_END + LANDING / 2) == (part == 0) for i in mine)
            row = {"robots_measured": len(got), "fell": fallen, "worst_tilt_deg": float(max((g["tilt"][g["on"][:, i, part], i].max() for i in mine if g["on"][:, i, part].any()), default=float("nan")))}
            row.update({k: float(np.mean([w[k] for w in got])) for k in (got[0] if got else {})})
            slope_table.setdefault(name, {})[side] = row
    print(f"[go2] on the slope ({SLOPE:.1f} deg), at {SPEED[0]} m/s, arm {args.arms}; pitch: nose above parallel to the slope is positive", flush=True)
    print(f"[go2]   {'':26s}" + "".join(f"{n[:10] + ' ' + s:>17s}" for n in NAMES for s in ("up", "down")), flush=True)
    for k in max((t[s] for t in slope_table.values() for s in t), key=len):
        print(f"[go2]   {k:26s}" + "".join(f"{slope_table[n][s].get(k, float('nan')):17.2f}" for n in NAMES for s in ("up", "down")), flush=True)
    (ROOT / f"runs/{args.out}.json").write_text(json.dumps({"steps": args.steps, "tread": args.tread, "on_slope": slope_table, "runs": runs}, indent=1))
if args.rays:
    w = np.array(wrong)
    print(f"[go2] rays against known heights: {w[:, 0].mean():.1%} of points too high (worst {w[:, 2].max():+.2f} m), {w[:, 1].mean():.1%} too low (worst {w[:, 3].min():+.2f} m)", flush=True)
for v in args.speeds:
    rs = [r for r in runs if r["speed"] == v]
    print(f"[go2] at {v} m/s: {sum(r['result'] == 'OK' for r in rs)}/{len(rs)}", [(r["result"], r["reached_m"], r["seconds"]) for r in rs if r["result"] != "OK"], flush=True)
print(f"[go2] {S['n'] / 200:.0f} s simulated in {time.time() - wall:.0f} s", flush=True)
os._exit(0)
