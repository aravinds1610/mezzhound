"""Can a Go2 climb stairs with a published policy? Many Go2s at once, each on its own staircase (up, 1.5 m landing, down).
  ~/isaacsim/python.sh scripts/go2_stair_test.py [--rises 0.15] [--arms none] [--repeat 8] [--out go2]
--arms real: the Go2 with the full D1 arm model (scripts/build_robot.py), not mixable with the others.
--arms d1 d1_heavy x5: only the arm's weight, fixed on the back, without a shape. Writes runs/OUT.json and runs/OUT.png"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

# arm: kg, centre of mass above the body (m), size of the box it is treated as (m)
ARMS = {"none": None, "real": None,
        "d1": (2.37, (0.0, 0.0, 0.13), (0.35, 0.12, 0.12)),          # retailers' weight; position is a guess (folded)
        "d1_heavy": (3.15, (0.0, 0.0, 0.13), (0.35, 0.12, 0.12)),    # weight used by Lukasterixx/D1Training
        "x5": (3.99, (0.094, -0.001, 0.323), (0.30, 0.12, 0.30))}    # weight and centre from lemonoscar/go2-x5-stairs
ap = argparse.ArgumentParser()
ap.add_argument("--rises", type=float, nargs="*", default=[0.15])
ap.add_argument("--arms", nargs="*", default=["none"], choices=list(ARMS))
ap.add_argument("--repeat", type=int, default=8)
ap.add_argument("--speeds", type=float, nargs="*", default=[0.8, 0.5])
ap.add_argument("--turns", type=float, nargs="*", help="flat ground instead: walk 3 s at --speeds, then turn on the spot at these rates (rad/s)")
ap.add_argument("--nvidia", choices=["open", "closed"], help="up the first flight of the warehouse staircase instead; closed: solid blocks under the steps")
ap.add_argument("--rays", action="store_true", help="measure the ground with rays, as run_sim.py does, instead of from known heights")
ap.add_argument("--above", type=float, default=0.5, help="with --rays: they start this far above the body")
ap.add_argument("--edges", choices=["seen", "hidden"], default="seen", help="hidden: use ground_rays.hide_edges")
ap.add_argument("--half-width", type=float, default=0.8, help="known heights: the stairs end this far from their middle")
ap.add_argument("--sharp", action="store_true", help="steer as climb_test.py does")
ap.add_argument("--creep", type=float, nargs="*", default=[0.0], help="forward speeds while turning, with --turns")
ap.add_argument("--turn-seconds", type=float, default=4.0, help="with --turns: how long to turn")
ap.add_argument("--stagger", type=float, default=0.0, help="with --turns: spread the start of the turn over this many seconds, so robots turn at different moments in their step")
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--tread", type=float, default=0.4)
ap.add_argument("--out", default="go2")
args, _ = ap.parse_known_args()
app = SimulationApp({"headless": True, "width": 1280, "height": 720, "multi_gpu": False})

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
GO2 = ROOT / ("worlds/go2_d1.usd" if "real" in args.arms else "assets/nvidia/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd")
FOLDED = {"Joint2": -1.5, "Joint3": 1.5}
sys.path.insert(0, str(ROOT / "scripts"))
from go2_policy import LEGS, STAND, Go2Policy, rotation, torque  # noqa: E402
LANDING, X0, LANE = 1.5, 1.2, 3.6 if args.nvidia or args.turns else 2.2
LENGTH = 2 * args.steps * args.tread + LANDING
END = X0 + LENGTH + 0.5 if not args.nvidia else X0 + 11 * args.tread + 0.7  # there: on the landing
runs = [dict(rise=r, arm=a, speed=args.speeds[k % len(args.speeds)]) for r in args.rises for a in args.arms for k in range(args.repeat)]
if args.turns:
    runs = [dict(rise=0.0, arm=a, speed=args.speeds[0], turn=w * (-1) ** k, creep=c) for a in args.arms for w in args.turns for c in args.creep for k in range(args.repeat)]
    for j, r in enumerate(runs):                             # evenly spread; left and right turns get the same start times
        r["turn_start"] = 4 + args.stagger * (j % args.repeat // 2) / max(1, (args.repeat + 1) // 2)
N = len(runs)
TURN_START = np.array([r.get("turn_start", 4.0) for r in runs])
TURN, CREEP = (np.array([r.get(k, 0.0) for r in runs]) for k in ("turn", "creep"))
RISE, SPEED = np.array([r["rise"] for r in runs]), np.array([r["speed"] for r in runs])
LANES = (np.arange(N) - (N - 1) / 2) * LANE
rng = np.random.default_rng(0)
Y_START, YAW_START = rng.uniform(-0.05, 0.05, N), rng.uniform(-0.087, 0.087, N)  # not all start perfectly straight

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
UsdLux.DomeLight.Define(st, "/World/light").CreateIntensityAttr(350)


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
    for k in range(0 if args.turns or args.nvidia else args.steps):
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
    robot.GetReferences().AddReference(str(GO2))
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
cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(-2.5, LANES[mid] - 5.5, 3.2), Gf.Vec3d(4.0, LANES[mid] + 1.5, 0.8), Gf.Vec3d(0, 0, 1)).GetInverse())
for _ in range(10):
    app.update()

def ground(x, y, z):
    """Height of the ground under each scan point, per robot."""
    k = np.minimum(np.floor((x - X0) / args.tread) + 1, np.floor((X0 + LENGTH - x) / args.tread) + 1).clip(0, args.steps)
    if args.nvidia:
        k = np.floor((x - X0) / args.tread + 1).clip(0, 12)
    near = np.round((y - LANES[0]) / LANE).astype(int).clip(0, N - 1)
    return np.where(np.abs(y - LANES[near]) <= args.half_width, k * RISE[near], 0.0)


S = {"art": None, "n": 0}
result, far, tilt, when = [None] * N, np.zeros(N), np.zeros(N), np.zeros(N)
turned, turn_at, dy_at, overshoot = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
if args.rays:
    from ground_rays import ground_height, hide_edges
    known, wrong = ground, []

    def ground(x, y, z):
        out = ground_height(x, y, z, "/World/robots", args.above)
        d = out - known(x, y, z)
        wrong.append([(d > 0.1).mean(), (d < -0.1).mean(), d.max(), d.min()])
        return hide_edges(out) if args.edges == "hidden" else out
policy, target = Go2Policy(N, ground), np.tile(STAND, (N, 1))


def step(dt, ctx):
    try:
        control()
    except Exception:  # Kit would only log it and carry on: stop instead
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)


def control():
    global target
    if S["art"] is None:
        view = SimulationManager.get_physics_simulation_view()
        if view is None:
            return
        art = view.create_articulation_view("/World/robots/*/go2/base")
        names, dev = list(art.shared_metatype.dof_names), art.get_dof_positions().device
        assert art.count == N, art.count
        idx, legs = wp.array(np.arange(N), dtype=wp.uint32, device=dev), np.array([names.index(j) for j in LEGS])
        q = art.get_dof_positions().numpy().copy()
        q[:, legs] = STAND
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
        for i in np.flatnonzero(open_):
            r = ("FELL" if -grav[i, 2] < 0.5 else "OK" if px[i] > END else "WALKED OFF THE SIDE" if abs(dy[i]) > (0.65 if args.nvidia else 1.6 if args.turns else 0.8)
                 else ("OK" if t > TURN_START[i] + args.turn_seconds else None) if args.turns else "STUCK" if t > 1 + 2 * END / SPEED[i] else None)
            if r:
                result[i], when[i] = r, t
        go = np.array([r is None for r in result]) & (t > 1)
        cmd = np.stack([SPEED * go, 0 * SPEED, np.clip(0.5 * (np.clip(-dy, -0.5, 0.5) - yaw), -1, 1) * go], 1)
        if args.sharp:
            error = np.arctan2(-dy, 0.6) - yaw
            cmd = np.stack([SPEED * (1 - np.abs(error)) * go, 0 * SPEED, np.clip(2 * error, -0.5, 0.5) * go], 1)
        if args.turns:
            turning, since = t > TURN_START, t - TURN_START
            turn_at[~turning], dy_at[~turning] = px[~turning], dy[~turning]
            tilt[~turning] = 0             # count the tilt from the start of the turn
            overshoot[turning] = np.maximum(overshoot, np.hypot(px - turn_at, dy - dy_at))[turning]
            turned[:] += np.where((since > 1) & (since <= 4), vel[:, 5] * 0.02 / 3, 0)  # mean turning speed over 3 s
            cmd = np.where(turning[:, None], np.stack([CREEP, 0 * TURN, TURN], 1), cmd)
        if t >= 0.5:  # first just hold the standing pose, so the policy starts with all feet on the floor
            target = policy.act(root, vel, q, qd, cmd)
    tau = np.zeros((N, S["ndof"]), np.float32)
    tau[:, S["legs"]] = torque(target, q, qd)
    art.set_dof_actuation_forces(wp.array(tau, dtype=wp.float32, device=S["dev"]), S["idx"])
    S["n"] += 1


carb.settings.get_settings().set("/persistent/simulation/minFrameRate", 4)
SimulationManager.setup_simulation(dt=1 / 200)
cb = SimulationManager.register_callback(step, event=SimulationEvent.PHYSICS_PRE_STEP)
RenderingManager.set_dt(0.1)
vp = get_active_viewport()
vp.camera_path = "/World/cam"
omni.timeline.get_timeline_interface().play()
wall, snapped = time.time(), False
while None in result and time.time() - wall < 90:
    app.update()
    if not snapped and S["n"] > 200 * 6:
        snapped = True
        capture_viewport_to_file(vp, str(ROOT / f"runs/{args.out}.png"))
for i, r in enumerate(runs):
    r.update(result=result[i] or "NOT FINISHED", reached_m=round(float(far[i]), 2), of_m=round(END, 2), max_tilt_deg=round(float(tilt[i])), seconds=round(float(when[i]), 1))
(ROOT / f"runs/{args.out}.json").write_text(json.dumps({"steps": args.steps, "tread": args.tread, "runs": runs}, indent=1))
for w in args.turns or []:
    for a in args.arms:
        for c in args.creep:
            for s, side in ((1, "left"), (-1, "right")):
                k = [i for i, r in enumerate(runs) if (r["turn"], r["arm"], r["creep"]) == (s * w, a, c)]
                ok = [i for i in k if result[i] == "OK"]
                print(f"[go2] turn {side} {args.turn_seconds:.0f} s at {w} rad/s, moving {c:+.1f} m/s, arm {a}: {len(ok)}/{len(k)} OK, tilt {np.median(tilt[k]):.0f} (worst {tilt[k].max():.0f}) deg, "
                      f"really turned at {np.mean(turned[ok]) if ok else np.nan:.2f} rad/s, moved {np.median(overshoot[k]):.2f} (worst {overshoot[k].max():.2f}) m", flush=True)
                if args.stagger:
                    print("[go2]   turn start (s): tilt (deg)", {round(float(TURN_START[i]), 2): f"{tilt[i]:.0f}" + ("" if result[i] == "OK" else f" {result[i]} at {when[i]:.1f}") for i in k}, flush=True)
if args.turns:
    os._exit(0)
for rise in args.rises:
    for a in args.arms:
        rs = [r for r in runs if (r["rise"], r["arm"]) == (rise, a)]
        bad = {k: sum(r["result"] == k for r in rs) for k in sorted({r["result"] for r in rs} - {"OK"})}
        up = sum(r["reached_m"] > X0 + args.steps * args.tread + 0.4 for r in rs)
        print(f"[go2] {rise * 100:.0f} cm, arm {a}: up and down {len(rs) - sum(bad.values())}/{len(rs)}, reached the top {up}/{len(rs)}, worst tilt {max(r['max_tilt_deg'] for r in rs)} deg {bad or ''}", flush=True)
if args.rays:
    w = np.array(wrong)
    print(f"[go2] rays against known heights: {w[:, 0].mean():.1%} of points too high (worst {w[:, 2].max():+.2f} m), {w[:, 1].mean():.1%} too low (worst {w[:, 3].min():+.2f} m)", flush=True)
for v in args.speeds:
    rs = [r for r in runs if r["speed"] == v]
    print(f"[go2] at {v} m/s: {sum(r['result'] == 'OK' for r in rs)}/{len(rs)}", [(r["result"], r["reached_m"], r["seconds"]) for r in rs if r["result"] != "OK"], flush=True)
print(f"[go2] {S['n'] / 200:.0f} s simulated in {time.time() - wall:.0f} s", flush=True)
os._exit(0)
