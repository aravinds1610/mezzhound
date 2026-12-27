"""Can Spot's walking policy climb stairs? Sends Spot up and down staircases with different step heights.
  ~/isaacsim/python.sh scripts/stair_test.py [--tread 0.35] [--rises 0.05 0.08 ...] [--speed 0.5] [--policy spot_vision_stairs]
Each staircase: 6 steps up, a 1.5 m landing, 6 steps down. No ROS. Writes runs/stairs.json and pictures runs/stairs_*.png"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

ap = argparse.ArgumentParser()
ap.add_argument("--rises", type=float, nargs="*", default=[0.05, 0.08, 0.10, 0.12, 0.15, 0.17])
ap.add_argument("--tread", type=float, default=0.35)
ap.add_argument("--speed", type=float, default=0.5)
ap.add_argument("--out", default="stairs")
ap.add_argument("--policy", help="a name in third_party/IsaacLab-Quadruped-Tasks, or a path; default: the flat-ground policy")
ap.add_argument("--stiff", action="store_true", help="leg motors as the A3E team trained with: stiffness 95, damping 2.5, hip limit 80 Nm")
ap.add_argument("--light-arm", action="store_true", help="make the arm nearly weightless, to see what its weight does")
args, _ = ap.parse_known_args()
app = SimulationApp({"headless": True, "width": 960, "height": 540, "multi_gpu": False})

import carb  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import warp as wp  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics  # noqa: E402

app_utils.enable_extension("isaacsim.pip.onnx")
app.update()
from isaacsim.core.rendering_manager import RenderingManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPOT = ROOT / "third_party/spot-isaac-sim/spot_isaac6"
sys.path.insert(0, str(SPOT))
from legcol60 import DEPLOY, REF, STOW, Legcol60Policy, pd_torque, rot  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
import legcol60  # noqa: E402
if args.stiff:
    legcol60.KP[:12], legcol60.KD[:12] = 95.0, 2.5
    legcol60.EFF[[0, 1, 3, 4, 6, 7, 9, 10]] = 80.0
from stair_policy import StairPolicy  # noqa: E402

STEPS, LANDING, X0, LANE = 6, 1.5, 1.2, 3.0
omni.usd.get_context().open_stage(str(SPOT / "stages/spot_floor.usda"))
stage = omni.usd.get_context().get_stage()
scene = stage.GetPrimAtPath("/World/physicsScene")
scene.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
scene.CreateAttribute("physxScene:broadphaseType", Sdf.ValueTypeNames.Token).Set("MBP")
if args.light_arm:
    for q in stage.Traverse():
        if q.GetName().startswith("arm_link") and q.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(q)
            for a in (m.GetMassAttr(), m.GetDiagonalInertiaAttr()):
                if a.Get():
                    a.Set(a.Get() * 0.02)
length = 2 * STEPS * args.tread + LANDING
lanes = [(i - (len(args.rises) - 1) / 2) * LANE for i in range(len(args.rises))]
for i, (rise, y) in enumerate(zip(args.rises, lanes)):
    for k in range(STEPS):  # each layer is one long slab: gives the up steps, landing and down steps at once
        slab = UsdGeom.Cube.Define(stage, f"/World/stairs{i}/s{k}")
        slab.CreateSizeAttr(1.0)
        x0, x1 = X0 + k * args.tread, X0 + length - k * args.tread
        slab.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, y, (k + 0.5) * rise))
        slab.AddScaleOp().Set(Gf.Vec3f(x1 - x0, 1.6, rise))
        g = 0.35 + 0.08 * k
        slab.CreateDisplayColorAttr([Gf.Vec3f(g, g, g * 0.9)])
        UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
cam = UsdGeom.Camera.Define(stage, "/World/test_cam")
cam.CreateFocalLengthAttr(18.0)
cam_op = cam.AddTransformOp()
for _ in range(10):
    app.update()

pol = Legcol60Policy(str(SPOT / "policies/spot_legcol60/spot_legcol60.onnx"), (0, 0, 0), 0.56)


def ground(x, y):
    """Height of the test staircases at world positions."""
    z = np.zeros_like(x)
    for rise, lane in zip(args.rises, lanes):
        for k in range(STEPS):
            z[(np.abs(y - lane) <= 0.8) & (x >= X0 + k * args.tread) & (x <= X0 + length - k * args.tread)] = (k + 1) * rise
    return z


other = StairPolicy(args.policy if "/" in args.policy else ROOT / f"third_party/IsaacLab-Quadruped-Tasks/{args.policy}.onnx", ground) if args.policy else None
S = {"art": None, "n": 0, "trial": -1, "done": False, "snap": None}
results, target = [], np.concatenate([REF, STOW]).astype(np.float32)


def next_trial():
    S["trial"] += 1
    if S["trial"] >= len(args.rises):
        S["done"] = True
        return
    art, dev = S["art"], S["dev"]
    root = S["root0"].copy()
    root[0, :3] = (0.0, lanes[S["trial"]], root[0, 2])
    art.set_root_transforms(wp.array(root, dtype=wp.float32, device=dev), S["idx"])
    art.set_root_velocities(wp.zeros((1, 6), dtype=wp.float32, device=dev), S["idx"])
    art.set_dof_positions(wp.array(S["q0"], dtype=wp.float32, device=dev), S["idx"])
    art.set_dof_velocities(wp.zeros(S["q0"].shape, dtype=wp.float32, device=dev), S["idx"])
    pol.h[:], pol.hist, pol.phase, pol.fh = 0, [REF.copy()] * pol.lag, 0.0, np.full(4, 0.036, np.float32)
    if other:
        other.reset()
    S.update(n=0, tilt=0.0, far=0.0, snapped=False)


def finish(outcome):
    r = {"rise_cm": round(args.rises[S["trial"]] * 100, 1), "result": outcome, "reached_m": round(S["far"], 2),
         "of_m": round(X0 + length + 0.5, 2), "max_tilt_deg": round(S["tilt"], 1), "seconds": round(S["n"] / 200, 1)}
    r["got_to_landing"] = bool(S["far"] > X0 + STEPS * args.tread + 0.4)
    results.append(r)
    print("[stairs]", json.dumps(r), flush=True)
    next_trial()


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
    if S["done"]:
        return
    if S["art"] is None:
        view = SimulationManager.get_physics_simulation_view()
        if view is None:
            return
        art = view.create_articulation_view("/World/spot/Geometry/body")
        names, dev = list(art.shared_metatype.dof_names), art.get_dof_positions().device
        S.update(art=art, dev=dev, order=np.array([names.index(j) for j in DEPLOY]), ndof=len(names),
                 idx=wp.array([0], dtype=wp.uint32, device=dev), root0=art.get_root_transforms().numpy().copy(),
                 q0=art.get_dof_positions().numpy().copy())
        next_trial()
        return
    art = S["art"]
    root, vel = art.get_root_transforms().numpy()[0].copy(), art.get_root_velocities().numpy()[0].copy()
    q = art.get_dof_positions().numpy()[0][S["order"]].astype(np.float32)
    qd = art.get_dof_velocities().numpy()[0][S["order"]].astype(np.float32)
    R = rot(root[3:7])
    v, w, g = R.T @ vel[:3], R.T @ vel[3:6], R.T @ np.array([0, 0, -1.0])
    if S["n"] % 4 == 0:
        if S["n"]:
            pol.advance_gait(float(np.linalg.norm(v[:2])))
        x, y = root[0], root[1] - lanes[S["trial"]]
        yaw = math.atan2(R[1, 0], R[0, 0])
        S["far"], S["tilt"], S["pos"] = float(max(S["far"], x)), float(max(S["tilt"], math.degrees(math.acos(np.clip(-g[2], -1, 1))))), root[:3]
        go = S["n"] > 200  # stand 1 s first; then walk along the lane, steering back to its middle
        pol.cmd = np.array([args.speed, np.clip(-1.0 * y, -0.2, 0.2), np.clip(-1.5 * yaw, -0.4, 0.4)] if go else [0, 0, 0], np.float32)
        if other:
            pol.cmd[1] = 0.0  # not trained to walk sideways
            pol.cmd[2] = np.clip(-1.5 * yaw - 1.5 * y, -0.4, 0.4) if go else 0.0
            legs = other.query(pol.cmd, v, w, g, q[:12], qd[:12], root[:3], yaw)
        else:
            legs = pol.query(w, g, q, qd)
        target = np.concatenate([legs, STOW]).astype(np.float32)
        t = S["n"] / 200
        if -g[2] < 0.5:
            return finish("FELL")
        if x > X0 + length + 0.5:
            return finish("OK")
        if abs(y) > 0.8:
            return finish("WALKED OFF THE SIDE")
        if t > 2.0 * (X0 + length + 0.5) / args.speed:
            return finish("STUCK")
    tau = np.zeros(S["ndof"], np.float32)
    tau[S["order"]] = pd_torque(target, q, qd)
    art.set_dof_actuation_forces(wp.array(tau[None], dtype=wp.float32, device=S["dev"]), S["idx"])
    S["n"] += 1


carb.settings.get_settings().set("/persistent/simulation/minFrameRate", 4)
SimulationManager.setup_simulation(dt=1 / 200)
cb = SimulationManager.register_callback(step, event=SimulationEvent.PHYSICS_PRE_STEP)
RenderingManager.set_dt(0.1)
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
vp = get_active_viewport()
vp.camera_path = "/World/test_cam"
omni.timeline.get_timeline_interface().play()
wall = time.time()
while not S["done"] and time.time() - wall < 150:
    app.update()
    if "pos" in S and not S["done"]:
        p = [float(v) for v in S["pos"]]
        eye, tgt = Gf.Vec3d(p[0] + 0.6, p[1] - 3.2, p[2] + 0.8), Gf.Vec3d(p[0] + 0.3, p[1], p[2] - 0.1)
        cam_op.Set(Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0, 0, 1)).GetInverse())
        if not S["snapped"] and S["far"] > X0 + 3 * args.tread:
            S["snapped"] = True
            capture_viewport_to_file(vp, str(ROOT / f"runs/{args.out}_{round(args.rises[S['trial']] * 100)}cm.png"))
for _ in range(5):
    app.update()
(ROOT / f"runs/{args.out}.json").write_text(json.dumps({"tread": args.tread, "speed": args.speed, "results": results}, indent=1))
print(f"[stairs] finished {len(results)}/{len(args.rises)} in {time.time() - wall:.0f} s", flush=True)
os._exit(0)
