"""Build worlds/go2_d1_rigid.usd for training: the Go2 with the folded D1 arm as fixed weight in its body (12 joints, not 20).
Run after scripts/build_robot.py:  ~/husky_isaac_terrain/.venv/bin/python training/build_training_robot.py"""
import os
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parent.parent
GO2, FULL, OUT = ROOT / "assets/nvidia/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd", ROOT / "worlds/go2_d1.usd", ROOT / "worlds/go2_d1_rigid.usd"


def masses(stage, base):
    """[(name, kg, centre, inertia)] of every body, in the frame of the robot's body."""
    cache = UsdGeom.XformCache()
    to_base, out = cache.GetLocalToWorldTransform(base).GetInverse(), []
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.MassAPI) and UsdPhysics.MassAPI(p).GetMassAttr().Get():
            m, T = UsdPhysics.MassAPI(p), cache.GetLocalToWorldTransform(p) * to_base
            R = np.array(T.ExtractRotationMatrix()).T @ np.array(Gf.Matrix3d(Gf.Quatd(m.GetPrincipalAxesAttr().Get()))).T
            out.append((p.GetName(), m.GetMassAttr().Get(), np.array(T.Transform(Gf.Vec3d(*m.GetCenterOfMassAttr().Get()))),
                        R @ np.diag(np.array(m.GetDiagonalInertiaAttr().Get(), float)) @ R.T))
    return out


def combine(parts):
    kg = sum(p[1] for p in parts)
    c = sum(p[1] * p[2] for p in parts) / kg
    return kg, c, sum(I + m * ((r - c) @ (r - c) * np.eye(3) - np.outer(r - c, r - c)) for _, m, r, I in parts)


full = Usd.Stage.Open(str(FULL))
everything = masses(full, full.GetPrimAtPath("/robot/base"))
kg, c, I = combine([p for p in everything if p[0] == "base" or p[0].startswith("arm_")])
w, V = np.linalg.eigh(I)
if np.linalg.det(V) < 0:
    V[:, 0] *= -1
OUT.unlink(missing_ok=True)
st = Usd.Stage.CreateNew(str(OUT))
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
top = st.DefinePrim("/robot", "Xform")
st.SetDefaultPrim(top)
top.GetReferences().AddReference(os.path.relpath(GO2, OUT.parent))
m = UsdPhysics.MassAPI.Apply(st.GetPrimAtPath("/robot/base"))
m.CreateMassAttr(float(kg))
m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, c)))
m.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, w)))
m.CreatePrincipalAxesAttr(Gf.Quatf(Gf.Matrix3d(*V.T.ravel().tolist()).ExtractRotation().GetQuat()))
st.GetRootLayer().Save()

a, b = combine(everything), combine(masses(st := Usd.Stage.Open(str(OUT)), st.GetPrimAtPath("/robot/base")))
ok = True
for name, x, y, tol in (("weight (kg)", a[0], b[0], 1e-3), ("centre of mass (m)", a[1], b[1], 1e-4), ("inertia (kg m2)", a[2], b[2], 1e-4)):
    good = np.abs(np.asarray(x) - np.asarray(y)).max() < tol
    ok &= bool(good)
    print("PASS" if good else "FAIL", f"{name} same as the robot with the real arm:", np.round(np.diag(y) if np.ndim(y) == 2 else y, 4))
joints = sum(p.IsA(UsdPhysics.RevoluteJoint) for p in st.Traverse())
print("PASS" if joints == 12 else "FAIL", joints, "moving joints")
sys.exit(0 if ok and joints == 12 else 1)
