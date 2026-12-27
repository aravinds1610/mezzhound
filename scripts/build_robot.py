"""Build worlds/go2_d1.usd: NVIDIA's Go2 with a Unitree D1 arm fixed on its back, folded. Pure USD, no Isaac Sim needed.
The arm comes from assets/d1_arm/d1.urdf. That file only has the weight of the empty shells (0.72 kg), so motors are added
to the links and the rest goes to the base, up to Unitree's published 3.152 kg (method: Lukasterixx/D1Training). The arm stands on the
robot's back; D1Training mounts it at 0.0855 m, which leaves a gap of 2.8 cm on this Go2 model.
--forward CM: mount the arm that much further forward, in worlds/go2_d1_CMcm.usd, for go2_stair_test.py."""
import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = Path(__file__).resolve().parent.parent
GO2 = ROOT / "assets/nvidia/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"
ARM = ROOT / "assets/d1_arm"
ap = argparse.ArgumentParser()
ap.add_argument("--forward", type=int, default=0, metavar="CM")
FORWARD = ap.parse_args().forward
OUT = ROOT / (f"worlds/go2_d1_{FORWARD}cm.usd" if FORWARD else "worlds/go2_d1.usd")
MOUNT, ARM_KG = (-0.019 + FORWARD / 100, 0.0, 0.058), 3.152
MOTOR_KG = {"Link1": 0.060, "Link2": 0.060, "Link3": 0.045, "Link4": 0.045, "Link5": 0.045, "Link6": 0.090}
FOLDED = {"Joint1": 0.0, "Joint2": -1.5, "Joint3": 1.5, "Joint4": 0.0, "Joint5": 0.0, "Joint6": 0.0, "Joint7_1": 0.0, "Joint7_2": 0.0}

vec = lambda s: np.array([float(v) for v in s.split()])


def pose(origin):
    """URDF origin -> 4x4 matrix (column vectors)."""
    r, p, y = vec(origin.get("rpy"))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]]
    T[:3, 3] = vec(origin.get("xyz"))
    return T


def quat(R):
    return Gf.Quatf(Gf.Matrix3d(*R.T.ravel().tolist()).ExtractRotation().GetQuat())


def motion(kind, axis, q):
    T = np.eye(4)
    if kind == "prismatic":
        T[:3, 3] = axis * q
    else:
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        T[:3, :3] = np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K
    return T


urdf = ET.parse(ARM / "d1.urdf").getroot()
links, joints = {l.get("name"): l for l in urdf.findall("link")}, urdf.findall("joint")
world = {"base_link": np.eye(4)}
world["base_link"][:3, 3] = MOUNT
for j in joints:                                       # listed parent first
    axis = vec(j.find("axis").get("xyz"))
    world[j.find("child").get("link")] = world[j.find("parent").get("link")] @ pose(j.find("origin")) @ motion(j.get("type"), axis, FOLDED[j.get("name")])

OUT.parent.mkdir(exist_ok=True)
OUT.unlink(missing_ok=True)
st = Usd.Stage.CreateNew(str(OUT))
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
top = st.DefinePrim("/robot", "Xform")
st.SetDefaultPrim(top)
top.GetReferences().AddReference(os.path.relpath(GO2, OUT.parent))
base = st.GetPrimAtPath("/robot/base")
base.AddAppliedSchema("PhysxArticulationAPI")          # without this PhysX ignores the settings below
base.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
base.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(4)
base.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(0)

grip = UsdShade.Material.Define(st, "/robot/grip")     # the friction the walking policy was trained with
m = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
m.CreateStaticFrictionAttr(0.8)
m.CreateDynamicFrictionAttr(0.6)
grip.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
grip.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("max")
UsdShade.MaterialBindingAPI.Apply(top).Bind(grip, UsdShade.Tokens.strongerThanDescendants, "physics")
black = UsdShade.Material.Define(st, "/robot/arm_paint")
s = UsdShade.Shader.Define(st, "/robot/arm_paint/s")
s.CreateIdAttr("UsdPreviewSurface")
s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.06, 0.065, 0.07))
s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
black.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")

shell = {n: float(l.find("inertial/mass").get("value")) for n, l in links.items()}
kg = {n: shell[n] + MOTOR_KG.get(n, 0) for n in links}
kg["base_link"] += ARM_KG - sum(kg.values())
prims = {}
for name, l in links.items():
    path = f"/robot/arm_{name.replace('base_link', 'base')}"
    x = UsdGeom.Xform.Define(st, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*world[name][:3, 3].tolist()))
    x.AddOrientOp().Set(quat(world[name][:3, :3]))
    prims[name] = x.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    i = l.find("inertial/inertia")
    xx, xy, xz, yy, yz, zz = [float(i.get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")]
    w, V = np.linalg.eigh(np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) * kg[name] / shell[name])
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    mass = UsdPhysics.MassAPI.Apply(x.GetPrim())
    mass.CreateMassAttr(kg[name])
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*vec(l.find("inertial/origin").get("xyz")).tolist()))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*w.tolist()))
    mass.CreatePrincipalAxesAttr(quat(V))
    raw = (ARM / l.find("visual/geometry/mesh").get("filename")).read_bytes()  # binary STL
    tri = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), int.from_bytes(raw[80:84], "little"), 84)["v"]
    points, index = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    mesh = UsdGeom.Mesh.Define(st, path + "/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tri)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(index.ravel().astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(black)

weld = UsdPhysics.FixedJoint.Define(st, "/robot/arm_joints/mount")
weld.CreateBody0Rel().SetTargets([base.GetPath()])
weld.CreateBody1Rel().SetTargets([prims["base_link"].GetPath()])
weld.CreateLocalPos0Attr(Gf.Vec3f(*MOUNT))
for j in joints:
    name, kind, T = j.get("name"), j.get("type"), pose(j.find("origin"))
    turn = kind == "revolute"
    J = (UsdPhysics.RevoluteJoint if turn else UsdPhysics.PrismaticJoint).Define(st, f"/robot/arm_joints/{name}")
    J.CreateBody0Rel().SetTargets([prims[j.find("parent").get("link")].GetPath()])
    J.CreateBody1Rel().SetTargets([prims[j.find("child").get("link")].GetPath()])
    J.CreateLocalPos0Attr(Gf.Vec3f(*T[:3, 3].tolist()))
    J.CreateAxisAttr("Z")                              # every axis is +z or -z; for -z the joint frame is turned over
    flip = np.diag([1.0, -1.0, -1.0]) if vec(j.find("axis").get("xyz"))[2] < 0 else np.eye(3)
    J.CreateLocalRot0Attr(quat(T[:3, :3] @ flip))
    J.CreateLocalRot1Attr(quat(flip))
    lim, unit = j.find("limit"), 180 / math.pi if turn else 1.0
    J.CreateLowerLimitAttr(float(lim.get("lower")) * unit)
    J.CreateUpperLimitAttr(float(lim.get("upper")) * unit)
    d = UsdPhysics.DriveAPI.Apply(J.GetPrim(), "angular" if turn else "linear")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(400.0 / unit if turn else 2000.0)
    d.CreateDampingAttr(20.0 / unit if turn else 50.0)
    d.CreateMaxForceAttr(float(lim.get("effort")))
    d.CreateTargetPositionAttr(FOLDED[name] * unit)
    J.GetPrim().AddAppliedSchema("PhysxJointAPI")
    J.GetPrim().CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(0.01 if turn else 0.05)
    J.GetPrim().CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(float(lim.get("velocity")) * unit)
st.GetRootLayer().Save()

# ---- checks
ok = True


def test(name, good, detail=""):
    global ok
    ok &= bool(good)
    print("PASS" if good else "FAIL", name, detail)


st = Usd.Stage.Open(str(OUT))
masses = {q.GetName(): UsdPhysics.MassAPI(q).GetMassAttr().Get() for q in st.Traverse() if q.HasAPI(UsdPhysics.MassAPI)}
arm = {k: v for k, v in masses.items() if k.startswith("arm_")}
test("arm weighs 3.152 kg", abs(sum(arm.values()) - ARM_KG) < 1e-3, f"moving part {sum(arm.values()) - arm['arm_base']:.2f} kg; robot {sum(masses.values()):.2f} kg")
test("one robot, not two", sum(q.HasAPI(UsdPhysics.ArticulationRootAPI) for q in st.Traverse()) == 1)
com = sum(kg[n] * (world[n] @ np.append(vec(links[n].find("inertial/origin").get("xyz")), 1))[:3] for n in links) / ARM_KG
box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
lo, hi = np.full(3, 9.0), np.full(3, -9.0)
for n, q in prims.items():
    r = box.ComputeWorldBound(st.GetPrimAtPath(q.GetPath())).ComputeAlignedRange()
    lo, hi = np.minimum(lo, r.GetMin()), np.maximum(hi, r.GetMax())
    print("    ", n, np.round(r.GetMin(), 2), np.round(r.GetMax(), 2))
test("folded arm is above the back and compact", lo[2] > 0.05 and hi[2] < 0.36 and lo[0] > -0.45 and hi[0] < 0.40,
     f"x {lo[0]:.2f}..{hi[0]:.2f}, z {lo[2]:.2f}..{hi[2]:.2f}, centre of mass {np.round(com, 3)}")


def triangles(prim):
    mesh, cache = UsdGeom.Mesh(prim), UsdGeom.XformCache()
    T = np.array(cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(st.GetPrimAtPath("/robot/base")).GetInverse())
    v = (np.c_[np.array(mesh.GetPointsAttr().Get()), np.ones(len(mesh.GetPointsAttr().Get()))] @ T)[:, :3]
    corners, out, k = mesh.GetFaceVertexIndicesAttr().Get(), [], 0
    for n in mesh.GetFaceVertexCountsAttr().Get():
        out += [(corners[k], corners[k + i], corners[k + i + 1]) for i in range(1, n - 1)]
        k += n
    v = v[np.array(out)]
    area = np.cross(v[:, 1, :2] - v[:, 0, :2], v[:, 2, :2] - v[:, 0, :2])
    return v[np.abs(area) > 1e-12], area[np.abs(area) > 1e-12]


def heights(tri, x, y):
    """Heights at which a vertical line through (x, y) meets the surface."""
    (v, area), at = tri, np.array([x, y])
    a, b, c = v[:, 0], v[:, 1], v[:, 2]
    u, w = np.cross(at - a[:, :2], c[:, :2] - a[:, :2]) / area, np.cross(b[:, :2] - a[:, :2], at - a[:, :2]) / area
    hit = (u >= 0) & (w >= 0) & (u + w <= 1)
    return (a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2]))[hit]


back, foot, gaps = triangles(st.GetPrimAtPath("/robot/base/visuals/mesh_0")), triangles(st.GetPrimAtPath("/robot/arm_base/mesh")), []
for x in np.arange(-0.09, 0.055, 0.005) + FORWARD / 100:
    for y in np.arange(-0.065, 0.066, 0.005):
        under, over = heights(back, x, y), heights(foot, x, y)
        if len(under) and len(over) and over.min() < foot[0][:, :, 2].min() + 0.001:     # only its rim: the base is hollow underneath
            gaps.append(1000 * (over.min() - under.max()))
gaps = np.array(gaps)
test("arm stands on the back, no gap and not sunk in", -2 < gaps.min() < 0.5 and gaps.max() < 5,
     f"distance under the rim of its base {gaps.min():.1f} to {gaps.max():.1f} mm, middle value {np.median(gaps):.1f} mm")
sys.exit(0 if ok else 1)
