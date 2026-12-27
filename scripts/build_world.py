"""Build worlds/warehouse.usda from config/layout.yaml: NVIDIA's warehouse hall, two mezzanine modules as the upper
floor, NVIDIA's staircase, racks on both floors, and the Go2 with its arm. Assets: scripts/fetch_assets.py.
Needs only the USD library, not Isaac Sim. Checks its own result and exits 1 on failure."""
import math
import os
import sys
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parent.parent
L = yaml.safe_load((ROOT / "config/layout.yaml").read_text())
NV = ROOT / "assets/nvidia"
WH = NV / "Isaac/Environments/Simple_Warehouse"
STAIRS = NV / "Isaac/Environments/Office/Props/SM_StairsSmall.usd"
DECK = NV / "NVIDIA/Assets/DigitalTwin/Assets/Warehouse/Modular/Mezzanine_A/Mezzanine_A01_Floor1_01.usd"
ROBOT = ROOT / "worlds/go2_d1.usd"             # scripts/build_robot.py
OUT = ROOT / "worlds/warehouse.usda"
BODY = "/World/robot/go2/base"
LAMP_SCALE = 0.12                       # the hall's lamps are far too bright; 1.0 = NVIDIA's setting
FLOOR_COLOUR, DECK_Z = (0.035, 0.038, 0.043), L["deck"]["z"]
COLOURS = {"box_red": (0.7, 0.03, 0.03), "box_green": (0.03, 0.4, 0.08), "box_blue": (0.03, 0.1, 0.7), "box_yellow": (0.75, 0.5, 0.02)}

OUT.parent.mkdir(exist_ok=True)
OUT.unlink(missing_ok=True)
st = Usd.Stage.CreateNew(str(OUT))
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())


def add(path, asset, pos, turn=0, scale=(1, 1, 1)):
    """Place an NVIDIA asset."""
    x = UsdGeom.Xform.Define(st, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    x.AddRotateZOp().Set(float(turn))
    x.AddScaleOp().Set(Gf.Vec3f(*scale))
    holder = UsdGeom.Xform.Define(st, path + "/a").GetPrim()  # keeps the asset's own placement separate from ours
    ref = os.path.relpath(asset, OUT.parent)
    holder.GetReferences().AddReference(ref)
    return x.GetPrim()


def solid(path, lo, hi):
    """An invisible box that things collide with."""
    c = UsdGeom.Cube.Define(st, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*[(a + b) / 2 for a, b in zip(lo, hi)]))
    c.AddScaleOp().Set(Gf.Vec3f(*[b - a for a, b in zip(lo, hi)]))
    c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())


def paint(name, rgb, rough):
    m = UsdShade.Material.Define(st, f"/World/looks/{name}")
    s = UsdShade.Shader.Define(st, f"/World/looks/{name}/s")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def bind(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)


# ---- physics on the CPU (one robot: faster there, and leaves the graphics card to the pictures)
scene = UsdPhysics.Scene.Define(st, "/World/physicsScene").GetPrim()
scene.AddAppliedSchema("PhysxSceneAPI")
scene.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
scene.CreateAttribute("physxScene:broadphaseType", Sdf.ValueTypeNames.Token).Set("MBP")

# ---- the hall, with a dark floor and dimmed lamps
hall = add("/World/hall", WH / "warehouse.usd", (0, 0, 0))
dark = paint("dark_floor", FLOOR_COLOUR, 0.6)
lamps = 0
for q in Usd.PrimRange(hall):
    if q.GetName().startswith("SM_floor"):
        bind(q, dark)
    if q.GetTypeName().endswith("Light"):
        a = q.GetAttribute("inputs:intensity")
        a.Set(a.Get() * LAMP_SCALE)
        lamps += 1
hx, hy = L["hall"]["x"], L["hall"]["y"]
solid("/World/solid/floor", (hx[0] - 2, hy[0] - 2, -0.2), (hx[1] + 2, hy[1] + 2, 0.0))
fill = UsdLux.DomeLight.Define(st, "/World/fill")  # faint, so shadows are not pure black
fill.CreateIntensityAttr(25.0)
fill.CreateColorAttr(Gf.Vec3f(0.6, 0.7, 0.85))

# ---- upper floor: two mezzanine modules (drawn in centimetres), with the railing opened where they meet and at the stairs
H, Z = L["deck"]["half"], DECK_Z / 4.61
RAMP = L["stairs"]["kind"] == "ramp"
(sx, sy), (f0, f1) = L["stairs"]["at"], L["stairs"]["flight_2"]
gap = (sy + f0 - 0.05, sy + f1 + 0.05)                    # opening in the west railing
RAILS = {"01": "west", "02": "north", "03": "east", "04": "south"}
for i, (cx, cy) in enumerate(L["deck"]["modules"]):
    m = add(f"/World/deck/module{i}", DECK, (cx, cy, 0), scale=(0.01, 0.01, 0.01 * Z))
    drop = {"north", "west"} if i == 0 else {"south"}     # module 0 is the southern one
    for q in Usd.PrimRange(m):
        n = q.GetName()
        num = n.split("_01")[0][-2:]
        if "railing" in n and RAILS.get(num) in drop:
            q.SetActive(False)
        if i == 1 and "column" in n and num in ("01", "04"):  # the southern module's columns already stand here
            q.SetActive(False)
    solid(f"/World/solid/deck{i}", (cx - H, cy - H, DECK_Z - 0.25), (cx + H, cy + H, DECK_Z))
    for j, (px, py) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        if i == 0 or py > 0:
            solid(f"/World/solid/column{i}{j}", (cx + 3.75 * px - 0.2, cy + 3.75 * py - 0.2, 0), (cx + 3.75 * px + 0.2, cy + 3.75 * py + 0.2, DECK_Z - 0.25))
(cx, c0), (_, c1) = L["deck"]["modules"]
land_x, land_z, land_y = sx - L["stairs"]["length"], L["stairs"]["landing_z"], (sy + L["stairs"]["flight_1"][0], sy + f1)
# the same NVIDIA railing, shortened: on both sides of the gap in the deck, and around the stair landing
along_y = [(cx - 3.75, c0 - H, gap[0], DECK_Z), (cx - 3.75, gap[1], c1 - H, DECK_Z), (land_x + 0.1, *land_y, land_z)]             # x, from y, to y, height
along_x = [(land_y[0], land_x, land_x + L["stairs"]["landing"], land_z), (land_y[1], land_x, land_x + L["stairs"]["landing"] + (0 if RAMP else 0.4), land_z)]  # y, from x, to x, height
for k, (side, at, a, b, rz) in enumerate([("01", *r) for r in along_y] + [("04", *r) for r in along_x]):
    s, mid = (b - a) / 7.43, (a + b) / 2
    where, scale = ((at + 3.75, mid), (0.01, 0.01 * s)) if side == "01" else ((mid, at + 3.75), (0.01 * s, 0.01))
    m = add(f"/World/deck/rail{k}", DECK, (*where, rz - DECK_Z), scale=(*scale, 0.01 * Z))
    for q in Usd.PrimRange(m):                             # a whole module with everything but one railing removed
        if q.IsA(UsdGeom.Gprim) and not ("railing" in q.GetName() and q.GetName().split("_01")[0][-2:] == side) or q.GetTypeName().endswith("Light"):
            q.SetActive(False)
    lo, hi = ((at - 0.1, a), (at + 0.1, b)) if side == "01" else ((a, at - 0.05), (b, at + 0.05))
    solid(f"/World/solid/rail_short{k}", (*lo, rz), (*hi, rz + 0.85))
solid("/World/solid/rail_west2", (cx - 3.85, c1 - H, DECK_Z), (cx - 3.65, c1 + H, DECK_Z + 0.85))
solid("/World/solid/rail_east", (cx + 3.65, c0 - H, DECK_Z), (cx + 3.85, c1 + H, DECK_Z + 0.85))
solid("/World/solid/rail_south", (cx - H, c0 - 3.85, DECK_Z), (cx + H, c0 - 3.65, DECK_Z + 0.85))
solid("/World/solid/rail_north", (cx - H, c1 + 3.65, DECK_Z), (cx + H, c1 + 3.85, DECK_Z + 0.85))

# ---- stairs
ramp_x = land_x + L["stairs"]["landing"]                  # where the flights of the ramp meet the landing


def sloped(path, y0, y1, z0, z1, up, thick, x0=ramp_x, x1=sx):
    """A bar along a flight of the ramp, between y0 and y1. The flight's surface goes from z0 (landing end) to z1; the bar's top is `up` above it."""
    z = lambda x: z0 + (x - ramp_x) / (sx - ramp_x) * (z1 - z0) + up
    m = UsdGeom.Mesh.Define(st, path)
    m.CreatePointsAttr([Gf.Vec3f(x, y, z(x) - d) for y in (y0, y1) for x, d in ((x0, thick), (x1, thick), (x1, 0), (x0, 0))])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 4, 7, 6, 5, 0, 4, 5, 1, 3, 2, 6, 7, 1, 5, 6, 2, 0, 3, 7, 4])
    m.CreateSubdivisionSchemeAttr("none")
    return m


def collide(m):
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")


if RAMP:
    for f, end in (("flight_1", 0.0), ("flight_2", DECK_Z)):
        a, b = sy + L["stairs"][f][0], sy + L["stairs"][f][1]
        collide(sloped(f"/World/stairs/{f}", a, b, land_z, end, 0.0, 0.15))
        for side, y in (("a", a - 0.03), ("b", b + 0.03)):
            for name, up in (("top", 0.85), ("middle", 0.45)):
                sloped(f"/World/stairs/railing_{f}{side}_{name}", y - 0.02, y + 0.02, land_z, end, up, 0.04)
            for i in range(5):
                x = ramp_x + 0.05 + i * (sx - ramp_x - 0.1) / 4
                sloped(f"/World/stairs/railing_{f}{side}_post{i}", y - 0.02, y + 0.02, land_z, end, 0.85, 1.0, x - 0.02, x + 0.02)
            wall = sloped(f"/World/solid/ramp_{f}{side}", y - 0.03, y + 0.03, land_z, end, 0.85, 1.0)
            wall.CreatePurposeAttr(UsdGeom.Tokens.guide)
            collide(wall)
else:
    add("/World/stairs", STAIRS, (sx, sy, 0))
part = ramp_x if RAMP else sx - 6.0                        # the ramp's landing is all ours; NVIDIA's staircase brings 1.6 m of it
extra = UsdGeom.Cube.Define(st, "/World/stair_posts/landing_extension")  # makes NVIDIA's 1.6 m landing deeper
extra.CreateSizeAttr(1.0)
extra.AddTranslateOp().Set(Gf.Vec3d((land_x + part) / 2, sum(land_y) / 2, land_z - 0.15))
extra.AddScaleOp().Set(Gf.Vec3f(part - land_x, land_y[1] - land_y[0], 0.3))
UsdPhysics.CollisionAPI.Apply(extra.GetPrim())
for i, (px, py) in enumerate(((land_x + 0.1, land_y[0] + 0.1), (land_x + 0.1, land_y[1] - 0.1), (ramp_x - 0.1 if RAMP else sx - 4.5, land_y[0] + 0.1), (ramp_x - 0.1 if RAMP else sx - 4.1, land_y[1] - 0.1))):
    post = UsdGeom.Cube.Define(st, f"/World/stair_posts/post{i}")  # NVIDIA's landing has no legs
    post.CreateSizeAttr(1.0)
    post.AddTranslateOp().Set(Gf.Vec3d(px, py, (land_z - 0.3) / 2))
    post.AddScaleOp().Set(Gf.Vec3f(0.12, 0.12, land_z - 0.3))
    UsdPhysics.CollisionAPI.Apply(post.GetPrim())

# ---- paint: the deck's and stairs' own materials are not part of the downloaded folders (they would show bright red)
steel, yellow, concrete = paint("steel", (0.05, 0.055, 0.065), 0.45), paint("rail_yellow", (0.55, 0.33, 0.02), 0.5), paint("deck_floor", (0.05, 0.053, 0.06), 0.7)
for root in ("/World/deck", "/World/stairs", "/World/stair_posts"):
    for q in Usd.PrimRange(st.GetPrimAtPath(root)):
        if q.IsA(UsdGeom.Gprim):
            n = q.GetName()
            bind(q, yellow if "railing" in n and "bolt" not in n else concrete if "floorcovering" in n else steel)

# ---- racks, pallets and boxes: the same on both floors
P = WH / "Props"
R = L["racks"]


def box_pile(path, x, y, z):
    for i, (dx, dy, dz, a) in enumerate(((-0.3, -0.24, 0, "SM_CardBoxB_01"), (0.28, -0.24, 0, "SM_CardBoxB_01"), (-0.3, 0.26, 0, "SM_CardBoxB_01"),
                                         (0.28, 0.26, 0, "SM_CardBoxC_01"), (0.28, 0.26, 0.25, "SM_CardBoxC_01"), (-0.02, 0.0, 0.5, "SM_CardBoxA_01"))):
        add(f"{path}/b{i}", P / f"{a}.usd", (x + dx, y + dy, z + dz), turn=(3, -4, 2, 5, -6, 8)[i])


for floor, z in (("ground", 0.0), ("upper", DECK_Z)):
    F = L[floor]
    for i, y in enumerate([b - 2 for b in R["bays"]] + [R["bays"][-1] + 2]):
        add(f"/World/floor_{floor}/rack/frame{i}", P / "SM_RackFrame_03.usd", (R["x"], y, z), 90, (1, 1, 0.9))
    for i, y in enumerate(R["bays"]):
        for j, h in enumerate(R["shelves"]):
            add(f"/World/floor_{floor}/rack/shelf{i}{j}", P / "SM_RackShelf_01.usd", (R["x"], y, z + h - 0.03), 90)
            for k, (dy, a) in enumerate(((-1.45, "SM_CardBoxA_01"), (-0.75, "SM_CardBoxB_01"), (0.8, "SM_CardBoxC_01"), (1.45, "SM_CratePlastic_A_01"))):
                if (i + j + k) % 4 != 3:              # leave some gaps
                    add(f"/World/floor_{floor}/rack/load{i}{j}{k}", P / f"{a}.usd", (R["x"] + 0.12, y + dy, z + h), 90 + 5 * ((i * 3 + j + k) % 3 - 1))
    for o in F["props"]:
        for i, (x, y) in enumerate(o["at"]):
            add(f"/World/floor_{floor}/{o['name']}{i}", P / f"{o['asset']}.usd", (x, y, z), o["turn"])
            if o.get("boxes"):
                box_pile(f"/World/floor_{floor}/{o['name']}{i}_load", x, y, z + 0.21)
    for name, (x, y) in F["pick"].items():           # the boxes the robot will fetch: small, coloured, 0.3 kg, free to move
        b = add(f"/World/pick/{name}", P / "SM_CardBoxD_01.usd", (x, y, z + R["shelves"][0] + 0.005), 90, (0.158, 0.4, 0.538))   # 10 x 6 x 8 cm; the gripper opens 7.8 cm
        bind(b, paint(name, COLOURS[name], 0.7))
        UsdPhysics.RigidBodyAPI.Apply(b)
        UsdPhysics.MassAPI.Apply(b).CreateMassAttr(0.3)
        for q in Usd.PrimRange(b):
            if q.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI(q).CreateApproximationAttr("convexHull")

# ---- the robot and its front camera (a USD camera looks along -Z; this turns it to face forward)
x, y, deg = L["ground"]["places"]["home"]
robot = UsdGeom.Xform.Define(st, "/World/robot")
robot.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.335))
robot.AddRotateZOp().Set(float(deg))
st.DefinePrim("/World/robot/go2").GetReferences().AddReference(os.path.relpath(ROBOT, OUT.parent))
cam = UsdGeom.Camera.Define(st, f"{BODY}/front_cam")
cam.AddTransformOp().Set(Gf.Matrix4d(0, -1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0.35, 0, 0.05, 1))
cam.CreateFocalLengthAttr(14.0)
cam.CreateHorizontalApertureAttr(20.955)
cam.CreateVerticalApertureAttr(20.955 * 480 / 640)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100))
st.GetRootLayer().Save()

# ---- checks
ok = True


def test(name, good, detail=""):
    global ok
    ok &= bool(good)
    print("PASS" if good else "FAIL", name, detail)


st = Usd.Stage.Open(str(OUT))
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], True)
size = lambda p: cache.ComputeWorldBound(st.GetPrimAtPath(p)).ComputeAlignedRange()
empty = [str(q.GetPath()) for q in st.Traverse() if q.GetName() == "a" and size(q.GetPath()).IsEmpty()]
test("every NVIDIA asset loaded", not empty, f"{sum(q.GetName() == 'a' for q in st.Traverse())} placed; empty: {empty[:4]}")
test("robot is in the scene", st.GetPrimAtPath(BODY).HasAPI(UsdPhysics.ArticulationRootAPI))
test("lamps dimmed", lamps > 0, f"{lamps} lamps")
floor_top = [size(q.GetPath()).GetMax()[2] for q in st.Traverse() if "floorcovering_01" in q.GetName() and "bolt" not in q.GetName()]
test("deck meets the top of the stairs", all(abs(v - DECK_Z) < 0.03 for v in floor_top), [round(v, 3) for v in floor_top])
s = size("/World/stairs")
e = size("/World/stair_posts/landing_extension")
test("landing joins the flights", abs(e.GetMax()[0] - (ramp_x if RAMP else s.GetMin()[0])) < 0.01 and abs(e.GetMax()[2] - land_z) < 0.01, f"x {e.GetMin()[0]:.2f}..{e.GetMax()[0]:.2f}, top {e.GetMax()[2]:.2f} m")
for k, (want_x, want_y) in {2: (land_x + 0.1, sum(land_y) / 2), 3: (None, land_y[0]), 4: (None, land_y[1])}.items():
    r = size(f"/World/deck/rail{k}")
    x, y, bottom = r.GetMidpoint()[0], r.GetMidpoint()[1], r.GetMin()[2]
    test(f"landing railing {k - 1} in place", (want_x is None or abs(x - want_x) < 0.1) and abs(y - want_y) < 0.1 and abs(bottom - land_z) < 0.1,
         f"x {r.GetMin()[0]:.2f}..{r.GetMax()[0]:.2f}, y {r.GetMin()[1]:.2f}..{r.GetMax()[1]:.2f}, z {bottom:.2f}..{r.GetMax()[2]:.2f}")
boxes = {n: size(f"/World/pick/{n}").GetSize() for F in (L["ground"], L["upper"]) for n in F["pick"]}
test("boxes to fetch fit in the gripper", all(0.05 < b[1] < 0.065 and 0.09 < b[0] < 0.11 and 0.07 < b[2] < 0.09 for b in boxes.values()), {n: [round(v, 3) for v in b] for n, b in boxes.items()})
if RAMP:
    a, b = size("/World/stairs/flight_1"), size("/World/stairs/flight_2")
    test("flights meet floor, landing and deck", max(abs(a.GetMax()[2] - land_z), abs(b.GetMax()[2] - DECK_Z), abs(b.GetMax()[0] - (cx - H))) < 0.01 and land_x > L["hall_racks"][2] + 1.5,
         f"slope {math.degrees(math.atan2(land_z, sx - ramp_x)):.1f} deg, {land_x - L['hall_racks'][2]:.2f} m between landing and the west racks")
test("stairs solid", any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(st.GetPrimAtPath("/World/stairs"))), f"x {s.GetMin()[0]:.2f}..{s.GetMax()[0]:.2f}, y {s.GetMin()[1]:.2f}..{s.GetMax()[1]:.2f}")
sys.exit(0 if ok else 1)
