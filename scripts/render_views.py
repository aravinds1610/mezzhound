"""Take pictures of worlds/warehouse.usda:  ~/isaacsim/python.sh scripts/render_views.py   ->  runs/view_*.png"""
import os
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1280, "height": 800, "multi_gpu": False})
import carb  # noqa: E402
import omni.usd  # noqa: E402
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VIEWS = {  # name: camera position, looks at, hide the roof
    "landing": ((-8.4, 1.6, 4.0), (-3.6, 5.6, 1.9), False),
    "stairs": ((-7.5, -3.5, 3.6), (1.5, 6.5, 1.6), False),
    "ground": ((-6.5, -10.5, 2.2), (4.5, 5.0, 1.3), False),
    "upper": ((2.0, 2.0, 5.6), (6.5, 11.0, 3.8), False),
    "above": ((-17, -21, 24), (0, 3.5, 0), True),
}
ctx = omni.usd.get_context()
ctx.open_stage(str(ROOT / "worlds/warehouse.usda"))
stage = ctx.get_stage()
cam = UsdGeom.Camera.Define(stage, "/World/view_cam")
cam.CreateFocalLengthAttr(16.0)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500))
op = cam.AddTransformOp()
vp = get_active_viewport()
vp.camera_path = "/World/view_cam"
carb.settings.get_settings().set("/app/viewport/grid/enabled", False)
start = time.time()
while time.time() - start < 60:
    app.update()
    if ctx.get_stage_loading_status()[2] == 0 and time.time() - start > 5:
        break
print(f"[view] loaded in {time.time() - start:.0f} s", flush=True)
roof = [q for q in Usd.PrimRange(stage.GetPrimAtPath("/World/hall")) if q.IsA(UsdGeom.Xformable)
        and any(w in q.GetName() for w in ("Ceiling", "Beam", "PillarA_9M", "PillarPart", "WallA", "WallWire"))]
for name in VIEWS:
    (ROOT / f"runs/view_{name}.png").unlink(missing_ok=True)
for name, (eye, at, open_roof) in VIEWS.items():
    if open_roof:
        for q in roof:
            UsdGeom.Imageable(q).MakeInvisible()
    op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(0, 0, 1)).GetInverse())
    for _ in range(45):
        app.update()
    capture_viewport_to_file(vp, str(ROOT / f"runs/view_{name}.png"))
    for _ in range(100):  # the picture is written a few frames later
        app.update()
        if (ROOT / f"runs/view_{name}.png").exists():
            break
print("[view] done", flush=True)
sys.stdout.flush()
os._exit(0)
