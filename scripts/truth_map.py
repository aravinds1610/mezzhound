"""Work out the true layered map from the 3D model, only to check the mapping against (format: section 6.4).
  ~/husky_isaac_terrain/.venv/bin/python scripts/truth_map.py   ->  maps/truth.npz and runs/truth.png
Needs only the USD library, not Isaac Sim. It shares no code with the map builder.

Per 5 cm cell and layer: the height of the floor, and free / blocked (something solid 0.10 to 0.75 m above the floor) / -1 (no floor).
reachable = cells where the robot's middle fits (0.30 m from anything solid or from a drop) and that connect to home.
The space under the ramp is left out of `reachable` and kept in `reachable_with_under_ramp`."""
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
WORLD, OUT, PICTURE = ROOT / "worlds/warehouse.usda", ROOT / "maps/truth.npz", ROOT / "runs/truth.png"
LAYOUT = yaml.safe_load((ROOT / "config/layout.yaml").read_text())

LAYERS = ("ground", "ramp", "upper")
X0, Y0, RES, NX, NY = -11.0, -13.0, 0.05, 430, 640
FREE, BLOCKED, NO_FLOOR = 0, 100, -1

LEFT_OUT = ("/World/robot", "/World/pick")          # the robot itself, and the small boxes it will move
RAMP_PARTS = ("/World/stairs/flight_", "/World/stair_posts/landing_extension")  # what the ramp layer stands on
FLAT = {"ground": (-0.03, 0.03), "upper": (LAYOUT["deck"]["z"] - 0.03, LAYOUT["deck"]["z"] + 0.03)}
BAND_LOW, BAND_HIGH = 0.10, 0.75                    # heights above the floor that the robot bumps into
ROBOT_ROOM = 0.30                                   # from the robot's middle to anything solid
SMALL_HOLE = 1.0 / RES ** 2                         # cells in 1 m2: the inside of a barrel or a crate is solid too
STEP = 0.05                                         # neighbouring cells connect if their floors differ by less


def read_model():
    """Every visible or solid shape, as (path, triangles [n, 3, 3] in metres, box or None)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(WORLD))
    transforms = UsdGeom.XformCache()
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]  # seen from outside
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if path.startswith(LEFT_OUT) or not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        visible = image.ComputeVisibility() != "invisible" and image.ComputePurpose() != "guide"
        if not (visible or prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        matrix = np.array(transforms.GetLocalToWorldTransform(prim))
        to_world = lambda points: points @ matrix[:3, :3] + matrix[3, :3]
        mirrored = np.linalg.det(matrix[:3, :3]) < 0
        box = None
        if prim.IsA(UsdGeom.Plane):                 # the endless ground plane; the floor box already covers it
            if abs(matrix[3, 2]) > 0.001:
                raise SystemExit(f"{path}: a plane that is not at 0 m, this script cannot read it")
            continue
        elif prim.IsA(UsdGeom.Cube):
            points = to_world(corners * UsdGeom.Cube(prim).GetSizeAttr().Get() / 2)
            triangles = points[np.array([t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))])]
            box = (points.min(0), points.max(0))
            if any(len(np.unique(points[:, k].round(4))) != 2 for k in range(3)):
                raise SystemExit(f"{path}: a turned box, this script only reads straight ones")
        elif prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = to_world(np.array(mesh.GetPointsAttr().Get(), float))
            counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
            index = np.array(mesh.GetFaceVertexIndicesAttr().Get())
            start = np.cumsum(counts) - counts
            fan = []
            for n in np.unique(counts):
                first = start[counts == n]
                fan += [np.stack([index[first], index[first + k], index[first + k + 1]], 1) for k in range(1, n - 1)]
            triangles = points[np.concatenate(fan)]
            mirrored ^= mesh.GetOrientationAttr().Get() == "leftHanded"
        else:
            raise SystemExit(f"{path}: cannot read shapes of type {prim.GetTypeName()}")
        if mirrored:
            triangles = triangles[:, ::-1]
        yield path, triangles, box


def floor_heights(triangles, lowest, highest):
    """Height at each cell centre that lies under a near-level triangle between these heights. NaN = none."""
    height = np.full(NY * NX, -np.inf)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    level = np.abs(normal[:, 2]) > 0.86 * np.linalg.norm(normal, axis=1)    # tilted less than 30 degrees
    t = triangles[level & (triangles[:, :, 2].min(1) >= lowest) & (triangles[:, :, 2].max(1) <= highest)]
    first = np.maximum(np.ceil((t[:, :, :2].min(1) - (X0, Y0)) / RES - 0.5), 0).astype(int)
    last = np.minimum(np.floor((t[:, :, :2].max(1) - (X0, Y0)) / RES - 0.5), (NX - 1, NY - 1)).astype(int)
    size = np.maximum(last - first + 1, 0)
    cells = size[:, 0] * size[:, 1]
    batch = np.cumsum(cells) // 2_000_000
    for b in np.unique(batch):
        pick = np.flatnonzero((batch == b) & (cells > 0))
        which = np.repeat(pick, cells[pick])
        k = np.arange(len(which)) - np.repeat(np.cumsum(cells[pick]) - cells[pick], cells[pick])
        i, j = first[which, 0] + k % size[which, 0], first[which, 1] + k // size[which, 0]
        a, ab, ac = t[which, 0], t[which, 1] - t[which, 0], t[which, 2] - t[which, 0]
        px, py = X0 + (i + 0.5) * RES - a[:, 0], Y0 + (j + 0.5) * RES - a[:, 1]
        area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
        u, v = (px * ac[:, 1] - py * ac[:, 0]) / area, (ab[:, 0] * py - ab[:, 1] * px) / area
        inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        np.maximum.at(height, (j * NX + i)[inside], (a[:, 2] + u * ab[:, 2] + v * ac[:, 2])[inside])
    height[np.isinf(height)] = np.nan
    return height.reshape(NY, NX)


def cut(triangles, axis, at):
    """Cut triangles that cross the plane `axis` = `at` (one value each) into three that do not."""
    rows = np.arange(len(triangles))
    value = triangles[rows, :, axis] - at[:, None]
    above = value > 0
    alone = np.where(above.sum(1) == 1, above.argmax(1), above.argmin(1))    # the corner on its own side
    a, b, c = (triangles[rows, (alone + k) % 3] for k in range(3))
    va, vb, vc = (value[rows, (alone + k) % 3] for k in range(3))
    ab = a + (b - a) * (va / (va - vb))[:, None]
    ac = a + (c - a) * (va / (va - vc))[:, None]
    ab[:, axis] = ac[:, axis] = at
    return np.concatenate([np.stack([a, ab, ac], 1), np.stack([ab, b, c], 1), np.stack([ab, c, ac], 1)])


def pieces_per_cell(triangles, lowest, highest):
    """Cut the triangles along the cell borders. Returns row, column, lowest z and highest z of each piece."""
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    # move 0.1 mm into the solid side, so a wall face exactly on a cell border belongs to the wall's cell
    todo = [triangles - (1e-4 * normal / np.maximum(length, 1e-12))[:, None, :]]
    out = [np.empty((0, 4))]
    while todo:
        t = todo.pop()
        if len(t) > 200_000:
            todo += np.array_split(t, len(t) // 200_000 + 1)
            continue
        low, high = t.min(1), t.max(1)
        keep = (high[:, 2] >= lowest) & (low[:, 2] <= highest)
        keep &= (high[:, 0] >= X0) & (low[:, 0] < X0 + NX * RES) & (high[:, 1] >= Y0) & (low[:, 1] < Y0 + NY * RES)
        t, low, high = t[keep], low[keep], high[keep]
        c0 = np.floor((low[:, :2] - (X0, Y0)) / RES + 1e-7).astype(int)
        c1 = np.maximum(np.ceil((high[:, :2] - (X0, Y0)) / RES - 1e-7).astype(int) - 1, c0)
        over = c1 > c0
        ready = ~over.any(1)
        inside = ready & (c0 >= 0).all(1) & (c0[:, 0] < NX) & (c0[:, 1] < NY)
        out.append(np.column_stack([c0[inside, 1], c0[inside, 0], low[inside, 2], high[inside, 2]]))
        for axis, start in ((0, X0), (1, Y0)):
            pick = over[:, axis] & (over[:, 0] == (axis == 0))           # x first, then y
            if pick.any():
                middle = (c0[pick, axis] + c1[pick, axis] + 1) // 2       # the middle one of the borders it crosses
                todo.append(cut(t[pick], axis, start + middle * RES))
    return np.concatenate(out)


def mark_solid(solid, height, triangles, box):
    """Add one shape to the solid cells of every layer."""
    top = max(np.nanmax(h) for h in height if np.isfinite(h).any()) + BAND_HIGH
    pieces = pieces_per_cell(triangles, BAND_LOW - 0.02, top)
    row, col = pieces[:, 0].astype(int), pieces[:, 1].astype(int)
    for layer, h in enumerate(height):
        floor = h[row, col]
        hit = (pieces[:, 3] >= floor + BAND_LOW) & (pieces[:, 2] <= floor + BAND_HIGH)
        if hit.any():
            r, c = row[hit], col[hit]
            mask = np.zeros((r.max() - r.min() + 1, c.max() - c.min() + 1), bool)
            mask[r - r.min(), c - c.min()] = True
            holes, n = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
            small = np.flatnonzero(np.bincount(holes.ravel(), minlength=n + 1) < SMALL_HOLE)
            mask |= np.isin(holes, small[small > 0])
            solid[layer, r.min():r.max() + 1, c.min():c.max() + 1] |= mask
        if box is not None:                         # a box is solid all through, not only at its faces
            low, high = box
            i0, j0 = np.maximum(np.floor((low[:2] + 1e-4 - (X0, Y0)) / RES).astype(int), 0)
            i1, j1 = np.minimum(np.floor((high[:2] - 1e-4 - (X0, Y0)) / RES).astype(int) + 1, (NX, NY))
            floor = h[j0:j1, i0:i1]
            solid[layer, j0:j1, i0:i1] |= (high[2] >= floor + BAND_LOW) & (low[2] <= floor + BAND_HIGH)


def room_around(height, solid, layer):
    """Distance from each cell centre to the nearest solid or floorless cell, as a robot on this layer meets it.
    Where the ramp joins the ground or the upper floor, the floor just continues."""
    floor, hard = height[layer].copy(), solid[layer].copy()
    missing = np.isnan(floor)
    near = floor[tuple(ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True))]
    for other in range(len(LAYERS)):
        joins = missing & np.isnan(floor) & (np.abs(height[other] - near) <= 0.15)
        floor[joins], hard[joins] = height[other][joins], solid[other][joins]
    return ndimage.distance_transform_edt(~(hard | np.isnan(floor))) * RES


def connected_to(height, fits, start):
    """The cells of `fits` [layer, row, column] that can be reached from `start`, step by step, over all layers."""
    number = np.arange(fits.size).reshape(fits.shape)
    pairs = []
    for dj, di in ((0, 1), (1, 0)):
        here = (slice(None, NY - dj), slice(None, NX - di))
        there = (slice(dj, None), slice(di, None))
        for a in range(len(LAYERS)):
            for b in range(len(LAYERS)):
                join = fits[a][here] & fits[b][there] & (np.abs(height[a][here] - height[b][there]) <= STEP)
                pairs.append((number[a][here][join], number[b][there][join]))
    a, b = (np.concatenate(v) for v in zip(*pairs))
    _, group = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(fits.size,) * 2), directed=False)
    if not fits[start]:
        raise SystemExit("home itself has no room for the robot")
    return fits & (group.reshape(fits.shape) == group[number[start]])


def cell_of(x, y):
    return int((y - Y0) // RES), int((x - X0) // RES)


def build():
    shapes = list(read_model())
    everything = np.concatenate([t for _, t, _ in shapes])
    on_ramp = np.concatenate([t for path, t, _ in shapes if path.startswith(RAMP_PARTS)])
    height = np.stack([floor_heights(everything, *FLAT["ground"]),
                       floor_heights(on_ramp, -0.03, LAYOUT["deck"]["z"] + 0.03),
                       floor_heights(everything, *FLAT["upper"])])
    solid = np.zeros(height.shape, bool)
    for _, triangles, box in shapes:
        mark_solid(solid, height, triangles, box)

    state = np.where(np.isnan(height), NO_FLOOR, np.where(solid, BLOCKED, FREE)).astype(np.int8)
    # half a cell extra: the solid thing reaches to the edge of its cell, not only to the middle
    fits = np.stack([(state[k] == FREE) & (room_around(height, solid, k) >= ROBOT_ROOM + RES / 2 - 1e-6) for k in range(3)])
    home = (0, *cell_of(*LAYOUT["ground"]["places"]["home"][:2]))
    with_under = connected_to(height, fits, home)
    rows, cols = np.nonzero(np.isfinite(height[1]))             # the ramp's own floor plan
    closed = fits.copy()
    closed[0, rows.min():rows.max() + 1, cols.min():cols.max() + 1] = False
    return {"x0": X0, "y0": Y0, "res": RES, "layers": np.array(LAYERS), "height": height.astype(np.float32),
            "state": state, "reachable": connected_to(height, closed, home), "reachable_with_under_ramp": with_under}


def draw(truth):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    colours = {"no floor": "#14171c", "blocked": "#d9dde3", "free, but no room or not reachable": "#5d6673",
               "reachable": "#2f9e5b", "reachable only if under the ramp counts": "#e0a52e"}
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in colours.values()])
    fig, axes = plt.subplots(1, 3, figsize=(21, 11.5))
    extent = (X0, X0 + NX * RES, Y0, Y0 + NY * RES)
    for k, (ax, name) in enumerate(zip(axes, LAYERS)):
        kind = np.select([truth["reachable"][k], truth["reachable_with_under_ramp"][k], truth["state"][k] == BLOCKED,
                          truth["state"][k] == FREE], [3, 4, 1, 2], 0)
        ax.imshow(rgb[kind], origin="lower", extent=extent, interpolation="nearest")
        area = truth["reachable"][k].sum() * RES ** 2
        ax.set_title(f"{name}: {area:.1f} m2 reachable")
        for floor in ("ground", "upper"):
            if floor == name:
                for place, (x, y, _) in LAYOUT[floor]["places"].items():
                    ax.plot(x, y, "o", ms=5, mfc="#ff3fa4", mec="black")
                    ax.annotate(place, (x, y), (4, 3), textcoords="offset points", fontsize=8, color="black",
                                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    fig.legend(handles=[Patch(fc=c, ec="black", label=n) for n, c in colours.items()], loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    PICTURE.parent.mkdir(exist_ok=True)
    fig.savefig(PICTURE, dpi=100)


if __name__ == "__main__":
    truth = build()
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **truth)
    for k, name in enumerate(LAYERS):
        print(f"{name:6s} floor {np.isfinite(truth['height'][k]).sum() * RES ** 2:7.1f} m2, reachable "
              f"{truth['reachable'][k].sum() * RES ** 2:6.1f} m2, with under the ramp "
              f"{truth['reachable_with_under_ramp'][k].sum() * RES ** 2:6.1f} m2")
    draw(truth)
    print("wrote", OUT, "and", PICTURE)
