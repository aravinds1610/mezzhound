"""The layered map: lidar points that are already placed in the building become floor height and free/blocked/unknown per 5 cm cell,
in three layers: ground, ramp, upper. numpy and scipy only, no ROS. Used by map_live.py.
  /usr/bin/python3 scripts/layered_map.py build runs/lidar_short.npz --out maps          -> layered.npz, ground.pgm/.yaml, upper.pgm/.yaml
  /usr/bin/python3 scripts/layered_map.py picture maps/layered.npz maps/layered.png

How it works (point cloud tomography, simplified): points are counted in small boxes (voxels). In each column of boxes, a thin dense
bunch of points with nothing above it for 0.75 m is a surface the robot could stand on. The surfaces that connect, cell to cell, to
where the robot walked are kept: only wide ones carry the connection, so the top of a rail or a beam does not, and nothing connects
across a floor cell with something solid on it, so the floor behind a shelf's edge stays unknown. Large flat ones are the
floors (the lowest is ground, one at least 2 m higher is upper); what connects them by a slope, and the flat landing on the way, is the
ramp. A flat ledge a little below a floor is that floor's beams, not a place to stand. Nothing is read from config/layout.yaml.

Also, on the two floors: barely seen floor between solid things that are less than 0.4 m apart is blocked (the robot is 0.4 m wide,
and the lidar samples a shelf above it only every few tens of cm). Unknown holes up to 3 cells wide that are completely surrounded by free
floor at the same height are filled in as free. Floor the robot can't get to from where it walked is not marked free."""
import argparse
import threading
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

X0, Y0, RES, NX, NY = -11.0, -13.0, 0.05, 430, 640                # the grid, shared with the other tools
LAYERS = ("ground", "ramp", "upper")
GROUND, RAMP, UPPER = 0, 1, 2
FREE, BLOCKED, UNKNOWN = 0, 100, -1

Z0, DZ, NZ = -1.0, 0.02, 400          # voxels are 2 cm high, from -1 m to 7 m
FULL = 60000                          # a voxel stops counting here

CLEAR_FROM, CLEAR_TO = 0.10, 0.75     # something solid this far above a floor blocks the cell (the robot is 0.62 m tall)
MIN_FLOOR = 2                         # points that make a floor
MIN_SOLID, SOLID_SHARE = 2, 0.02      # points that make something solid: at least 2, and 2% of the floor's points (stray points)
MAX_STEP = 0.06                       # largest height step between two cells of one surface (a 17 degree slope: 1.5 cm a cell)
GAP = 5                               # surfaces connect across this many unseen cells
NARROW = 9                            # gaps between solid cells up to 8 cells (0.4 m, the robot's width) are blocked too,
THIN = 20                             # where the floor was seen by fewer points than this
WIDE = 6                              # a surface is wide when this many of the 8 cells around it continue it (a rail has 5 at most)
LEVEL_CELLS = 400                     # a floor level: at least 1 m2 at one height
STOREY = 2.0                          # the upper floor is at least this much above the ground floor
LEVEL_TOL = 0.045                     # this close to a level counts as that floor
RAMP_RISE = 0.20                      # surfaces off the levels must get this far from them to be a ramp, else it is noise
LEDGE, FLAT = 0.45, 0.12              # off a level but within this of it, and flatter than this (7 degrees): a floor's beams

STAND = 0.33                          # the robot's middle above its feet
BODY_ROOM = 0.25                      # half the robot's width and a cell: narrower places are not floor it can use

SELF_SIDE, SELF_TOP = 0.45, 0.70      # points this close sideways and below this height above the feet are the robot itself


def self_points(points, robot):
    """True for points that are the robot itself. robot: where its middle was (x, y, z) when each point was measured."""
    near = np.hypot(points[:, 0] - robot[:, 0], points[:, 1] - robot[:, 1]) < SELF_SIDE
    return near & (points[:, 2] < robot[:, 2] - STAND + SELF_TOP)


def height_bin(z):
    return np.floor((z - Z0) / DZ).astype(np.int64)


class LayeredMap:
    def __init__(self):
        self.counts = np.zeros(NY * NX * NZ, np.uint16)         # one column of NZ voxels per cell; memory is only used where points are
        self.keys = np.zeros(0, np.int64)                       # the voxels that hold points, in order
        self.new_keys, self.path = [], []
        self.lock = threading.Lock()                            # add() and build() may run in different threads
        self.height = np.full((3, NY, NX), np.nan, np.float32)
        self.state = np.full((3, NY, NX), UNKNOWN, np.int8)
        self.levels = {}                                        # measured floor heights: "ground", "upper"

    def add(self, points, robot=None):
        """points: (n, 3) in the building. robot (optional): (n, 3) where the robot was for each point, to drop points of itself."""
        points = np.asarray(points, float)
        if robot is not None:
            points = points[~self_points(points, robot)]
        ix = np.floor((points[:, 0] - X0) / RES)
        iy = np.floor((points[:, 1] - Y0) / RES)
        iz = np.floor((points[:, 2] - Z0) / DZ)
        inside = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (iz >= 0) & (iz < NZ)
        key = (iy[inside].astype(np.int64) * NX + ix[inside].astype(np.int64)) * NZ + iz[inside].astype(np.int64)
        key, n = np.unique(key, return_counts=True)
        with self.lock:
            old = self.counts[key]
            self.new_keys.append(key[old == 0])
            self.counts[key] = np.minimum(old.astype(np.int64) + n, FULL)

    def add_path(self, poses):
        """poses: rows of time, x, y, z, ... of the robot's middle, as in /odom."""
        poses = np.atleast_2d(np.asarray(poses, float))
        with self.lock:
            self.path.append(poses[:, 1:4].copy())

    def build(self):
        """Works out height, state and levels from everything added so far."""
        height = np.full((3, NY * NX), np.nan, np.float32)
        state = np.full((3, NY * NX), UNKNOWN, np.int8)
        with self.lock:
            if self.new_keys:
                self.keys = np.sort(np.concatenate([self.keys, *self.new_keys]), kind="stable")
                self.new_keys = []
            keys = self.keys
            count = self.counts[keys].astype(np.int64)
            path = np.vstack(self.path) if self.path else np.zeros((0, 3))
        levels = {}
        if len(keys) and len(path):
            self._build(keys, count, path, height, state, levels)
        self.height, self.state, self.levels = height.reshape(3, NY, NX), state.reshape(3, NY, NX), levels
        return self

    def _build(self, keys, count, path, height, state, levels):
        running = np.concatenate([[0], np.cumsum(count)])
        running_z = np.concatenate([[0], np.cumsum(count * (keys % NZ))])

        def total(low, high, sums=running):
            """Points in the voxels low <= key < high."""
            return sums[np.searchsorted(keys, high)] - sums[np.searchsorted(keys, low)]

        cell, z = find_surfaces(keys, count, total, running_z)
        if not len(cell):
            return
        seen = np.zeros(NY * NX, bool)                                          # cells with any points at all
        seen[keys // NZ] = True

        def floor_points(cells, h):
            """Points within 5 cm of a floor at height h in these cells."""
            return total(cells * NZ + height_bin(h - 0.05), cells * NZ + height_bin(h + 0.05) + 1)

        def something_solid(cells, h):
            """Is there something in these cells between 0.10 and 0.75 m above a floor at height h?"""
            solid = total(cells * NZ + height_bin(h + CLEAR_FROM + DZ / 2), cells * NZ + height_bin(h + CLEAR_TO + DZ / 2))
            return solid >= np.maximum(MIN_SOLID, SOLID_SHARE * floor_points(cells, h))

        cell, z, layer, ground, upper = walkable(cell, z, path, something_solid, np.flatnonzero(seen))
        if ground is None:
            return
        levels["ground"] = ground
        if upper is not None:
            levels["upper"] = upper

        surface = np.full((3, NY * NX), np.nan, np.float32)
        for k in range(3):
            surface[k, cell[layer == k]] = z[layer == k]
        refs = []
        for k in range(3):
            has = ~np.isnan(surface[k]).reshape(NY, NX)
            ref = np.full(NY * NX, np.nan)
            if has.any():
                far, (row, col) = ndimage.distance_transform_edt(~has, return_indices=True)
                reach = (np.inf, 0.2, 2.0)[k]                                 # how far from seen floor something solid still counts
                ref = np.where(far.ravel() * RES <= reach, surface[k][(row * NX + col).ravel()], np.nan)
            refs.append(ref)
            cells = np.flatnonzero(~np.isnan(ref) & seen)
            # the two floors are flat: measure from their level, which is steadier than one cell's own height
            h = ref[cells] if k == RAMP else np.full(len(cells), levels.get(LAYERS[k], 0.0))
            blocked = something_solid(cells, h)
            state[k][~np.isnan(surface[k])] = FREE
            state[k][cells[blocked]] = BLOCKED
            known = state[k] != UNKNOWN
            height[k][known] = np.where(np.isnan(surface[k][known]), ref[known], surface[k][known])

        # where the ramp is just off the ground, those cells are ramp, not ground
        on_ramp = np.abs(surface[RAMP] - refs[GROUND]) < CLEAR_FROM
        state[GROUND][on_ramp], height[GROUND][on_ramp] = UNKNOWN, np.nan

        # gaps between solid things, but only where the floor was barely seen: well measured floor speaks for itself
        for k in (GROUND, UPPER):
            thin = floor_points(np.arange(NY * NX), np.full(NY * NX, levels.get(LAYERS[k], 0.0))) < THIN
            state[k][close_gaps(state[k] == BLOCKED) & (state[k] == FREE) & thin] = BLOCKED

        for k in range(3):
            fill_holes(state[k].reshape(NY, NX), height[k].reshape(NY, NX))
            lost = unreachable(state[k].reshape(NY, NX), height[k].reshape(NY, NX), path).ravel()
            if k == RAMP:                                                       # still a ramp: the flat maps must keep it closed
                state[k][lost] = BLOCKED
            else:
                state[k][lost], height[k][lost] = UNKNOWN, np.nan

        # a drop: next to free floor, a wide area with nothing at all at floor height, but something seen far below.
        # "Wide" (more than 0.4 m) keeps the gaps between the lidar's rings on a floor from counting.
        for k in (RAMP, UPPER):
            beside = ndimage.binary_dilation((state[k] == FREE).reshape(NY, NX), np.ones((3, 3))).ravel()
            cells = np.flatnonzero(beside & (state[k] == UNKNOWN) & ~np.isnan(refs[k]))
            if not len(cells):
                continue
            _, (row, col) = ndimage.distance_transform_edt(np.isnan(refs[k]).reshape(NY, NX), return_indices=True)
            h = refs[k][(row * NX + col).ravel()]                                             # the nearest floor's height
            start = np.arange(NY * NX) * NZ
            empty = total(start + height_bin(h - 0.35), start + height_bin(h + CLEAR_TO)) == 0
            wide = ndimage.minimum_filter(empty.reshape(NY, NX), NARROW, mode="constant")     # middles of empty NARROW squares
            wide = ndimage.maximum_filter(wide, NARROW + 2, mode="constant").ravel()          # the squares, and one cell around
            cells = cells[empty[cells] & wide[cells]]
            start = cells * NZ
            drop = cells[total(start, start + np.maximum(height_bin(h[cells] - 0.35), 0)) >= MIN_SOLID]
            state[k][drop], height[k][drop] = BLOCKED, refs[k][drop]

    def save(self, path):
        np.savez_compressed(path, x0=X0, y0=Y0, res=RES, layers=np.array(LAYERS), height=self.height, state=self.state)

    def flat_maps(self):
        """The two maps Nav2 uses, name -> (grid of 0 free / 100 blocked / -1 unknown, floor height). Every ramp cell is blocked."""
        ramp = ndimage.binary_closing(self.state[RAMP] != UNKNOWN, np.ones((3, 3)))
        out = {}
        for name, k in (("ground", GROUND), ("upper", UPPER)):
            grid = self.state[k].copy()
            grid[ramp] = BLOCKED
            out[name] = (grid, self.levels.get(name))
        return out

    def export_flat(self, folder):
        """ground.pgm/.yaml and upper.pgm/.yaml for Nav2's map_server."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, (grid, _) in self.flat_maps().items():
            pixels = np.full(grid.shape, 205, np.uint8)
            pixels[grid == FREE], pixels[grid == BLOCKED] = 254, 0
            header = f"P5\n{NX} {NY}\n255\n".encode()
            (folder / f"{name}.pgm").write_bytes(header + np.flipud(pixels).tobytes())        # a picture's first row is the north edge
            (folder / f"{name}.yaml").write_text(f"image: {name}.pgm\nmode: trinary\nresolution: {RES}\norigin: [{X0}, {Y0}, 0.0]\n"
                                                 "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")


def find_surfaces(keys, count, total, running_z):
    """Thin bunches of points with free height above them -> the cell of each and its height, in cell order."""
    level = keys % NZ
    touching = np.diff(keys) == 1                                              # this voxel and the ones just below and above
    around = count.copy()
    around[1:] += np.where(touching, count[:-1], 0)
    around[:-1] += np.where(touching, count[1:], 0)
    maybe = np.flatnonzero((around >= MIN_FLOOR) & (level >= 2) & (level < NZ - 40))
    above = total(keys[maybe] + int(round(CLEAR_FROM / DZ)), keys[maybe] + int(round(CLEAR_TO / DZ)) + 1)
    found = maybe[above < np.maximum(MIN_SOLID, SOLID_SHARE * around[maybe])]
    at, n = keys[found], count[found]
    if not len(at):
        return at, at.astype(np.float32)
    first = np.flatnonzero(np.concatenate([[True], np.diff(at) > 5]))           # voxels within 10 cm of each other are one surface
    peak = np.maximum.reduceat(n, first)
    size = np.diff(np.append(first, len(at)))
    top = np.maximum.reduceat(np.where(n >= 0.3 * np.repeat(peak, size), at, -1), first)    # its upper side: that is what one stands on
    points = total(top - 2, top + 2)
    middle = total(top - 2, top + 2, running_z) / points
    return top // NZ, (Z0 + (middle + 0.5) * DZ).astype(np.float32)


def close_gaps(solid):
    """Solid cells (one flag per cell of the grid), with the gaps the robot could not pass filled in."""
    grown = ndimage.maximum_filter(solid.reshape(NY, NX), NARROW, mode="constant")   # grow, then shrink back ("closing")
    return ndimage.minimum_filter(grown, NARROW, mode="constant").ravel()


def walkable(cell, z, path, something_solid, seen):
    """Of all surfaces, those the robot could reach from where it walked, and the layer of each."""
    a, b, dr, dc = connect(cell, z)
    reach = np.maximum(np.abs(dr), np.abs(dc))
    n = len(z)
    wide = np.bincount(a[reach <= 1], minlength=n) + np.bincount(b[reach <= 1], minlength=n) >= WIDE

    feet = path[:, 2] - STAND
    stretch = 0.8 / 0.10                                                        # within 0.8 m sideways and 0.10 m in height
    walked = cKDTree(np.column_stack([path[:, 0], path[:, 1], feet * stretch])[::5])
    xy = np.column_stack([X0 + (cell % NX + 0.5) * RES, Y0 + (cell // NX + 0.5) * RES, z * stretch])
    by_robot = np.isfinite(walked.query(xy, p=np.inf, distance_upper_bound=0.8)[0])

    passable = np.ones(len(a), bool)

    def linked(usable, start):
        """The usable surfaces that connect, through usable ones, to one in start."""
        both = usable[a] & usable[b] & passable
        part = components(n, a[both], b[both])
        return usable & np.isin(part, np.unique(part[usable & start]))

    kept = linked(wide, by_robot)
    if not kept.any():
        return cell, z, z, None, None
    ground, upper = find_levels(z[kept], feet)
    floors = [(GROUND, ground)] + ([(UPPER, upper)] if upper is not None else [])
    off = np.column_stack([np.abs(z - h) for _, h in floors])
    nearest = np.array([k for k, _ in floors])[off.argmin(1)]
    away = off.min(1)

    for k, h in floors:                                                         # no step across a floor cell with something solid on it
        solid = np.zeros(NY * NX, bool)
        solid[seen] = something_solid(seen, np.full(len(seen), h))
        solid = close_gaps(solid)
        at_floor = np.abs(z - h) <= LEVEL_TOL
        long = np.flatnonzero((reach >= 2) & at_floor[a] & at_floor[b])
        for t in range(1, GAP):
            e = long[reach[long] > t]
            between = cell[a[e]] + np.rint(dr[e] * t / reach[e]).astype(int) * NX + np.rint(dc[e] * t / reach[e]).astype(int)
            passable[e[solid[between]]] = False

    off_level = away > LEVEL_TOL
    ledge = off_level & (away < LEDGE) & (slopes(z, a, b, dr, dc, kept & off_level) < FLAT)
    kept = linked(wide & ~ledge, by_robot)
    layer = np.where(away <= LEVEL_TOL, nearest, RAMP)

    # surfaces off the levels that never get far from them are neither floor nor ramp
    slope = kept[a] & kept[b] & (layer[a] == RAMP) & (layer[b] == RAMP)
    part = components(n, a[slope], b[slope])
    rise = np.zeros(part.max() + 1)
    np.maximum.at(rise, part[kept], away[kept])
    kept &= (layer != RAMP) | (rise[part] >= RAMP_RISE)

    # the first and last few cm of the ramp are within the floor's tolerance: hand them to the ramp
    near = (reach <= 1) & kept[a] & kept[b]
    for _ in range(3):
        for i, j in ((a[near], b[near]), (b[near], a[near])):
            grow = (layer[i] != RAMP) & (layer[j] == RAMP) & (away[i] > 0.015) & (away[j] > away[i])
            layer[i[grow]] = RAMP

    # now the thin parts: floor seen only as separate rings of points further away, and the ramp's own edges
    out = kept.copy()
    for k, h in floors:
        out |= linked((layer == k) & (np.abs(z - h) <= LEVEL_TOL), kept)
    edge = np.zeros(n, bool)
    for i, j in ((a, b), (b, a)):
        edge[i[(reach <= 2) & kept[j] & (layer[j] == RAMP)]] = True
    edge &= ~out & ~ledge
    layer[edge] = RAMP
    out |= edge

    # a rail beside a slope has that slope below it within three cells (rail and blur); a slope itself never does
    low = np.full(NY * NX, np.inf, np.float32)
    ramp = out & (layer == RAMP)
    np.minimum.at(low, cell[ramp], z[ramp])
    above = z - ndimage.minimum_filter(low.reshape(NY, NX), 7).ravel()[cell]
    out &= ~((layer == RAMP) & (above > 0.3) & (above < 1.1))
    return cell[out], z[out], layer[out], ground, upper


def connect(cell, z):
    """Pairs of surfaces near each other and at nearly the same height, and how many rows and columns they are apart."""
    number = np.arange(len(cell))
    first_in_cell = np.concatenate([[True], cell[1:] != cell[:-1]])
    slot = number - np.maximum.accumulate(np.where(first_in_cell, number, 0))   # 0 for a cell's lowest surface, then 1, 2, ...
    slots = min(int(slot.max()) + 1, 6)
    at = np.full((slots, NY * NX), -1, np.int32)
    at[slot[slot < slots], cell[slot < slots]] = number[slot < slots]
    row, col = cell // NX, cell % NX
    pairs_a, pairs_b, rows, cols = [], [], [], []

    def look(nodes, dr, dc, partners=None):
        """Pairs of these nodes with a surface dr rows and dc columns away."""
        inside = nodes[(row[nodes] + dr >= 0) & (row[nodes] + dr < NY) & (col[nodes] + dc >= 0) & (col[nodes] + dc < NX)]
        there = cell[inside] + dr * NX + dc
        found, others = [], []
        for slot_at in at:                                                      # the cells' lowest surfaces, then the second, ...
            j = slot_at[there]
            has = j >= 0
            inside, there = inside[has], there[has]                             # a cell without this one has none above it either
            found.append(inside)
            others.append(j[has])
        i, j = np.concatenate(found), np.concatenate(others)
        step = np.abs(z[i] - z[j]) <= MAX_STEP
        if partners is not None:
            step &= partners[j]
        i, j = i[step], j[step]
        if partners is not None:                                                # looked backwards: keep the pair's direction
            i, j, dr, dc = j, i, -dr, -dc
        pairs_a.append(i)
        pairs_b.append(j)
        rows.append(np.full(len(i), dr, np.int8))
        cols.append(np.full(len(i), dc, np.int8))

    half = [(dr, dc) for dr in range(GAP + 1) for dc in range(-GAP, GAP + 1) if (dr > 0 or dc > 0) and dr * dr + dc * dc <= GAP * GAP]
    for dr, dc in half:
        if max(dr, abs(dc)) <= 2:
            look(number, dr, dc)
    # further apart only matters where a surface has an edge; one with all 8 cells around it is connected through them already
    near = np.concatenate([a[(np.abs(r) <= 1) & (np.abs(c) <= 1)] for a, r, c in zip(pairs_a, rows, cols)]
                          + [b[(np.abs(r) <= 1) & (np.abs(c) <= 1)] for b, r, c in zip(pairs_b, rows, cols)])
    surrounded = np.bincount(near, minlength=len(cell)) >= 8
    edge = number[~surrounded]
    for dr, dc in half:
        if max(dr, abs(dc)) > 2:
            look(edge, dr, dc)
            look(edge, -dr, -dc, partners=surrounded)
    return np.concatenate(pairs_a), np.concatenate(pairs_b), np.concatenate(rows), np.concatenate(cols)


def slopes(z, a, b, dr, dc, use):
    """How steep each surface is (rise per metre): a plane fitted to it and its partners, then averaged with theirs."""
    n = len(z)
    both = use[a] & use[b]
    a, b = a[both], b[both]
    x, y, rise = dc[both] * RES, dr[both] * RES, z[b] - z[a]
    summed = lambda v: np.bincount(a, v, n) + np.bincount(b, v, n)
    xx, xy, yy, xz, yz = summed(x * x), summed(x * y), summed(y * y), summed(x * rise), summed(y * rise)
    det = xx * yy - xy * xy
    ok = det > 1e-9
    gx, gy = np.zeros(n), np.zeros(n)
    gx[ok] = (yy * xz - xy * yz)[ok] / det[ok]
    gy[ok] = (xx * yz - xy * xz)[ok] / det[ok]
    for _ in range(2):
        times = 1 + np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
        gx, gy = [(g + np.bincount(a, g[b], n) + np.bincount(b, g[a], n)) / times for g in (gx, gy)]
    return np.hypot(gx, gy)


def components(n, a, b):
    return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)[1]


def find_levels(z, feet):
    """Heights of the ground floor and of the upper floor (None if not reached yet): large areas at one height."""
    bins = np.bincount(height_bin(z), minlength=NZ)
    wide = np.convolve(bins, np.ones(3, int), mode="same")
    peaks = np.flatnonzero((wide >= LEVEL_CELLS) & (wide == ndimage.maximum_filter1d(wide, 5)))
    found = [(float(np.median(z[np.abs(z - (Z0 + (p + 0.5) * DZ)) < 0.04])), int(wide[p])) for p in peaks]
    if not found:                                                               # very little seen so far: the lowest place walked on
        low = z[np.abs(z - feet.min()) < 0.1]
        return float(np.median(low if len(low) else z)), None

    def top_of_slab(h):
        """A floor's beams make a level of their own just below it: what one walks on is the highest level within 15 cm."""
        return max(other for other, _ in found if 0 <= other - h < 0.15)

    ground = top_of_slab(found[0][0])
    higher = [(n, h) for h, n in found if h >= ground + STOREY]
    return ground, top_of_slab(max(higher)[1]) if higher else None


def unreachable(state, height, path):
    """The free cells of one layer that the robot can't get to from where it walked: under a shelf, or between the railings of
    the two flights. Only things that were seen (blocked cells) are in its way, so floor further away stays."""
    col, row = ((path[:, 0] - X0) / RES).astype(int), ((path[:, 1] - Y0) / RES).astype(int)
    here = (col >= 0) & (col < NX) & (row >= 0) & (row < NY)
    col, row, feet = col[here], row[here], path[here, 2] - STAND
    here = (state[row, col] == FREE) & (np.abs(height[row, col] - feet) < 0.15)
    room = ndimage.distance_transform_edt(state != BLOCKED) * RES >= BODY_ROOM
    part, _ = ndimage.label(room)
    walked = np.unique(part[row[here], col[here]])
    walked = walked[walked > 0]
    if not len(walked):
        return np.zeros(state.shape, bool)
    return (state == FREE) & (ndimage.distance_transform_edt(~np.isin(part, walked)) * RES > BODY_ROOM)


def fill_holes(state, height):
    """Unknown holes no wider than 3 cells, with only free floor of one height around them, become free."""
    unknown = state == UNKNOWN
    hole, n = ndimage.label(unknown)
    if not n:
        return
    bad = np.zeros(n + 1, bool)
    bad[0] = True
    bad[hole[ndimage.binary_opening(unknown, np.ones((4, 4)))]] = True             # somewhere 4 cells wide
    bad[np.concatenate([hole[0], hole[-1], hole[:, 0], hole[:, -1]])] = True    # open to the edge of the map
    low, high = np.full(n + 1, np.inf), np.full(n + 1, -np.inf)
    total, times = np.zeros(n + 1), np.zeros(n + 1)
    rows, cols = np.nonzero(unknown & ~bad[hole])
    mine = hole[rows, cols]
    for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        r, c = rows + dr, cols + dc
        other = state[r, c]
        bad[mine[other == BLOCKED]] = True
        free = other == FREE
        np.minimum.at(low, mine[free], height[r[free], c[free]])
        np.maximum.at(high, mine[free], height[r[free], c[free]])
        np.add.at(total, mine[free], height[r[free], c[free]])
        np.add.at(times, mine[free], 1)
    good = ~bad & (times > 0) & (high - low <= MAX_STEP)
    fill = good[hole]
    state[fill] = FREE
    height[fill] = total[hole[fill]] / times[hole[fill]]


def picture(npz, png):
    """One panel per layer and a side view of a saved map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(npz) as d:
        height, state, x0, y0, res = d["height"], d["state"], float(d["x0"]), float(d["y0"]), float(d["res"])
    ny, nx = state.shape[1:]
    bg, unknown, ink, muted = "#14171c", "#252a33", "#d5dae1", "#87909d"
    colours, red = ("#3cbe6e", "#f0b428", "#508cf0"), "#dc3c3c"
    rgb = lambda c: np.array(matplotlib.colors.to_rgb(c))
    fig, axes = plt.subplots(1, 4, figsize=(22, 10), facecolor=bg, gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    extent = [x0, x0 + nx * res, y0, y0 + ny * res]
    for k, (ax, name) in enumerate(zip(axes, LAYERS)):
        image = np.tile(rgb(unknown), (ny, nx, 1))
        image[state[k] == FREE], image[state[k] == BLOCKED] = rgb(colours[k]), rgb(red)
        ax.imshow(image, origin="lower", extent=extent, interpolation="nearest")
        h = height[k][state[k] == FREE]
        ax.set_title(f"{name}: {(state[k] == FREE).sum()} free, {(state[k] == BLOCKED).sum()} blocked"
                     + (f"\nfloor {np.median(h):.2f} m" if len(h) and name != "ramp" else f"\n{h.min():.2f} to {h.max():.2f} m" if len(h) else ""), color=ink)
    side = axes[3]
    xs = x0 + (np.arange(nx) + 0.5) * res
    for k, name in enumerate(LAYERS):
        rows, cols = np.nonzero(state[k] != UNKNOWN)
        colour = np.where(state[k][rows, cols] == FREE, colours[k], red)
        side.scatter(xs[cols], height[k][rows, cols], s=3, c=colour, marker="s", linewidths=0)
    side.set(xlim=(x0, x0 + nx * res), ylim=(-0.5, 4.2))
    side.set_title("side view (from the south): floor height of every known cell\ngreen ground, yellow ramp, blue upper, red blocked", color=ink)
    for ax in axes:
        ax.set_facecolor(unknown)
        ax.tick_params(colors=muted)
    fig.tight_layout()
    fig.savefig(png, dpi=100, facecolor=bg)


def main():
    ap = argparse.ArgumentParser(description="The layered map: build it from recorded points, or draw a saved one.")
    sub = ap.add_subparsers(dest="do", required=True)
    b = sub.add_parser("build", help="FILE.npz with q (placed points) and P (poses) -> layered.npz and the flat maps")
    b.add_argument("file")
    b.add_argument("--out", default="maps")
    p = sub.add_parser("picture", help="a saved layered.npz -> a picture")
    p.add_argument("file")
    p.add_argument("png")
    args = ap.parse_args()
    if args.do == "picture":
        picture(args.file, args.png)
        print("wrote", args.png)
        return
    with np.load(args.file) as d:
        points, poses = d["q"], d["P"]
    m = LayeredMap()
    m.add_path(poses)
    for i in range(0, len(points), 100_000):
        m.add(points[i:i + 100_000])
    m.build()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    m.save(out / "layered.npz")
    m.export_flat(out)
    print("floor levels (m):", {k: round(v, 3) for k, v in m.levels.items()})
    for k, name in enumerate(LAYERS):
        print(f"{name}: {(m.state[k] == FREE).sum()} free, {(m.state[k] == BLOCKED).sum()} blocked")
    print("wrote", out / "layered.npz", out / "ground.pgm", out / "upper.pgm")


if __name__ == "__main__":
    main()
