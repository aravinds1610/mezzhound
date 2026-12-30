"""Tests of the truth map and of the coverage check. Make the truth first (scripts/truth_map.py), then:
  /usr/bin/python3 -m pytest tests/test_coverage.py -s       (-s shows the measured numbers)"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_coverage as C  # noqa: E402
import draw_plan as P  # noqa: E402
import truth_map as T  # noqa: E402

LAYOUT = T.LAYOUT
GROUND, RAMP, UPPER = 0, 1, 2
XS = T.X0 + T.RES * (np.arange(T.NX) + 0.5)
YS = T.Y0 + T.RES * (np.arange(T.NY) + 0.5)
X, Y = np.meshgrid(XS, YS)
DECK_Z = LAYOUT["deck"]["z"]


@pytest.fixture(scope="module")
def truth():
    assert T.OUT.exists(), "run scripts/truth_map.py first"
    assert T.OUT.stat().st_mtime > T.WORLD.stat().st_mtime, "maps/truth.npz is older than the model"
    return C.load_truth()


def as_map(truth):
    return {"x0": T.X0, "y0": T.Y0, "res": T.RES, "layers": np.array(T.LAYERS),
            "height": truth["height"].copy(), "state": truth["state"].copy()}


def extent(mask, rect, grow=0.15):
    """Edges (x min, y min, x max, y max) of the cells of `mask` in and just around a rectangle."""
    a, b, c, d = rect
    rows, cols = np.nonzero(mask & (X > a - grow) & (X < c + grow) & (Y > b - grow) & (Y < d + grow))
    assert len(rows), f"nothing solid at {rect}"
    half = T.RES / 2
    return np.array([XS[cols.min()] - half, YS[rows.min()] - half, XS[cols.max()] + half, YS[rows.max()] + half])


def first_blocked(state, start, step):
    """Walk from `start` in direction `step` (cells: x, y) to the first blocked cell. Returns its near edge."""
    j, i = T.cell_of(*start)
    while state[j, i] != T.BLOCKED:
        i, j = i + step[0], j + step[1]
    return XS[i] - step[0] * T.RES / 2 if step[0] else YS[j] - step[1] * T.RES / 2


# ---- the truth against layout.yaml

def test_rack_on_both_floors(truth):
    a, b, c, d = P.RACK
    for k in (GROUND, UPPER):
        state = truth["state"][k]
        found = [first_blocked(state, (6.0, 4.4), (1, 0)),
                 first_blocked(state, (LAYOUT["racks"]["x"], b - 0.8), (0, 1)),
                 first_blocked(state, (LAYOUT["racks"]["x"], d + 0.8), (0, -1))]
        print(f"rack, {T.LAYERS[k]}: west face {found[0]:.2f} (layout {a:.2f}), ends {found[1]:.2f} and {found[2]:.2f} (layout {b:.2f}, {d:.2f})")
        assert np.allclose(found, [a, b, d], atol=0.1)
        assert (state[(X > a + 0.1) & (X < c - 0.1) & (Y > b + 0.1) & (Y < d - 0.1)] == T.BLOCKED).all()


def test_columns(truth):
    for x, y in P.COLUMNS:
        found = extent(truth["state"][GROUND] == T.BLOCKED, (x - 0.2, y - 0.2, x + 0.2, y + 0.2))
        print(f"column at ({x:.2f}, {y:.2f}): solid from x {found[0]:.2f}..{found[2]:.2f}, y {found[1]:.2f}..{found[3]:.2f}")
        assert np.allclose(found, [x - 0.2, y - 0.2, x + 0.2, y + 0.2], atol=0.06)


def test_props(truth):
    for k, floor in ((GROUND, "ground"), (UPPER, "upper")):
        for name, rect in P.props(floor):
            found = extent(truth["state"][k] == T.BLOCKED, rect)
            print(f"{floor} {name:8s} layout {np.round(rect, 2)} truth {np.round(found, 2)}")
            assert np.allclose(found, rect, atol=0.1)


def ramp_height(x, y):
    """The ramp's surface as layout.yaml describes it."""
    stairs = LAYOUT["stairs"]
    foot_x, base_y = stairs["at"]
    flights = stairs["length"] - stairs["landing"]
    along = (foot_x - x) / flights              # 0 at the foot, 1 at the landing
    if along >= 1:
        return stairs["landing_z"]
    rise = along * stairs["landing_z"]
    return rise if y < base_y + stairs["flight_1"][1] + 0.1 else DECK_Z - rise


def test_ramp_at_ten_spots(truth):
    spots = [(1.0, 4.75), (0.0, 4.75), (-1.5, 4.75), (-3.0, 4.75), (-4.0, 4.75), (-4.0, 6.25), (-2.5, 6.25), (-1.0, 6.25), (0.5, 6.25), (1.2, 6.25)]
    for x, y in spots:
        found = truth["height"][RAMP][T.cell_of(x, y)]
        cx, cy = XS[T.cell_of(x, y)[1]], YS[T.cell_of(x, y)[0]]     # the height is that of the cell's middle
        print(f"ramp at ({x:5.2f}, {y:.2f}): truth {found:.3f} m, layout {ramp_height(cx, cy):.3f} m")
        assert abs(found - ramp_height(cx, cy)) < 0.02


def test_flat_heights(truth):
    for x, y in ((-6.0, 5.0), (-5.0, 6.5), (-4.5, 4.4)):
        assert abs(truth["height"][RAMP][T.cell_of(x, y)] - LAYOUT["stairs"]["landing_z"]) < 0.01
    for k, want in ((GROUND, 0.0), (UPPER, DECK_Z)):
        error = np.abs(truth["height"][k][truth["reachable_with_under_ramp"][k]] - want)
        print(f"{T.LAYERS[k]} floor: largest height error {100 * error.max():.2f} cm")
        assert error.max() < 0.01
    foot, top = truth["height"][RAMP][T.cell_of(1.22, 4.75)], truth["height"][RAMP][T.cell_of(1.22, 6.25)]
    print(f"ramp ends: foot {foot:.3f} m, top {top:.3f} m")
    assert abs(foot) < 0.02 and abs(top - DECK_Z) < 0.02


def test_walls(truth):
    """layout.yaml's hall is where the walls are ABOVE 3.1 m. Below that the model's wall panels stand further out
    (x -10.33 and 9.41, y -12.2 and 18.0, read from the triangles), with a skirting 3 cm in front, up to 0.15 m high."""
    state = truth["state"][GROUND]
    (x0, x1), (y0, y1) = LAYOUT["hall"]["x"], LAYOUT["hall"]["y"]
    for name, start, step, layout, panel in (("west", (-7.0, -6.0), (-1, 0), x0, -10.33), ("east", (6.0, 0.0), (1, 0), x1, 9.41),
                                             ("south", (0.0, -10.0), (0, -1), y0, -12.2), ("north", (-2.0, 16.0), (0, 1), y1, 18.0)):
        found = first_blocked(state, start, step)
        print(f"{name} wall: truth {found:.2f}, wall panel {panel:.2f}, layout.yaml {layout:.2f}, differs by {100 * abs(found - layout):.0f} cm")
        assert abs(found - panel) < 0.07


def test_second_opinion_from_the_2d_plan(truth):
    for k, floor, (a0, a1), (b0, b1) in ((GROUND, "ground", (P.X0, P.X1), (P.Y0, P.Y1)), (UPPER, "upper", P.DX, P.DY)):
        outside = (X < a0) | (X > a1) | (Y < b0) | (Y > b1)
        plan = outside.copy()
        for a, b, c, d in P.blocked(floor):
            plan |= (X > a) & (X < c) & (Y > b) & (Y < d)
        model = truth["state"][k] != T.FREE
        only_model = model & (ndimage.distance_transform_edt(~plan) * T.RES > 0.10)
        only_plan = plan & (ndimage.distance_transform_edt(~model) * T.RES > 0.10)
        explained = outside.copy()                               # walls stand further out than the plan's: test_walls
        if floor == "ground":
            a, b, c, d = LAYOUT["hall_racks"]
            behind = (X < -9.7) & (Y > b) & (Y < d)              # the plan draws the west racks right from -10.0; the
            explained |= behind                                  # model has empty floor between them and the wall,
            assert not truth["reachable"][k][behind].any()       # too narrow for the robot
            explained |= (X > P.WEST) & (X < P.SX) & (Y > P.F1[0]) & (Y < P.F2[1])   # the plan closes all of under the ramp
            a, b, c, d = LAYOUT["hall_cart"]
            explained |= (X > a) & (X < c) & (Y > b) & (Y < d)   # the cart stands turned, the plan draws its bounding box
        areas, count = ndimage.label(only_plan & ~explained, structure=np.ones((3, 3)))
        sizes = np.bincount(areas.ravel())[1:] * T.RES ** 2
        print(f"{floor}: model has it and the plan not: {only_model.sum() * T.RES ** 2:.2f} m2; plan has it and the model not: "
              f"{only_plan.sum() * T.RES ** 2:.2f} m2, of which unexplained: {count} spots, largest {sizes.max(initial=0):.4f} m2 (round corners)")
        assert not only_model.any()
        assert sizes.max(initial=0) < 0.01


# ---- where the robot can be

def test_all_places_reachable(truth):
    for k, floor in ((GROUND, "ground"), (UPPER, "upper")):
        for name, (x, y, _) in LAYOUT[floor]["places"].items():
            reachable = truth["reachable"][k][T.cell_of(x, y)]
            print(f"{floor} {name:14s} reachable: {bool(reachable)}")
            assert reachable, name


def test_reachable_cells(truth):
    for name in ("reachable", "reachable_with_under_ramp"):
        for k, layer in enumerate(T.LAYERS):
            here = truth[name][k]
            print(f"{name:26s} {layer:6s} {here.sum() * T.RES ** 2:6.1f} m2")
            assert here.any() and (truth["state"][k][here] == T.FREE).all()
            assert X[here].min() > -10.3 and X[here].max() < 9.41 and Y[here].min() > -12.2 and Y[here].max() < 18.0
    solid = truth["state"][GROUND] == T.BLOCKED
    gap = (ndimage.distance_transform_edt(~solid) * T.RES)[truth["reachable"][GROUND]].min()
    print(f"nearest reachable ground cell is {gap - T.RES / 2:.3f} m from something solid")
    assert gap - T.RES / 2 >= 0.30 - 1e-6


def test_under_the_ramp(truth):
    extra = truth["reachable_with_under_ramp"] & ~truth["reachable"]
    print(f"under the ramp: {extra[GROUND].sum() * T.RES ** 2:.1f} m2 can be entered")
    assert extra[GROUND].any() and not extra[RAMP].any() and not extra[UPPER].any()
    assert (extra[GROUND] <= ((X > P.WEST) & (X < P.SX) & (Y > P.F1[0]) & (Y < P.F2[1]))).all()
    assert extra[GROUND][T.cell_of(-5.5, 5.5)]                          # under the landing, 1.35 m clear
    assert not truth["reachable_with_under_ramp"][GROUND][T.cell_of(0.0, 4.75)]   # under the low end of flight 1


# ---- the check itself

def numbers(result):
    part, whole = result["total"]
    free = sum(result["free"].values())
    return 100 * part / whole, 100 * sum(result["unsafe"].values()) / free


def test_truth_as_map_is_perfect(truth):
    result = C.compare(truth, as_map(truth))
    print("truth as map: coverage %.2f%%, unsafe %.3f%%" % numbers(result))
    assert all(part == whole for part, whole in [*result["covered"].values(), result["total"], result["with_under_ramp"]])
    assert not any(result["unsafe"].values()) and not any(result["strict"].values()) and result["height_error"].max() == 0
    assert C.report(result)


def test_removed_patch_gives_exactly_that_drop(truth):
    mapped = as_map(truth)
    patch = (X > -3) & (X < -1) & (Y > -7) & (Y < -5)
    assert patch.sum() == 1600 and truth["reachable"][GROUND][patch].all()
    mapped["state"][GROUND][patch] = T.NO_FLOOR
    result = C.compare(truth, mapped)
    for part, whole in (result["covered"]["ground"], result["total"]):
        assert whole - part == 1600
        print(f"2 x 2 m patch removed: {100 * part / whole:.3f}% (expected {100 * (whole - 1600) / whole:.3f}%)")
    area, layer, x, y = result["missed"][0]
    print(f"biggest missed area: {layer} x {x:.2f} y {y:.2f} {area:.2f} m2")
    assert layer == "ground" and abs(area - 4.0) < 1e-9 and abs(x + 2) < 0.06 and abs(y + 6) < 0.06


def test_map_without_ramp_fails(truth):
    mapped = as_map(truth)
    mapped["state"][RAMP], mapped["height"][RAMP] = T.NO_FLOOR, np.nan
    result = C.compare(truth, mapped)
    print("no ramp: coverage %.2f%%, unsafe %.3f%%" % numbers(result))
    part, whole = result["covered"]["ramp"]                    # only the last bit at the top, where the upper floor overlaps it, still counts
    assert part < 0.05 * whole and not C.report(result)


def test_ramp_ends_may_carry_either_name(truth):
    mapped, h = as_map(truth), truth["height"][RAMP]
    for layer, ends in ((GROUND, h < 0.09), (UPPER, h > DECK_Z - 0.09)):
        ends &= truth["state"][RAMP] == T.FREE
        assert ends.sum() > 100
        mapped["height"][layer][ends], mapped["state"][layer][ends] = h[ends], T.FREE
        mapped["height"][RAMP][ends], mapped["state"][RAMP][ends] = np.nan, T.NO_FLOOR
    result = C.compare(truth, mapped)
    print("ramp ends named ground and upper: coverage %.2f%%, unsafe %.3f%%" % numbers(result))
    assert C.report(result) and result["covered"]["ramp"][0] == result["covered"]["ramp"][1]


def test_danger_on_the_upper_floor_is_not_hidden_by_the_total(truth):
    mapped = as_map(truth)
    strip = np.isnan(truth["height"][UPPER]) & (X > 0.7) & (X < 1.0) & (Y > 8) & (Y < 11)      # in the air, west of the railing
    assert strip.sum() > 200
    mapped["height"][UPPER][strip], mapped["state"][UPPER][strip] = DECK_Z, T.FREE
    result = C.compare(truth, mapped)
    total = sum(result["unsafe"].values()) / sum(result["free"].values())
    print(f"free floor in the air beside the upper floor: total unsafe {100 * total:.2f}%, upper {100 * result['unsafe']['upper'] / result['free']['upper']:.2f}%")
    assert total < C.UNSAFE_LIMIT and not C.report(result)


@pytest.mark.parametrize("axis, cells", [(2, 5), (2, -5), (1, 5), (1, -5)])
def test_shifted_map_fails_safety(truth, axis, cells):
    mapped = as_map(truth)
    for key in ("state", "height"):
        mapped[key] = np.roll(mapped[key], cells, axis=axis)
    result = C.compare(truth, mapped)
    coverage, unsafe = numbers(result)
    print(f"shifted {cells * T.RES:+.2f} m in {'x' if axis == 2 else 'y'}: coverage {coverage:.2f}%, unsafe {unsafe:.2f}%")
    assert unsafe >= 100 * C.UNSAFE_LIMIT and not C.report(result)


def test_all_free_map_fails_safety(truth):
    mapped = as_map(truth)
    mapped["state"][:] = T.FREE
    nominal = np.array([0.0, 0.0, DECK_Z], np.float32)[:, None, None]
    mapped["height"] = np.where(np.isnan(truth["height"]), nominal, truth["height"])
    result = C.compare(truth, mapped)
    coverage, unsafe = numbers(result)
    print(f"all free: coverage {coverage:.2f}%, unsafe {unsafe:.2f}%")
    assert coverage == 100 and unsafe > 50 and not C.report(result)


def test_one_cell_is_forgiven_and_two_are_not(truth):
    free = truth["state"] == T.FREE
    for cells, forgiven in ((1, True), (2, False)):
        mapped = as_map(truth)
        grown = ndimage.binary_dilation(free, structure=np.ones((1, 3, 3)), iterations=cells)
        mapped["state"][grown] = T.FREE
        result = C.compare(truth, mapped)
        unsafe, strict = sum(result["unsafe"].values()), sum(result["strict"].values())
        print(f"free areas grown by {cells} cell(s): unsafe {unsafe} cells, strict {strict}")
        assert strict > 0 and (unsafe == 0) == forgiven


def test_wrong_height_does_not_count(truth):
    mapped = as_map(truth)
    mapped["height"][UPPER] += 0.11
    mapped["height"][GROUND] += 0.09
    result = C.compare(truth, mapped)
    assert result["covered"]["upper"][0] < 0.01 * result["covered"]["upper"][1]     # the ramp's end still counts there
    assert result["covered"]["ground"][0] == result["covered"]["ground"][1]


def test_command_line(truth, tmp_path):
    def run(*arguments):
        done = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/check_coverage.py"), *map(str, arguments)], capture_output=True, text=True)
        print(f"$ check_coverage.py {Path(arguments[0]).name}: exit {done.returncode}\n{done.stdout}{done.stderr}")
        return done

    good, picture = tmp_path / "good.npz", tmp_path / "coverage.png"
    np.savez_compressed(good, **as_map(truth))
    done = run(good, "--picture", picture)
    assert done.returncode == 0 and "RESULT: PASS" in done.stdout and picture.stat().st_size > 10_000
    empty = as_map(truth)
    empty["state"][:] = T.NO_FLOOR
    np.savez_compressed(tmp_path / "empty.npz", **empty)
    assert run(tmp_path / "empty.npz").returncode == 1
    done = run(tmp_path / "nothing.npz")
    assert done.returncode == 2 and "does not exist" in done.stdout
    np.savez_compressed(tmp_path / "grid.npz", **{**as_map(truth), "x0": -10.0})
    done = run(tmp_path / "grid.npz")
    assert done.returncode == 2 and "section 6.4" in done.stdout
    np.savez_compressed(tmp_path / "shape.npz", **{**as_map(truth), "state": truth["state"][:, :100]})
    assert run(tmp_path / "shape.npz").returncode == 2
    np.savez_compressed(tmp_path / "keys.npz", x0=T.X0)
    assert run(tmp_path / "keys.npz").returncode == 2
