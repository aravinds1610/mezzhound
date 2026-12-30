"""Is the map good enough? Compare a layered map with the truth from the 3D model (section 6.4).
  /usr/bin/python3 scripts/check_coverage.py [maps/layered.npz] [--picture runs/coverage.png]
Make the truth first with scripts/truth_map.py. Exit code 0 = PASS, 1 = FAIL, 2 = a file is missing or does not fit.

Coverage: of the cells the robot can reach (truth), the share the map marks free at the same height (within 0.10 m).
Safety: of the cells the map marks free, the share that is blocked or has no floor in the truth. A free cell one cell
(5 cm) beside a truly free one is forgiven, because walls are only measured to a few centimetres.
Both are judged for every layer. Within 0.5 m of where the ramp meets a floor, either layer's name is right: only the height counts there."""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from truth_map import FREE, LAYERS, NX, NY, OUT as TRUTH, RES, ROOT, WORLD, X0, Y0

MAP = ROOT / "maps/layered.npz"
NEED_COVERAGE = 0.97        # in total and on every layer
UNSAFE_LIMIT = 0.005        # share of the free cells; must be below this, in total and on every layer
HEIGHT_OK = 0.10            # metres
JOINT = 0.5                 # metres around the ends of the ramp where both layer names are accepted
MISSED_LISTED = 8


class BadFile(Exception):
    pass


def load(path, extra=()):
    """Read a layered map and check that it uses the grid of section 6.4."""
    path = Path(path)
    if not path.exists():
        raise BadFile(f"{path} does not exist")
    try:
        with np.load(path, allow_pickle=False) as file:
            data = {key: file[key] for key in ("x0", "y0", "res", "layers", "height", "state", *extra)}
    except KeyError as missing:
        raise BadFile(f"{path}: {missing.args[0]}") from None
    except Exception as error:
        raise BadFile(f"{path} cannot be read: {error}") from None
    for key, want in (("x0", X0), ("y0", Y0), ("res", RES)):
        if data[key].size != 1 or abs(float(data[key]) - want) > 1e-6:
            raise BadFile(f"{path}: {key} is {data[key]}, section 6.4 says {want}")
    names = tuple(n.decode() if isinstance(n, bytes) else str(n) for n in data["layers"])
    if names != LAYERS:
        raise BadFile(f"{path}: layers are {names}, section 6.4 says {LAYERS}")
    for key in ("height", "state", *extra):
        if data[key].shape != (len(LAYERS), NY, NX):
            raise BadFile(f"{path}: {key} has shape {data[key].shape}, section 6.4 says {(len(LAYERS), NY, NX)}")
    return data


def load_truth(path=TRUTH):
    return load(path, extra=("reachable", "reachable_with_under_ramp"))


def joints(truth):
    """For each pair of layers, the cells where both names are accepted: around the ends of the ramp."""
    ramp, none = LAYERS.index("ramp"), np.zeros((NY, NX), bool)
    both = [[none] * len(LAYERS) for _ in LAYERS]
    for floor in set(range(len(LAYERS))) - {ramp}:
        end = np.abs(truth["height"][ramp] - np.nanmedian(truth["height"][floor])) < HEIGHT_OK
        both[ramp][floor] = both[floor][ramp] = ndimage.distance_transform_edt(~end) * RES <= JOINT
    return both


def compare(truth, mapped):
    """All the numbers, without judging them."""
    free = mapped["state"] == FREE
    same_height = lambda a, b: np.abs(a - b) < HEIGHT_OK                         # NaN counts as wrong
    joint = joints(truth)
    covered = np.stack([np.any([free[m] & same_height(mapped["height"][m], h) & (m == k or joint[k][m]) for m in range(len(LAYERS))], axis=0)
                        for k, h in enumerate(truth["height"])])
    reach, under = truth["reachable"], truth["reachable_with_under_ramp"]
    truly_free = truth["state"] == FREE
    good, strictly_good = (ndimage.binary_dilation(truly_free, structure=np.ones((1, 3, 3))), truly_free.copy())
    for k in range(len(LAYERS)):                                                # the same floor under a neighbour layer's name
        for other in set(range(len(LAYERS))) - {k}:
            nearest = ndimage.distance_transform_edt(~truly_free[other], return_distances=False, return_indices=True)
            same = joint[k][other] & same_height(mapped["height"][k], truth["height"][other][tuple(nearest)])
            good[k] |= same & ndimage.binary_dilation(truly_free[other], structure=np.ones((3, 3)))
            strictly_good[k] |= same & truly_free[other]
    unsafe = free & ~good
    error = np.abs(mapped["height"] - truth["height"])[free]
    missed = []
    for k, name in enumerate(LAYERS):
        areas, count = ndimage.label(reach[k] & ~covered[k], structure=np.ones((3, 3)))
        for number, box in enumerate(ndimage.find_objects(areas), 1):
            rows, cols = np.nonzero(areas[box] == number)
            middle = np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2)   # a cell that is really missed
            missed.append((len(rows) * RES ** 2, name, X0 + (cols[middle] + box[1].start + 0.5) * RES,
                           Y0 + (rows[middle] + box[0].start + 0.5) * RES))
    return {
        "covered": {name: (int((covered & reach)[k].sum()), int(reach[k].sum())) for k, name in enumerate(LAYERS)},
        "total": (int((covered & reach).sum()), int(reach.sum())),
        "with_under_ramp": (int((covered & under).sum()), int(under.sum())),
        "free": {name: int(free[k].sum()) for k, name in enumerate(LAYERS)},
        "unsafe": {name: int(unsafe[k].sum()) for k, name in enumerate(LAYERS)},
        "strict": {name: int((free & ~strictly_good)[k].sum()) for k, name in enumerate(LAYERS)},
        "height_error": error[np.isfinite(error)],
        "missed": sorted(missed, reverse=True),
        "masks": {"covered": covered & reach, "missed": reach & ~covered, "unsafe": unsafe},
    }


def share(part, whole):
    return part / whole if whole else 0.0


def report(result):
    """Print the numbers with PASS or FAIL. Returns True when everything passes."""
    ok = True

    def test(good, text):
        nonlocal ok
        ok &= bool(good)
        print("PASS" if good else "FAIL", text)

    for name, (part, whole) in [*result["covered"].items(), ("total", result["total"])]:
        test(share(part, whole) >= NEED_COVERAGE, f"coverage {name:6s} {100 * share(part, whole):6.2f}%  "
             f"({part * RES ** 2:.1f} of {whole * RES ** 2:.1f} m2, needs {100 * NEED_COVERAGE:.0f}%)")
    part, whole = result["with_under_ramp"]
    print(f"info coverage total with the space under the ramp {100 * share(part, whole):.2f}%  "
          f"({part * RES ** 2:.1f} of {whole * RES ** 2:.1f} m2, not judged)")
    free, unsafe, strict = (sum(result[key].values()) for key in ("free", "unsafe", "strict"))
    if free:
        test(share(unsafe, free) < UNSAFE_LIMIT, f"safety: {100 * share(unsafe, free):.2f}% of the free cells are blocked or without floor "
             f"(limit {100 * UNSAFE_LIMIT}%, one cell forgiven; strict {100 * share(strict, free):.2f}%)")
        for name in LAYERS:
            test(share(result["unsafe"][name], result["free"][name]) < UNSAFE_LIMIT, f"safety {name:6s} {result['free'][name]:7d} free cells, "
                 f"unsafe {100 * share(result['unsafe'][name], result['free'][name]):.2f}%, strict {100 * share(result['strict'][name], result['free'][name]):.2f}%")
    else:
        test(False, "safety: the map has no free cell at all")
    error = result["height_error"]
    if len(error):
        print(f"info height error of free cells: median {100 * np.median(error):.1f} cm, 95% under {100 * np.percentile(error, 95):.1f} cm")
    if result["missed"]:
        print("info biggest missed areas (middle x, y in metres):")
        for area, name, x, y in result["missed"][:MISSED_LISTED]:
            print(f"       {name:6s} x {x:6.2f}  y {y:6.2f}  {area:7.2f} m2")
    print("RESULT:", "PASS" if ok else "FAIL")
    return ok


def draw(truth, result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    colours = {"no floor": "#14171c", "blocked": "#d9dde3", "not reachable": "#5d6673", "covered": "#2f9e5b",
               "missed": "#f0a020", "falsely free": "#e5252a"}
    rgb = np.array([matplotlib.colors.to_rgb(c) for c in colours.values()])
    fig, axes = plt.subplots(1, len(LAYERS), figsize=(21, 11.5))
    masks, extent = result["masks"], (X0, X0 + NX * RES, Y0, Y0 + NY * RES)
    for k, (ax, name) in enumerate(zip(axes, LAYERS)):
        kind = np.select([masks["unsafe"][k], masks["missed"][k], masks["covered"][k], truth["state"][k] == FREE,
                          truth["state"][k] > 0], [5, 4, 3, 2, 1], 0)
        ax.imshow(rgb[kind], origin="lower", extent=extent, interpolation="nearest")
        part, whole = result["covered"][name]
        ax.set_title(f"{name}: {100 * share(part, whole):.1f}% covered")
    fig.legend(handles=[Patch(fc=c, ec="black", label=n) for n, c in colours.items()], loc="lower center", ncol=len(colours))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("map", nargs="?", default=MAP)
    parser.add_argument("--picture", help="also draw covered, missed and falsely free cells to this file")
    args = parser.parse_args(arguments)
    try:
        truth, mapped = load_truth(), load(args.map)
    except BadFile as problem:
        print("FAIL", problem)
        return 2
    if WORLD.stat().st_mtime > TRUTH.stat().st_mtime:
        print("warning: the 3D model is newer than maps/truth.npz, run scripts/truth_map.py again")
    print(f"map {args.map}")
    result = compare(truth, mapped)
    ok = report(result)
    if args.picture:
        draw(truth, result, args.picture)
        print("picture:", args.picture)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
