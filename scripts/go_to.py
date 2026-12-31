"""Send the robot to named places on either floor, one after another, and measure how well it got there:
  /usr/bin/python3 scripts/go_to.py dock rack_U1 home        (the simulator and launch/nav.launch.py must be running)
  /usr/bin/python3 scripts/go_to.py --need 9 dock rack_G1 ...        PASS when at least 9 places are reached
Reached = within 0.25 m and 20 degrees, measured from /odom after it stands still. A fall or a touch fails everything."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from outline import Clearance  # noqa: E402
from places import PLACES  # noqa: E402
from travel import Travel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("places", nargs="+", choices=[p for f in PLACES.values() for p in f], metavar="PLACE")
ap.add_argument("--need", type=int, help="how many must be reached (default: all)")
ap.add_argument("--out", default="go_to", help="the drives are saved in runs/OUT.json")
args = ap.parse_args()
rooms, travel, reached, bad, log = {f: Clearance(f) for f in ("ground", "ramp", "upper")}, Travel(), 0, "", []


def beside(points, line):
    """How far each point is from a line made of short pieces."""
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.clip(((points[:, None] - a) * d).sum(2) / np.maximum((d**2).sum(1), 1e-9), 0, 1)
    return np.hypot(*np.moveaxis(points[:, None] - a - t[..., None] * d, 2, 0)).min(1)


for number, name in enumerate(args.places, 1):
    trip = travel.go(name)
    way = {f: np.array([(x, y, a) for g, x, y, a in trip.trail if g == f]).reshape(-1, 3) for f in rooms}
    room = {f: float(rooms[f](*w.T).min()) for f, w in way.items() if len(w)}
    # on a floor every point belongs to one of Nav2's routes of this trip
    drives = [w for f, w in way.items() if f != "ramp" and len(w)]
    side = float(np.median(np.concatenate([np.min([beside(w[:, :2], r) for r in trip.routes], axis=0) for w in drives]))) if drives and trip.routes else np.nan
    reached += trip.success
    if trip.text == "the robot fell" or min(room.values(), default=1) <= 0:
        bad = trip.text if trip.text == "the robot fell" else f"it touched something on the way to {name}"
    log.append(dict(place=name, good=bool(trip.success), text=trip.text, seconds=round(trip.seconds, 1), off=round(trip.off, 3), degrees=round(trip.degrees, 1),
                    room=room, trail=[[f, round(x, 3), round(y, 3), round(a, 3)] for f, x, y, a in trip.trail[::5]], routes=[r.round(3).tolist() for r in trip.routes]))
    print(f"{'PASS' if trip.success else 'FAIL'} {number:2d} {name:13s} {trip.text}; {trip.seconds:3.0f} s, off by {trip.off * 100:3.0f} cm and {trip.degrees:3.0f} deg; "
          f"usually {side * 100:.0f} cm beside the route; closest to anything solid: {', '.join(f'{f} {v * 100:.0f} cm' for f, v in room.items())}", flush=True)
    if bad:
        break
(ROOT / "runs").mkdir(exist_ok=True)
(ROOT / f"runs/{args.out}.json").write_text(json.dumps(log))
need = args.need or len(args.places)
good = reached >= need and not bad
print(f"RESULT: {'PASS' if good else 'FAIL'}, {reached} of {len(args.places)} places reached, {need} needed" + (f"; {bad}" if bad else ""))
sys.exit(0 if good else 1)
