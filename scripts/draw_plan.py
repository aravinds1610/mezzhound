"""Draw the 2D plan of both floors from config/layout.yaml, and check that the robot can reach every place.
  python3 scripts/draw_plan.py      ->  runs/plan.png, exit code 1 if a check fails"""
import math
import sys
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
L = yaml.safe_load((ROOT / "config/layout.yaml").read_text())
(X0, X1), (Y0, Y1) = L["hall"]["x"], L["hall"]["y"]
DECK, ST, R = L["deck"], L["stairs"], L["racks"]
H = DECK["half"]
DX, DY = (DECK["modules"][0][0] - H, DECK["modules"][0][0] + H), (DECK["modules"][0][1] - H, DECK["modules"][-1][1] + H)
SX, SY = ST["at"]
F1, F2 = [[SY + v for v in ST[f]] for f in ("flight_1", "flight_2")]
WEST = SX - ST["length"]                                           # far end of the landing
RACK = (R["x"] - R["depth"] / 2, R["bays"][0] - 2, R["x"] + R["depth"] / 2, R["bays"][-1] + 2)
COLUMNS = [(DECK["modules"][0][0] + sx * 3.75, y) for sx in (-1, 1) for y in (DY[0] + H - 3.75, DY[0] + H + 3.75, DY[1] - H + 3.75)]
BODY_FRONT, BODY_BACK, BODY_SIDE = 0.35, 0.35, 0.20  # Go2, standing, with some room for the legs
TURN_RADIUS = math.hypot(BODY_FRONT, BODY_SIDE)                    # room needed to turn on the spot

BG, PANEL, INK, MUTED, WALL = "#14171c", "#1d2128", "#d5dae1", "#87909d", "#5d6673"
RAIL, RACK_C, PALLET, BARREL = "#c9973a", "#b5602f", "#8a6a45", "#4f7fae"
BOX = {"box_red": "#e0524d", "box_green": "#57b765", "box_blue": "#5b8def", "box_yellow": "#e3bd45"}


def props(floor):
    for o in L[floor]["props"]:
        w, d = o["size"]
        for x, y in o["at"]:
            yield o["name"], (x - w / 2, y - d / 2, x + w / 2, y + d / 2)


def blocked(floor):
    """What the robot must not touch on a floor. The stairs are entered only from their open (east) end."""
    out = [RACK] + [r for _, r in props(floor)]
    if floor == "ground":
        out += [tuple(L["hall_racks"]), tuple(L["hall_cart"]), (WEST, F1[0], SX, F2[1])]
        out += [(x - 0.2, y - 0.2, x + 0.2, y + 0.2) for x, y in COLUMNS]
    return out


def check():
    ok = True

    def test(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print("PASS" if good else "FAIL", name, detail)

    test("deck fits in the hall", X0 < DX[0] and DX[1] < X1 and Y0 < DY[0] and DY[1] < Y1)
    test("room to turn on the landing", min(ST["landing"], F2[1] - F1[0]) >= 2 * TURN_RADIUS + 0.1,
         f"{ST['landing']} x {F2[1] - F1[0]:.1f} m, the robot needs {2 * TURN_RADIUS:.2f} m")
    test("robot fits the stair width", F1[1] - F1[0] >= 2 * BODY_SIDE + 0.4, f"{F1[1] - F1[0]:.1f} m, the robot is {2 * BODY_SIDE:.2f} m wide")
    res = 0.05
    for floor, start, (a0, a1), (b0, b1) in (("ground", "home", (X0, X1), (Y0, Y1)), ("upper", "stairs_top", DX, DY)):
        xs, ys = np.meshgrid(np.arange(a0 + res / 2, a1, res), np.arange(b0 + res / 2, b1, res))
        dist = np.minimum.reduce([xs - a0, a1 - xs, ys - b0, b1 - ys])  # distance to the walls or railings
        for a, b, c, d in blocked(floor):
            dist = np.minimum(dist, np.hypot(np.maximum(np.maximum(a - xs, xs - c), 0), np.maximum(np.maximum(b - ys, ys - d), 0)))
        cell = lambda p: (int((p[1] - b0) / res), int((p[0] - a0) / res))
        free, places = dist >= TURN_RADIUS + 0.1, L[floor]["places"]    # 10 cm to spare in any direction
        seen, queue = {cell(places[start])}, deque([cell(places[start])])
        while queue:
            j, i = queue.popleft()
            for n in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                if 0 <= n[0] < free.shape[0] and 0 <= n[1] < free.shape[1] and free[n] and n not in seen:
                    seen.add(n)
                    queue.append(n)
        for name, p in places.items():
            test(f"{floor}: the robot can reach and turn at {name}", free[cell(p)] and cell(p) in seen, f"{dist[cell(p)]:.2f} m free around it")
    return ok


def draw():
    plt.rcParams.update({"font.size": 9, "text.color": INK, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(17, 13.6), facecolor=BG)
    for ax, floor, title in zip(axes, ("ground", "upper"), ("Ground floor", f"Upper floor (+{DECK['z']} m)")):
        ax.set(xlim=(X0 - 0.6, X1 + 0.6), ylim=(Y0 - 0.6, Y1 + 0.6), aspect="equal", facecolor=BG)
        ax.set_title(title, color=INK, fontsize=15, loc="left", pad=8)
        ax.set_xticks(range(-10, 10, 5), [f"{v} m" for v in range(-10, 10, 5)])
        ax.set_yticks(range(-10, 16, 5), [f"{v} m" for v in range(-10, 16, 5)])
        ax.tick_params(colors=MUTED, length=0)
        for s in ax.spines.values():
            s.set_visible(False)

        def box(x0, y0, x1, y1, z=2, **kw):
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, zorder=z, **kw))

        def note(x, y, text, **kw):
            ax.text(x, y, text, **{"ha": "center", "va": "center", "color": MUTED, "zorder": 9, **kw})

        ground = floor == "ground"
        box(X0, Y0, X1, Y1, 1, fc=PANEL if ground else BG, ec=WALL, lw=5)
        if ground:
            box(DX[0], DY[0], DX[1], DY[1], 2, fc="none", ec=MUTED, lw=1.2, ls=(0, (5, 4)))
            note(4.4, DY[1] + 0.4, "dashed: edge of the upper floor above")
            for x, y in COLUMNS:
                box(x - 0.2, y - 0.2, x + 0.2, y + 0.2, 6, fc=MUTED, ec=BG, lw=1)
            a, b, c, d = L["hall_racks"]
            box(a, b, c, d, 4, fc=RACK_C, ec=BG, lw=1)
            note((a + c) / 2, (b + d) / 2, "hall racks", rotation=90, color=INK)
            a, b, c, d = L["hall_cart"]
            box(a, b, c, d, 4, fc=PALLET, ec=BG, lw=1)
            note((a + c) / 2, d + 0.35, "cart")
        else:
            box(DX[0], DY[0], DX[1], DY[1], 2, fc=PANEL, ec="none")
            for p, q in (((DX[0], DY[0]), (DX[1], DY[0])), ((DX[1], DY[0]), (DX[1], DY[1])), ((DX[1], DY[1]), (DX[0], DY[1])),
                         ((DX[0], DY[1]), (DX[0], F2[1])), ((DX[0], F2[0]), (DX[0], DY[0]))):
                ax.plot([p[0], q[0]], [p[1], q[1]], color=RAIL, lw=3, zorder=6)
            note(4.9, DY[1] + 0.4, "railing all around, open at the stairs", color=RAIL)
            note(-0.4, -6, "open to the ground floor below")
        # stairs: 10 steps up, landing, 11 steps up; brighter = higher
        n1, n2 = 11, 10
        shade = lambda h: (0.16 + 0.2 * h, 0.17 + 0.212 * h, 0.185 + 0.23 * h)
        for k in range(n1):
            box(SX - 0.4 * (k + 1), F1[0], SX - 0.4 * k, F1[1], 3, fc=shade((k + 1) / 22), ec=BG, lw=0.8)
        for k in range(n2):
            box(SX - 0.4 * (k + 1), F2[0], SX - 0.4 * k, F2[1], 3, fc=shade((22 - k) / 22), ec=BG, lw=0.8)
        box(WEST, F1[0], WEST + ST["landing"], F2[1], 3, fc=shade(0.55), ec="none")
        box(WEST + ST["landing"] - 0.02, F1[1], SX - 0.4 * n2, F2[1], 3, fc=shade(0.55), ec="none")  # it reaches one step further here
        ax.plot([WEST + ST["landing"], WEST, WEST, WEST + ST["landing"] + 0.4], [F1[0], F1[0], F2[1], F2[1]], color=RAIL, lw=3, zorder=6)
        arrow = dict(arrowstyle="-|>", color=INK, lw=1.4)
        ax.annotate("", (WEST + ST["landing"] + 0.2, sum(F1) / 2), (SX - 0.2, sum(F1) / 2), arrowprops=arrow, zorder=8)
        ax.annotate("", (SX - 0.2, sum(F2) / 2), (WEST + ST["landing"] + 0.2, sum(F2) / 2), arrowprops=arrow, zorder=8)
        note(WEST + ST["landing"] / 2, (F1[0] + F2[1]) / 2, f"landing\n+{ST['landing_z']} m", color=INK)
        note((WEST + SX) / 2, F2[1] + 0.35, "stairs up", color=INK)
        # racks, props, boxes, places
        for b in R["bays"]:
            box(RACK[0], b - 2, RACK[2], b + 2, 4, fc=RACK_C, ec=BG, lw=1)
        note(R["x"] + 0.12, R["bays"][1], "loaded racks", rotation=90, color=INK)
        for name, r in props(floor):
            box(*r, 4, fc=BARREL if name == "barrels" else "none" if name == "dock" else PALLET, ec=INK if name == "dock" else BG, lw=1)
        for name in {o["name"] for o in L[floor]["props"]} - {"dock"}:
            rs = [r for n, r in props(floor) if n == name]
            lo, mid = min(r[1] for r in rs), (min(r[0] for r in rs) + max(r[2] for r in rs)) / 2
            note(mid, lo - 0.35 if not (floor == "upper" and name == "barrels") else 2.75, "boxes on pallets" if name == "pallets" and ground else name)
        for name, (x, y) in L[floor]["pick"].items():
            box(x - 0.17, y - 0.17, x + 0.17, y + 0.17, 7, fc=BOX[name], ec=BG, lw=1)
        for name, (x, y, deg) in L[floor]["places"].items():
            a = math.radians(deg)
            c, s = math.cos(a), math.sin(a)
            pts = [(BODY_FRONT, 0), (0.18, BODY_SIDE), (-BODY_BACK, BODY_SIDE), (-BODY_BACK, -BODY_SIDE), (0.18, -BODY_SIDE)]
            ax.fill([x + c * p - s * q for p, q in pts], [y + s * p + c * q for p, q in pts], fc="none", ec="#f0c84b", lw=1.6, zorder=8)
            if abs(s) > 0.5:
                note(x + 0.5, y, name, color="#f0c84b", ha="left")
            else:
                note(x, y - 0.55, name, color="#f0c84b")
    fig.text(0.045, 0.022, "Yellow outline = a place the robot can be sent to, drawn at the robot's real size, pointed end = front.   Small coloured squares = boxes to pick up "
             "(drawn larger).\nStairs: NVIDIA's, 22 steps, each 15 cm high and 40 cm deep.   0, 0 is the middle of NVIDIA's hall.", color=MUTED, fontsize=9.5)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.955, bottom=0.085, wspace=0.08)
    (ROOT / "runs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "runs/plan.png", dpi=95, facecolor=BG)


if __name__ == "__main__":
    good = check()
    draw()
    sys.exit(0 if good else 1)
