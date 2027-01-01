"""Pass/fail: picks boxes that lie somewhere else every time.
  ./run.sh --headless --arm --test --start 5.5 4.4 0     then:  /usr/bin/python3 scripts/pick_test.py [--tries 10] [--seed 1] [--need 8] [--tricks]
Before every try the four boxes are put at random places and angles on the shelf. With --tricks every third time the wanted box is moved by 10 to 15 cm,
or taken away, after the robot has looked for the first time: it has to get the moved one, and to say that the other one is gone. This script knows the truth and only scores; scripts/pick.py never sees it."""
import argparse
import json
import math
import sys
import time

import numpy as np
from std_msgs.msg import String

import find_box
import pick

ap = argparse.ArgumentParser()
ap.add_argument("--tries", type=int, default=10)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--need", type=int)
ap.add_argument("--tricks", action="store_true")
ap.add_argument("--drift", type=float, default=0.02, help="error of the robot's own position, as a share of the way walked")
ap.add_argument("--start", type=float, nargs=3, default=[5.5, 4.4, 0], help="where the robot stands to look: x, y, degrees")
ap.add_argument("--shelf", type=float, nargs=3, default=[7.19, 4.4, 0.69], help="front edge x, middle y, height to drop the boxes from")
args = ap.parse_args()
COLOURS, rng = ["red", "green", "blue", "yellow"], np.random.default_rng(args.seed)
said, truth, hand, pending = [], {}, {}, {}


def say(text):
    said.append(text)
    print("   ", text, flush=True)
    if pending and text.startswith(pending["colour"] + " box at"):           # it has looked: now somebody touches the box, once
        put.publish(String(data=json.dumps({"box_" + pending["colour"]: pending["to"]})))
        pending.clear()


picker = pick.Picker(say=say, drift=args.drift)
picker.rng = np.random.default_rng(args.seed)
put = picker.node.create_publisher(String, "/test/boxes", 5)
picker.node.create_subscription(String, "/truth/boxes", lambda m: truth.update(json.loads(m.data)), 5)
picker.node.create_subscription(String, "/truth/hand", lambda m: hand.update(at=np.array(json.loads(m.data))), 5)
picker.ready()
good, results = 0, []
for k in range(args.tries):
    began = time.time()
    try:
        picker.walk_to(args.start[0], args.start[1], math.radians(args.start[2]), near=0.08, seconds=40)
        picker.move(pick.READY, pick.OPEN)
        edge, middle, height = args.shelf
        slots = rng.permutation([-0.33, -0.11, 0.11, 0.33])
        places = {c: [edge + rng.uniform(0.06, 0.17), middle + slots[i] + rng.uniform(-0.03, 0.03), height, 90 + rng.uniform(-20, 20)] for i, c in enumerate(COLOURS)}
        put.publish(String(data=json.dumps({"box_" + c: p for c, p in places.items()})))
        picker.wait(1.5)
        colour, trick = COLOURS[int(rng.integers(4))], None
        if args.tricks and k % 3 == 2:
            trick = "taken away" if k % 2 else "moved"
            x, y, z, a = places[colour]
            pending.update(colour=colour, to=None if trick == "taken away" else [x, y + math.copysign(rng.uniform(0.10, 0.15), -slots[COLOURS.index(colour)]), z, a])
        print(f"try {k + 1}: {colour} box" + (f", will be {trick}" if trick else ""), flush=True)
        try:
            claims, text = True, picker.pick(colour)
        except pick.Failed as reason:
            claims, text = False, str(reason)
        pending.clear()
        picker.wait(0.5)
        box = np.array(truth["box_" + colour][:3])
        grip = hand["at"][:3] + pick.matrix(*hand["at"][3:]) @ [0, 0, pick.arm_ik.GRIP]
        really = bool(np.linalg.norm(box + [0, 0, 0.04] - grip) < 0.08 and picker.at[0] < args.shelf[0] - 0.4)        # between the fingers, away from the shelf
        ok = claims == really and (really or trick == "taken away")
        fallen = [c for c in COLOURS if c != colour and truth["box_" + c][2] % 3.3 < 0.5]
    except pick.Failed as reason:
        claims, really, ok, text, fallen, trick, colour = False, False, False, f"outside the pick: {reason}", [], None, "?"
    good += ok
    results.append(dict(colour=colour, trick=trick, ok=ok, claims=claims, really=really, text=text, knocked_down=fallen))
    print(f"{'PASS' if ok else 'FAIL'} {k + 1}: says {text!r}; really in the gripper: {really}"
          + (f"; knocked down: {', '.join(fallen)}" if fallen else "") + f"; {time.time() - began:.0f} s", flush=True)
    if "fell" in text and "robot" in text:
        break
    try:
        picker.move(pick.READY, pick.OPEN)
    except pick.Failed:
        break
need = args.need or args.tries
lies = sum(r["claims"] and not r["really"] for r in results)
print(f"RESULT: {'PASS' if good >= need and not lies else 'FAIL'}, {good} of {args.tries} right, {need} needed; said it had a box but had none: {lies}")
sys.exit(0 if good >= need and not lies else 1)
