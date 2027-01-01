"""Pass/fail: fetch boxes from the rack and put them on the pallet at the dock, with Nav2 in between.
  ./run.sh --headless --arm --test     and  ros2 launch launch/nav.launch.py     then:  /usr/bin/python3 scripts/bring_test.py red green
Only the last line of each box uses the truth, to score."""
import json
import sys
import time
from pathlib import Path

import yaml
from std_msgs.msg import String

import pick
from travel import Travel

ROOT = Path(__file__).resolve().parent.parent
RACK = {"red": "rack_G1", "green": "rack_G2", "blue": "rack_U1", "yellow": "rack_U2"}
put_down = yaml.safe_load((ROOT / "config/layout.yaml").read_text())["ground"]["put_down"]["dock"]
picker, travel, truth, bad = pick.Picker(), Travel(), {}, 0
picker.node.create_subscription(String, "/truth/boxes", lambda m: truth.update(json.loads(m.data)), 5)
colours = sys.argv[1:] or ["red"]
for colour in colours:
    began, step = time.time(), "drive to the rack"
    try:
        trip = travel.go(RACK[colour])
        if not trip.success:
            raise pick.Failed(trip.text)
        step = "pick"
        print("  ", picker.pick(colour), flush=True)
        step = "drive to the dock"
        trip = travel.go("dock")
        print("  ", trip.text, flush=True)
        if not trip.success:
            raise pick.Failed(trip.text)
        step = "put down"
        print("  ", picker.place(put_down[:2], put_down[2], put_down[3]), flush=True)
        picker.wait(1.5)
        travel.go("dock")
        picker.wait(0.3)
        text = "says it is done"
    except pick.Failed as reason:
        text = f"failed at {step!r}: {reason}"
    x, y, z = truth.get("box_" + colour, [0, 0, 0])[:3]
    good = -5.61 < x < -4.39 and -9.5 < y < -8.5 and 0.19 < z < 0.23                 # flat on it, not on another box
    bad += not good
    print(f"{'PASS' if good else 'FAIL'} {colour}: {text}; the box is at {x:.2f} {y:.2f} {z:.2f}, {'on' if good else 'not on'} the pallet; {time.time() - began:.0f} s", flush=True)
print(f"RESULT: {'PASS' if not bad else 'FAIL'}, {len(colours) - bad} of {len(colours)} boxes brought to the dock")
sys.exit(bool(bad))
