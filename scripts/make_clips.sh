#!/bin/bash
# Make short videos from the pictures of ./run.sh --clip NAME:   scripts/make_clips.sh NAME
# up.mp4 and down.mp4: from just before the first step to just after the last one, once each; all.mp4: everything, 4 times as fast.
cd "$(dirname "$0")/../runs/clips/$1" || exit 1
mp4() { ffmpeg -nostdin -loglevel error -y -framerate "$1" -start_number "$2" -i shot_%05d.png -frames:v "$3" -vf "eq=gamma=1.3" -c:v libx264 -crf 23 -pix_fmt yuv420p "$4" && echo "PASS $4: $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$4") s, $(du -h "$4" | cut -f1)"; }
/usr/bin/python3 - > cuts.txt <<'P'
rows = [[float(v) for v in line.split(",")] for line in open("places.csv")]
low, high = 0.6, 3.6                              # height of the robot's body when it stands on the first step, and nearly up
state, last_low, last_high = "ground", 0, 0
for frame, t, x, y, z in rows:
    if z < low:
        if state == "up":
            print("down", last_high - 40, int(frame) + 40 - last_high + 40); break
        last_low = int(frame)
    if z > high:
        if state == "ground":
            print("up", max(0, last_low - 40), int(frame) + 60 - max(0, last_low - 40)); state = "up"
        last_high = int(frame)
P
while read -r name start count; do mp4 20 "$start" "$count" "$name.mp4"; done < cuts.txt
mp4 80 0 999999 all.mp4
