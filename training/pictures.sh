#!/bin/bash
# Photograph the robots with the policy as it was at the given updates:  training/pictures.sh arm_v1 1100 1150 1199
# Uses the graphics card, so it refuses to start while a training is running.
cd "$(dirname "$0")"; run=$1; shift
pgrep -f "run_long.py" >/dev/null && { echo "FAIL: a training is running"; exit 1; }
for n in "$@"; do
    out=runs/${run}_picture_$n; rm -rf "$out"
    ./train.sh --picture --resume "runs/$run/model_$n.pt" --num-envs 512 --output "$out" >"$out.log" 2>&1
    grep -q "PASS picture" "$out.log" && echo "PASS $out/picture.png" || { echo "FAIL, see $out.log"; exit 1; }
done
