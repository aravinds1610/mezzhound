#!/bin/bash
# Does training run on this laptop, how much video memory does it take, and how long is one update?
#   training/trial.sh [robots ...]      default: 1024 2048 4096, 10 updates each
cd "$(dirname "$0")"; mkdir -p runs; [ $# -gt 0 ] || set -- 1024 2048 4096
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }
for robots in "$@"; do
    out=runs/trial_$robots; rm -rf "$out"; log=$out.log; before=$(used); peak=0
    ./train.sh --output "$out" --updates "${UPDATES:-10}" --num-envs "$robots" > "$log" 2>&1 & pid=$!
    while kill -0 $pid 2>/dev/null; do m=$(used); [ "$m" -gt "$peak" ] && peak=$m; sleep 1; done
    wait $pid; code=$?
    /usr/bin/python3 - "$robots" "$code" "$before" "$peak" "$log" <<'P'
import re, sys
robots, code, before, peak, log = sys.argv[1:]
text = open(log, errors="replace").read()
times = [float(x) for x in re.findall(r"Iteration time:\s*([\d.]+)\s*s", text)]
good = code == "0" and "[train] DONE" in text and "[train] loaded" in text and times
later = times[2:] or times                                         # the first updates include warming up
print("PASS" if good else "FAIL", f"{robots} robots: {len(times)} updates, video memory peak {int(peak)/1024:.1f} GB of the whole card ({int(before)/1024:.1f} GB before)",
      f"{sum(later)/len(later):.1f} s per update" if later else "", "" if good else f"exit {code}, see {log}")
P
done
