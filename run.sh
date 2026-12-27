#!/bin/bash
# Start the simulator: ./run.sh (window) or ./run.sh --headless
source /opt/ros/jazzy/setup.bash
cd "$(dirname "$0")" && exec ~/isaacsim/python.sh scripts/run_sim.py "$@"
