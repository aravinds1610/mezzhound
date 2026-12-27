#!/bin/bash
# Run training/train_arm.py with the Isaac Sim 6.2 in ~/isaacsim and the packages in training/env62.
cd "$(dirname "$0")"; unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONEXE="$PWD/env62/venv/bin/python"
exec ~/isaacsim/python.sh --no-ros-env train_arm.py "$@"
