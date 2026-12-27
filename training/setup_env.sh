#!/bin/bash
# Make the training environment in training/env62: Isaac Lab 3.0.0 (made for Isaac Sim 6.2) and its Python packages.
# Uses the Isaac Sim 6.2 in ~/isaacsim but changes nothing in it (Isaac Lab's own installer would). Delete the folder to undo it.
set -eo pipefail
unset PYTHONPATH LD_LIBRARY_PATH
E="$(cd "$(dirname "$0")" && pwd)/env62"; mkdir -p "$E"; cd "$E"
export UV_CACHE_DIR="$E/cache" UV_PYTHON_INSTALL_DIR="$E/python" UV_HTTP_TIMEOUT=600
step() { echo "[setup] $(date +%T) $*"; }
step "source code"
[ -d IsaacLab/.git ] || git clone -q --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git IsaacLab
[ -d go2-stairs-rl/.git ] || git clone -q https://github.com/qianen6/go2-stairs-rl.git go2-stairs-rl
git -C go2-stairs-rl checkout -q ba8d5fd
step "uv and Python 3.12"
[ -x tools/bin/uv ] || { /usr/bin/python3 -m venv tools; tools/bin/pip -q install uv; }
[ -x venv/bin/python ] || tools/bin/uv venv -q --python 3.12 venv
pip() { tools/bin/uv pip install --python venv/bin/python "$@"; }
step "torch"
pip "setuptools>=77,<82" wheel
pip torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
step "Isaac Lab's other packages"
# from its pyproject.toml, without what Isaac Sim brings along (USD, omniverseclient) and what training doesn't use
/usr/bin/python3 - > requirements.txt <<'P'
import re, tomllib
skip = ("isaaclab", "torch", "usd-exchange", "omniverseclient", "open3d", "coacd", "alphashape", "imgui", "transformers", "hf-xet", "pin", "daqp", "botocore")
for d in tomllib.load(open("IsaacLab/pyproject.toml", "rb"))["project"]["dependencies"]:
    if not re.split(r"[\[<>=~ ;]", d)[0].startswith(skip):
        print(d)
P
pip -r requirements.txt
pip --no-deps --no-build-isolation $(for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_newton isaaclab_ov isaaclab_physx isaaclab_ppisp isaaclab_rl isaaclab_tasks isaaclab_visualizers; do printf -- "-e IsaacLab/source/%s " $p; done)
step "check"
venv/bin/python -c "import torch, warp, rsl_rl, importlib.metadata as m; print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0), '| warp', warp.__version__, '| rsl-rl', m.version('rsl-rl-lib'))"
step "DONE"
