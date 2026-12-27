# Go2 with a D1 arm in Isaac Sim

Goal: a typed command makes the robot fetch a box from a shelf. Full plan: `quadruped-vlm-brain-project.md`.

| File | What it does |
|---|---|
| `config/layout.yaml` | Positions of everything in the building. Edit this, then rebuild |
| `scripts/fetch_assets.py` | Downloads the NVIDIA pieces into `assets/nvidia/` |
| `scripts/draw_plan.py` | Draws the 2D plan of both floors (`runs/plan.png`) and checks the robot has room at every place |
| `scripts/build_robot.py` | Builds `worlds/go2_d1.usd`: NVIDIA's Go2 with the D1 arm fixed on its back, folded |
| `scripts/build_world.py` | Builds `worlds/warehouse.usda`: hall, upper floor, stairs, racks, boxes, robot |
| `scripts/render_views.py` | Saves five pictures of the scene to `runs/view_*.png` |
| `run.sh`, `scripts/run_sim.py` | Runs the simulator with the walking policy and the ROS 2 bridge |
| `scripts/go2_policy.py` | The walking policy: what goes in, what comes out, the motor model |
| `scripts/ground_rays.py` | Measures the ground height around the robot, for the policy |
| `scripts/check_ros.py` | Pass/fail test: stand, walk, turn, stop, camera |
| `scripts/climb_test.py` | Pass/fail test: from home up the stairs to the upper floor and back |
| `scripts/go2_stair_test.py` | Many robots at once on test stairs or turning on the spot, to measure how reliable walking is |
| `scripts/stair_test.py`, `scripts/stair_policy.py` | Old: the same for Spot, which could not climb these stairs |

## Run
    ./run.sh                                             # terminal 1 (--record saves the path and what the policy sees)
    ros2 run teleop_twist_keyboard teleop_twist_keyboard # terminal 2: drive with the keyboard
    /usr/bin/python3 scripts/check_ros.py                # or: run the driving test
    /usr/bin/python3 scripts/climb_test.py               # or: up the stairs and back

After editing `config/layout.yaml`:

    /usr/bin/python3 scripts/draw_plan.py
    ~/husky_isaac_terrain/.venv/bin/python scripts/build_world.py

## Not working yet
- **Several round trips in a row.** `climb_test.py` did two full round trips, then the robot fell on the flat floor at the foot of
  the stairs while turning left on the spot (it also tipped to 47 degrees there on trip 2). Cause unknown: `go2_stair_test.py` with
  the same 8 s turn is 48/48. Recording: `runs/record_foot_fall.jsonl`. Turning on the landing was clean 8/8 in that run.
  `check_ros.py` also failed 2 of 5 checks afterwards (tilt 27.8 degrees, still sliding after the stop) around a left turn near home, so it is not the place.
- **Navigation.** `launch/nav.launch.py`, `scripts/map_node.py`, `scripts/go_to.py`, `config/locations.yaml` and
  `worlds/obstacles.yaml` still describe the old single-aisle scene. Don't launch them in this building.

## Limits
- Turning is capped at 0.5 rad/s in `run_sim.py`: with the arm on, the robot can tip over when it turns on the spot at 0.8 or more.
- Turning on the spot always happens at 0.4 rad/s with a slight backward creep, whatever speed is asked: the policy ignores slow
  right turns and swings wide in fast ones.
- Drops, railings and walls around the robot are hidden from the policy (`hide_edges` in `ground_rays.py`): it never saw them in
  training and got stuck or fell on the stairs and the landing. So it does not avoid edges: whoever steers it has to.
- The policy is told the exact ground height around the robot, and `/odom` is the exact position. A real robot has neither.

## Versions
Isaac Sim 6.2.0, ROS 2 Jazzy, Ubuntu 24.04. From other people, see `SOURCE.txt` in each folder:
- Walking policy: [go2-stairs-rl](https://github.com/qianen6/go2-stairs-rl), `assets/policies/go2_stairs`. No licence stated: don't publish the file.
- D1 arm model: [D1Training](https://github.com/Lukasterixx/D1Training), `assets/d1_arm`. No licence stated: don't publish the files.
- Go2 model and warehouse: NVIDIA, `assets/nvidia`.
