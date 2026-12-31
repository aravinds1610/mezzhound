# Go2 with a D1 arm in Isaac Sim

Goal: a typed command makes the robot fetch a box from a shelf. Where it stands and what comes next: `Status.md`.

| File | What it does |
|---|---|
| `config/layout.yaml` | Positions of everything in the building. Edit this, then rebuild |
| `scripts/fetch_assets.py` | Downloads the NVIDIA pieces into `assets/nvidia/` |
| `scripts/draw_plan.py` | Draws the 2D plan of both floors (`runs/plan.png`) and checks the robot has room at every place |
| `scripts/build_robot.py` | Builds `worlds/go2_d1.usd`: NVIDIA's Go2 with the D1 arm fixed on its back, folded |
| `scripts/build_world.py` | Builds `worlds/warehouse.usda`: hall, upper floor, ramp (or stairs), racks, boxes, robot |
| `scripts/render_views.py` | Saves five pictures of the scene to `runs/view_*.png` |
| `run.sh`, `scripts/run_sim.py` | Runs the simulator with the walking policy and the ROS 2 bridge |
| `scripts/go2_policy.py` | The walking policy: what goes in, what comes out, the motor model |
| `scripts/ground_rays.py` | Measures the ground height around the robot, for the policy |
| `scripts/check_ros.py` | Pass/fail test: stand, walk, turn, stop, camera |
| `scripts/climb_test.py` | Pass/fail test: from home up the ramp to the upper floor and back, turning in curves |
| `scripts/arm_test.py` | Pass/fail test: 10 arm poses while the robot stands |
| `scripts/map_live.py`, `launch/map_view.launch.py` | Builds the map of both floors from the lidar while driving, with RViz2 |
| `scripts/check_lidar.py`, `scripts/check_coverage.py` | Pass/fail tests: lidar accuracy; is at least 97% of the floor in the map? |
| `scripts/drive_route.py` | Drives a fixed route of `config/routes.yaml` |
| `launch/nav.launch.py`, `config/nav2.yaml` | Nav2 and its settings. With `rviz:=true` both floors in 3D, with `view:=flat` the flat map in use |
| `scripts/travel.py` | The whole trip to a place on either floor: Nav2, ramp, change of map, Nav2 |
| `scripts/show_3d.py` | The 3D view for RViz2 |
| `scripts/check_routes.py` | Pass/fail test without the simulator: every stop and every route |
| `scripts/go_to.py` | Sends the robot to named places and measures how well it arrives |
| `training/` | Continues the training of the walking policy; results in `Status.md` |
| `scripts/go2_stair_test.py` | Many robots at once on test stairs or turning on the spot, to measure how reliable walking is |
| `scripts/stair_test.py`, `scripts/stair_policy.py` | Old: the same for Spot, which could not climb these stairs |

## Run
    ./run.sh                                             # terminal 1 (--record saves the path and what the policy sees)
    ros2 run teleop_twist_keyboard teleop_twist_keyboard # terminal 2: drive with the keyboard
    /usr/bin/python3 scripts/check_ros.py                # or: run the driving test
    /usr/bin/python3 scripts/climb_test.py               # or: up the ramp and back (--trips 5)
    /usr/bin/python3 scripts/arm_test.py                 # or: move the arm through 10 poses while the robot stands

After editing `config/layout.yaml`:

    /usr/bin/python3 scripts/draw_plan.py
    ~/husky_isaac_terrain/.venv/bin/python scripts/build_world.py

Drive to places by name:

    ./run.sh --headless                                  # terminal 1
    ros2 launch launch/nav.launch.py rviz:=true          # terminal 2 (floor:=upper if it starts upstairs)
    /usr/bin/python3 scripts/go_to.py dock rack_U1 home  # terminal 3: any place on either floor

Watch a recorded drive again, without the simulator (`ros2 bag record` saves one):

    ros2 bag play runs/recordings/ten_trips              # terminal 1
    rviz2 -d config/nav_3d.rviz                          # terminal 2: 3D (config/nav.rviz: the flat maps)

Make a new map:

    ./run.sh --headless --lidar                          # terminal 1
    ros2 launch launch/map_view.launch.py                # terminal 2: Ctrl+C saves the map
    /usr/bin/python3 scripts/drive_route.py short        # terminal 3

## Not working yet
- **Turning on the spot.** With the arm on, the robot sometimes falls after it: 11 of 64 in `go2_stair_test.py`. Turn while walking instead:
  64 of 64 stayed up. `climb_test.py` and `check_ros.py` do that.
- **The staircase** (`stairs: kind: stairs` in `config/layout.yaml`): 5 round trips and 2 falls, both while turning on the landing.
- **Standing still.** After a stop the robot sometimes walks off by itself. Give it the next goal soon, or stop the simulator.

## Limits
- Turning is capped at 0.5 rad/s in `run_sim.py`: with the arm on, the robot can tip over when it turns on the spot at 0.8 or more.
- Turning on the spot always happens at 0.4 rad/s with a slight backward creep, whatever speed is asked: the policy ignores slow
  right turns and swings wide in fast ones.
- Drops, railings and walls around the robot are hidden from the policy (`hide_edges` in `ground_rays.py`): it never saw them in
  training and got stuck or fell on the stairs and the landing. So it does not avoid edges: whoever steers it has to.
- The arm is light-duty: Unitree gives 0.5 kg. Calculated for our model (3.3 Nm shoulder, motor weights estimated): about 0.6 kg with the gripper
  36 cm forward, 0.2 kg stretched out level. Tested in the simulator with the weight fixed in the gripper: 0.3 kg holds in all normal poses, 0.6 kg does not.
  The gripper opens at most 7.8 cm. The arm can also pass through itself and the robot, because collisions between the robot's own parts are off.
- The policy is told the exact ground height around the robot, and `/odom` is the exact position. A real robot has neither.

## Versions
Isaac Sim 6.2.0, ROS 2 Jazzy, Ubuntu 24.04. From other people, see `SOURCE.txt` in each folder:
- Walking policy: [go2-stairs-rl](https://github.com/qianen6/go2-stairs-rl), `assets/policies/go2_stairs`. No licence stated: don't publish the file.
- D1 arm model: [D1Training](https://github.com/Lukasterixx/D1Training), `assets/d1_arm`. No licence stated: don't publish the files.
- Go2 model and warehouse: NVIDIA, `assets/nvidia`.
