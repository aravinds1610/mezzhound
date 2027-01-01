# Mezzhound

A Unitree Go2 robot dog in a two-floor warehouse in Isaac Sim. You type a command such as "bring the blue box from upstairs to the dock", and a vision-language model (Qwen3-VL 4B) decides, step by step, where the robot goes, when it looks and what its arm picks up.

![The robot dog walks up the ramp, takes the blue box from a shelf with its arm, walks down and puts it on a pallet; beside it the front camera, the map and the steps Qwen chose](images/bring_blue_box.webp)
*One whole job, recorded in the simulator: the walks and picking up are 8 times as fast, putting down 5 times. Two orange crates stand in its way; it is not told about them and walks round them. The clock shows the simulator's time, which stands still while Qwen thinks. Top right: the front camera. Bottom right: the map with the route in RViz2. Bottom left: Qwen's steps.*

![Dark warehouse with an upper floor, a ramp with a landing, loaded racks on both floors, and the robot dog in the middle](images/warehouse.jpg)
*The warehouse: racks on both floors, joined by a ramp. The robot stands in the middle with its arm folded.*

**[Plan](quadruped-vlm-brain-project.md)** · **[Status and test results](Status.md)** · **[Open issues](Issues.md)** · **[How the brain works](brain/README.md)**

## How it works

Qwen only chooses the next skill from a fixed list. Tested code checks the choice and carries it out.

```mermaid
flowchart LR
    you([Your command]) --> qwen[Qwen3-VL 4B<br>picks one skill]
    qwen --> check[Check<br>skill and place exist?]
    check --> go[go_to<br>Nav2 and ramp]
    check --> look[look<br>camera picture]
    check --> arm[pick, put_down<br>camera, then arm]
    check --> tell[where_am_i, report,<br>done, give_up]
    go --> sim[(Isaac Sim<br>Go2 robot)]
    look --> sim
    arm --> sim
    sim --> history[History<br>what happened, what it saw]
    tell --> history
    history --> qwen
```

![A rack shelf seen by the robot, with a small blue cube in the middle and brown boxes on the right](images/blue_box.jpg)
*What the robot's camera saw at the end of "find the blue box": the small blue cube on the upper floor.*

**How it picks a box, without an AI model on the arm:** the front camera measures colour and depth, which gives the box's place. The robot walks in until its head is under the shelf, measures by the wall behind the rack where it really stands, reaches out, and feels with the gripper whether it holds the box. If not, it backs up and looks again.

The robot drives on a map that it made with its lidar: both floors and the ramp in one, 98.1% of the reachable floor. What is not on the map, such as a crate or somebody crossing its way, it sees with the front camera: it walks around it, lets it pass, or says that the way is blocked.

![Map of the ground floor, the ramp and the upper floor, and a side view of the heights](maps/layered.png)
*Green: ground floor. Yellow: ramp. Blue: upper floor. Red: blocked.*

## Run it

You need Isaac Sim 6.2, ROS 2 Jazzy with Nav2, and [Ollama with the model](brain/README.md#install-ollama-once). A fresh copy of this repository does not run by itself: see "Files that are not in this repository" below.

    ./run.sh --follow                                      # terminal 1: the simulator, camera behind the robot
    ros2 launch launch/nav.launch.py rviz:=true            # terminal 2: Nav2 and a 3D view of both floors
    .venv/bin/python brain/chat.py                         # terminal 3: the chat page, opens in the browser

The page shows what Qwen gets, sees and decides, and has a Stop button. It needs a [one-time install](brain/README.md#the-chat-page). Without it, in two terminals:

    /usr/bin/python3 brain/watch.py                        # what Qwen gets and answers
    /usr/bin/python3 brain/brain.py "find the blue box"    # your command

To let it pick boxes too, start the simulator with `./run.sh --follow --arm` and the page with `brain/chat.py --arm`. Then try "bring the red box to the dock".

To record a video like the one above, start the simulator with `--video` as well and see `scripts/video.py`.

Without Qwen, straight to places by name:

    /usr/bin/python3 scripts/go_to.py dock rack_U1 home

## What works

Everything was tested in the simulator only. Details are in [Status.md](Status.md).

| Phase | Result |
|---|---|
| Walk between the floors | 15 round trips over the ramp without a fall (old walk) |
| 1 and 2. Map of both floors and the ramp | 98.1% covered |
| 3. Nav2 on each floor | 10 of 10 goals on each |
| 4. Trips between the floors | 10 of 10 |
| 5a. Skills called by a script | 12 of 12 steps |
| 5b. Qwen, one-step commands | 30 of 30 test sentences, 3 of 3 with the robot |
| 5c. Qwen, longer jobs | "Find the blue box" passed. The other 9 planned jobs were not run |
| 6. Proper walk on the ramp | 10 of 10 trips, no limping |
| 7. Pick boxes with the arm | 24 of 24 tries right, with boxes moved or taken away in between. Red, green and blue brought to the dock, blue from upstairs |
| 8. Direct and smooth routes | 22 of 22 goals, 3 to 9 cm off. From the ramp to rack U1 3.1 m instead of 9.1 m |
| 8. Crates in its way, standing or moving | 30 of 30 walks without touching one |
| 7. Same with Qwen | 4 of 4 jobs, such as "bring the blue box from upstairs to the dock" |

## What does not work yet

The full list is in [Issues.md](Issues.md).

| Problem | For now |
|---|---|
| On the ramp the robot can't stand still: it drifts and can fall. On the floors it stands still since 1 Jan | The simulator's time stops while Qwen thinks. A real robot can't do that |
| At the right rack, Qwen pointed to a blue crate instead of the small blue box | Open |
| Qwen needs 20 to 26 s for a picture on the processor | It does not fit on an 8 GB graphics card next to Isaac Sim |
| The arm takes only the small coloured boxes, within about 17 cm of the shelf's edge, with their narrow side to the robot | The D1 arm is short and its gripper opens 7.8 cm |

<details>
<summary>Files that are not in this repository</summary>

- **NVIDIA's robot, warehouse and lidar models** (1.1 GB): `scripts/fetch_assets.py` downloads them into `assets/nvidia/`. The lidar also needs `Isaac/Sensors/Ouster/OS0/` and `meshes/os0`.
- **Walking policies and arm model:** the arm comes without a licence, so it can't be shared here. Both walking policies may be shared (BSD-3-Clause and MIT) but have to be converted. The sources are under "Versions and sources".
- **The robot itself** (`worlds/go2_d1.usd`): `scripts/build_robot.py` builds it from those files.

</details>

<details>
<summary>More commands: keyboard, tests, a new map, recordings</summary>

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

Checks of the brain:

    /usr/bin/python3 brain/run_jobs.py --only find_blue    # one checked job with the robot; without --only: all 10
    /usr/bin/python3 brain/score.py                        # the 30 test sentences, no simulator needed
    /usr/bin/python3 -m pytest tests/test_brain.py         # no simulator, no Ollama

</details>

<details>
<summary>What each file does</summary>

| File | What it does |
|---|---|
| `config/layout.yaml` | Positions of everything in the building. Edit this, then rebuild |
| `scripts/fetch_assets.py` | Downloads the NVIDIA pieces into `assets/nvidia/` |
| `scripts/draw_plan.py` | Draws the 2D plan of both floors (`runs/plan.png`) and checks the robot has room at every place |
| `scripts/build_robot.py` | Builds `worlds/go2_d1.usd`: NVIDIA's Go2 with the D1 arm fixed on its back, folded |
| `scripts/build_world.py` | Builds `worlds/warehouse.usda`: hall, upper floor, ramp (or stairs), racks, boxes, robot |
| `scripts/render_views.py` | Saves five pictures of the scene to `runs/view_*.png` |
| `run.sh`, `scripts/run_sim.py` | Runs the simulator with the walking policy and the ROS 2 bridge |
| `scripts/go2_policy.py` | The two walking policies, one for the floors and one for the ramp: what goes in, what comes out, the motor model |
| `scripts/ground_rays.py` | Measures the ground height around the robot, for the policy |
| `scripts/check_ros.py` | Pass/fail test: stand, walk, turn, stop, camera |
| `scripts/climb_test.py` | Pass/fail test: from home up the ramp to the upper floor and back, turning in curves |
| `scripts/arm_test.py` | Pass/fail test: 10 arm poses while the robot stands |
| `scripts/pick.py` | Picks a coloured box from a shelf and puts one down on a pallet. Uses the three files below |
| `scripts/find_box.py` | Finds the boxes in the colour and depth pictures |
| `scripts/same_wall.py` | Measures by the wall behind the rack how far the robot really walked since its last look |
| `scripts/arm_ik.py` | The arm's joint angles for a place of the hand, clear of the robot's body |
| `scripts/reach_test.py`, `scripts/pick_test.py`, `scripts/bring_test.py` | Pass/fail tests: reach; boxes at random places, moved or taken away; from the rack to the dock |
| `scripts/map_live.py`, `launch/map_view.launch.py` | Builds the map of both floors from the lidar while driving, with RViz2 |
| `scripts/check_lidar.py`, `scripts/check_coverage.py` | Pass/fail tests: lidar accuracy; is at least 97% of the floor in the map? |
| `scripts/drive_route.py` | Drives a fixed route of `config/routes.yaml` |
| `launch/nav.launch.py`, `config/nav2.yaml` | Nav2 and its settings. With `rviz:=true` both floors in 3D, with `view:=flat` the flat map in use |
| `scripts/travel.py` | The whole trip to a place on either floor: Nav2, ramp, change of map, Nav2, and the last steps onto the place |
| `scripts/see_obstacles.py` | Finds what stands in the way in the front camera's depth picture, for Nav2 |
| `scripts/lift_speed.py` | Makes Nav2's slowest commands fast enough for the walking policy |
| `scripts/dodge_test.py` | Pass/fail test: crates that stand, appear or move in the robot's way |
| `scripts/show_3d.py` | The 3D view for RViz2 |
| `scripts/check_routes.py` | Pass/fail test without the simulator: every stop and every route |
| `scripts/go_to.py` | Sends the robot to named places and measures how well it arrives |
| `brain/` | The brain: Qwen chooses, the code checks and carries out. See `brain/README.md` |
| `training/` | Continues the training of the walking policy; results in `Status.md` |
| `scripts/go2_stair_test.py` | Many robots at once on test stairs, a ramp, straight on, in curves or turning on the spot. Compares several walking policies in one run |

</details>

<details>
<summary>Limits of the walking and the arm</summary>

- **Two walking policies take turns.** On the floors one that walks straight and stands still, but can't climb. On the ramp, and up to 0.9 m before it, the older
  one that climbs. `run_sim.py` changes between them by the robot's place. `./run.sh --policy FILE` uses one policy everywhere.
- **Turning on the spot.** On the floors: 32 of 32 robots stayed up. On the ramp don't do it: the ramp's policy falls in about 1 of 5 cases.
- **The staircase** (`stairs: kind: stairs` in `config/layout.yaml`): 5 round trips and 2 falls, both while turning on the landing.
- **Standing still** works on the floors: 0 cm in 30 s. On the ramp the robot may walk off by itself.
- Turning is capped at 0.5 rad/s in `run_sim.py`: with the arm on, the robot can tip over when it turns on the spot at 0.8 or more.
- Near the ramp, turning on the spot always happens at 0.4 rad/s with a slight backward creep, whatever speed is asked: its policy ignores slow
  right turns and swings wide in fast ones.
- The floor's policy doesn't look at the ground at all. Drops, railings and walls are hidden from the ramp's policy (`hide_edges` in `ground_rays.py`): it never saw them in
  training and got stuck or fell on the stairs and the landing. So it does not avoid edges: whoever steers it has to.
- The arm is light-duty: Unitree gives 0.5 kg. Calculated for our model (3.3 Nm shoulder, motor weights estimated): about 0.6 kg with the gripper
  36 cm forward, 0.2 kg stretched out level. Tested in the simulator with the weight fixed in the gripper: 0.3 kg holds in all normal poses, 0.6 kg does not.
  The gripper opens at most 7.8 cm. The arm can also pass through itself and the robot, because collisions between the robot's own parts are off.
- `/odom` is the exact position, which a real robot doesn't have. The two walking policies use only what a real robot can measure too: turning speed, tilt and joints.

</details>

<details>
<summary>Versions and sources</summary>

Isaac Sim 6.2.0, ROS 2 Jazzy, Ubuntu 24.04. From other people, see `SOURCE.txt` in each folder:
- Walking on the floors: [unitree-go2-walk-flat-isaaclab](https://huggingface.co/diasAiMaster/unitree-go2-walk-flat-isaaclab), `assets/policies/go2_flat`. BSD-3-Clause.
- Walking on the ramp: [MoE-CTS](https://github.com/wty-yy/go2_rl_lab), weights from [go2_rl_gym_data](https://huggingface.co/wty-yy/go2_rl_gym_data), `assets/policies/go2_moe`. MIT.
- The old ramp policy, for comparing only: [go2-stairs-rl](https://github.com/qianen6/go2-stairs-rl), `assets/policies/go2_stairs`. No licence stated: don't publish the file.
- D1 arm model: [D1Training](https://github.com/Lukasterixx/D1Training), `assets/d1_arm`. No licence stated: don't publish the files.
- Go2 model and warehouse: NVIDIA, `assets/nvidia`.

</details>
