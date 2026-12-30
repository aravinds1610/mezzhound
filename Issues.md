# Open issues

Things that are wrong, missing or untested, and when to deal with them. Test results are in `Status.md`, the plan in `quadruped-vlm-brain-project.md`.
**How sure:** *seen* = it happened or was checked in the files; *calculated* = worked out, not tried in the simulator; *not measured* = nobody knows yet.

*Last updated: 31 Dec 2026*

## Affects the next phases

| # | Issue | How sure | What to do | Phase |
|---|---|---|---|---|
| 1 | The robot can fall when it turns on the spot, or when it stands after a stop | Seen: 11 of 64 fell | Drive in curves only, radius 0.6 m or more. Nav2's spin recovery off | 3, 4 |
| 2 | The walking policy doesn't see walls, edges or columns | Seen | The map must mark every edge and railing; the coverage check also tests for floor that is wrongly marked free | 1, 2 |
| 3 | At the rack stops the robot faces the rack with 0.96 m of space. Curving away forwards needs about 0.87 m | Calculated | Try it early in phase 3. If it is too tight, turn the stops side-on in `config/layout.yaml` (this also helps the arm, see 9) | 3 |
| 4 | The Nav2 files still describe the old one-aisle scene with Spot: `config/nav2.yaml`, `launch/nav.launch.py`, `config/locations.yaml`, `scripts/map_node.py`, `scripts/go_to.py`, `worlds/obstacles.yaml` | Seen | Don't launch them. Replace them in phase 3 | 3 |
| 5 | Stopping `run.sh` by its process number leaves the simulator itself running. Two simulators then send on the same ROS topics and mix up every test | Seen on 30 Dec | Stop the whole process group, and check that nothing is left before starting again. Better: let `run.sh` do this itself | 1 |
| 19 | The robot walks slower than told: 1.29 to 1.62 m where 2.0 m was asked, start-up included | Seen in 3 runs of `check_ros.py`, cause not known | Nav2 must steer by the real position, not by the asked speed, and must allow enough time | 3 |
| 20 | After a stop the robot sometimes keeps shuffling: 5.8 cm in one second, in 1 of 3 runs | Seen, cause not known | Allow for it in the arrival check (0.25 m is planned). Look at it again before picking | 3, arm |
| 24 | Where the lidar has seen little, the map can be wrong at edges. With only 1 point in 6 kept, 82 cells beyond the upper floor's railing and 32 on the ramp came out free; with all points, none | Seen on the recorded drive | Never use a map that `scripts/check_coverage.py` has not passed. Don't thin the lidar data | 2, 3 |
| 26 | On the way the robot was up to 80 cm beside the line it should follow | Seen in the live drive, on a route with 2.5 m of room | Too much for narrow places. Nav2 needs its own accuracy test before it goes near racks and railings | 3 |
| 27 | The rule for lidar timing was measured on this simulator version, at one render rate | Seen on 2 recordings and confirmed live | After changing Isaac Sim or the render rate, run `scripts/check_lidar.py` and the coverage check again | all |
| 25 | While the robot is still at the top of the ramp, the upper floor is measured 7 cm too low; it corrects itself once the robot is on it | Seen on the recording | Don't save the map while the robot is on the ramp | 1, 2 |

## Brain

| # | Issue | How sure | What to do | Phase |
|---|---|---|---|---|
| 7 | Qwen's answer time was measured without the simulator and without pictures: 2 to 3.5 s | Partly measured | Measure again with the simulator running and with a picture | 5b |
| 23 | Nothing runs the 10 multi-step jobs automatically yet, and the check can't tell "I see the blue box" from "I see no blue box" | Seen | Write the runner in phase 5c, and read the log of every passed job | 5c |
| 8 | A box on the lower shelf is only just inside the front camera's view from the rack stops | Calculated | Take a real picture at `rack_U1` and look at it | 5c |

## Arm (later)

| # | Issue | How sure | What to do |
|---|---|---|---|
| 9 | Facing the rack, the arm is too short: 0.66 m needed, 0.62 m possible. Side-on it needs 0.49 m | Calculated, without collisions or load | Test the reach in the simulator before planning any picking |
| 10 | The arm can't reach a box lying on the floor. Whether it reaches the top of the dock's pallet is not known | Calculated | Same test |

## Simpler than a real robot

| # | Issue | What to do |
|---|---|---|
| 11 | The robot's position comes straight from the simulator. This is mapping, not SLAM, and there is no motion sensor (IMU) topic | Fine for now. A real robot needs 3D SLAM |
| 12 | The lidar has no weight in the model | Add it before trusting falls and stability with the lidar on |
| 13 | The space under the ramp is closed to the robot by decision and is left out of the 97% | The coverage check reports both figures |

## Housekeeping

| # | Issue | What to do |
|---|---|---|
| 28 | `tests/test_layered_map.py` needs recordings in `runs/`, which is not on GitHub: it can't run on a fresh copy | Decide whether to publish the small one (`map_short.npz`, 6 MB) or record again after cloning |
| 15 | `README.md` doesn't mention the lidar: `./run.sh --lidar`, `scripts/check_lidar.py`, `scripts/cloud.py`, and the extra download (`Isaac/Sensors/Ouster/OS0/` and `meshes/os0`) | Phase 1 is done: add it now, with `launch/map_view.launch.py`, `scripts/drive_route.py` and `scripts/check_coverage.py` |

## Solved

| Issue | Solution | Date |
|---|---|---|
| 6: Ollama was not installed | Version 0.40.26 with `qwen3-vl:4b-instruct` | 30 Dec |
| 21: would Qwen stay off the graphics card? | Yes: `ollama ps` says 100% CPU, and it takes no graphics memory | 30 Dec |
| 22: does the answer format work? | Yes: every one of 42 sentences got a usable answer | 30 Dec |
| Qwen went to the ramp first when told to go upstairs, and to `rack_G1` when told `rack G7` | The instructions now say that `go_to` takes the ramp by itself, and that made-up names must not be swapped | 30 Dec |
| 14: `Status.md` pointed to the deleted `training/env62` and `training/runs` | Corrected, and rewritten in tables | 30 Dec |
| 16: `robot-brain-mac-setup.md` downloaded the thinking version of Qwen | Now `qwen3-vl:8b-instruct` | 30 Dec |
| 17: `scripts/check_ros.py` turned on the spot and could make the robot fall | Turns in a curve; no fall in 3 runs. It still fails sometimes because of 19 and 20 | 30 Dec |
| Lidar points were smeared by about 20 cm while turning | Every point has its own time; `scripts/cloud.py` works out where the robot was. The first rule (one position per 50 ms) was wrong, see the next line | 30 Dec |
| Floor far from the robot showed up as thousands of small obstacles (7,275 cells) | Each 100 ms lidar turn is drawn in three pieces, seen from the robot's position at 0, 10 and 60 ms. Measured on two recordings. Now 0 such cells on the ground floor of the recorded drive. Two earlier explanations (distance, one fixed delay) were wrong | 31 Dec |
| Floor under the upper rack and between the ramp's flights was marked free | Floor that the robot can't get to from where it walked no longer counts as free | 31 Dec |
| The ramp's handrail was partly taken for floor | The rule that drops rails now looks 3 cells sideways instead of 1 | 31 Dec |
| Lidar points were 3.5 cm too low | The real mounting height is read from the model | 30 Dec |
| A third of the lidar clouds got lost | Receive `/points` with "reliable" delivery, not "best effort" | 30 Dec |
| The arm floated 2.8 cm above the back | It stands on the back now, and `scripts/build_robot.py` checks it | 27 Dec |
