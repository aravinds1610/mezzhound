# Open issues

Things that are wrong, missing or untested, and when to deal with them. Test results are in `Status.md`, the plan in `quadruped-vlm-brain-project.md`.
**How sure:** *seen* = it happened or was checked in the files; *calculated* = worked out, not tried in the simulator; *not measured* = nobody knows yet.

*Last updated: 31 Dec 2026*

## Affects the next phases

| # | Issue | How sure | What to do | Phase |
|---|---|---|---|---|
| 1 | The robot can fall when it turns on the spot, or when it stands after a stop | Seen: 11 of 64 fell | Drive in curves only, radius 0.6 m or more. Nav2's spin recovery off | 3, 4 |
| 29 | The robot limps, and it walks timidly with its front legs turned inward (your observation in the Isaac Sim window; feet 16 cm apart in front, 11 cm behind): front feet lift 1 cm or less, hind feet 5.5 cm and only 11 cm apart, tail sagging under the arm | Measured. It is the policy's habit, not weak motors. That it makes turns less stable is likely, not proven | Left as it is for now (decided 31 Dec): drive in curves. Possible fix later: train a policy for this robot, with its arm, on flat ground and ramps | later |
| 2 | The walking policy doesn't see walls, edges or columns | Seen | The map must mark every edge and railing; the coverage check also tests for floor that is wrongly marked free | 1, 2 |
| 5 | Stopping `run.sh` by its process number leaves the simulator itself running. Two simulators then send on the same ROS topics and mix up every test | Seen on 30 Dec | Stop the whole process group, and check that nothing is left before starting again. Better: let `run.sh` do this itself | 1 |
| 19 | The robot walks slower than told: 1.29 to 1.62 m where 2.0 m was asked, start-up included | Seen in 3 runs of `check_ros.py`, cause not known | Nav2 must steer by the real position, not by the asked speed, and must allow enough time | 3 |
| 20 | Told to stand, the robot sometimes walks off by itself: about 8 m in a minute, blind to walls and edges. In the test hall about 1 in 3 robots lost their place or fell within 30 s after a curve | Seen four times in the warehouse (31 Dec: it drifted 7 m from `home` in 4 minutes, and fell at `rack_G1` during a 22 s wait) and on 32 robots. It is the walking policy. Two fixes failed: holding the legs still (it falls: 5 of 32 stayed up instead of 26), steering it back to its spot (24 of 32 instead of 22) | **Only avoided, not solved:** the brain stops the simulator's time while Qwen thinks (`/pause`). A real robot can't do that. It needs a policy that stands still, or the robot's own standing mode | 4, 5, arm |
| 24 | Where the lidar has seen little, the map can be wrong at edges. With only 1 point in 6 kept, 82 cells beyond the upper floor's railing and 32 on the ramp came out free; with all points, none | Seen on the recorded drive | Never use a map that `scripts/check_coverage.py` has not passed. Don't thin the lidar data | 2, 3 |
| 27 | The rule for lidar timing was measured on this simulator version, at one render rate | Seen on 2 recordings and confirmed live | After changing Isaac Sim or the render rate, run `scripts/check_lidar.py` and the coverage check again | all |
| 25 | While the robot is still at the top of the ramp, the upper floor is measured 7 cm too low; it corrects itself once the robot is on it | Seen on the recording | Don't save the map while the robot is on the ramp | 1, 2 |

## Brain

| # | Issue | How sure | What to do | Phase |
|---|---|---|---|---|
| 7 | Qwen needs 20 to 36 s for an answer with a picture. Without one: 2 to 4 s | Seen, with the simulator running, on the processor. All of Qwen on the graphics card takes 2 s, but needs 4.6 GB (peak 5.8) next to Isaac Sim's 2.9 GB and the desktop's 1.7 GB: too much for 8 GB | Time stands still meanwhile, so it only costs waiting | later |
| 23 | The check of the multi-step jobs can't tell "I see the blue box" from "I see no blue box" | Seen. The runner is written (`brain/run_jobs.py`) | Read the log of every passed job | 5c |
| 30 | Qwen sometimes takes a picture that the command doesn't need ("go to rack G1"). The rule against it helped at `rack_U2`, not at `rack_G1` | Seen | Costs about 20 s each time, nothing else | later |
| 32 | Asked to look and decide in one answer, Qwen missed the blue box right in front of it. Now it lists what it sees first and decides from that text: "find the blue box" passes (1 run) | Seen. But it reported the box "on the left side", where a blue crate stands; the box is in the middle | Give the boxes clearer names or shapes, or let the check compare the position | 5c |
| 33 | Phase 5c was counted as done after 1 of its 10 jobs. Not tried: the blocked path, refusing to carry something, and 7 others | Not measured | `python3 brain/run_jobs.py --need 8` when wanted, about 20 to 40 minutes (estimate) | later |
| 34 | Right after a pause, `where_am_i` adds "the simulator is stopped" to its answer. The position itself is right | Seen once | Wait for a new `/odom` after the pause | later |
| 35 | After a Stop on the ramp the robot can't go on by itself: `go_to` refuses to start there | From the code (`scripts/travel.py`), not tried | Finish the ramp to the nearer end first; until then drive it off with the keyboard | later |
| 31 | "Go to the third floor" sends the robot to the top of the ramp instead of refusing. "Return to where you started" makes it ask where it is | Seen: 10 of 12 extra sentences. The first one came with the picture rule (11 of 12 before) | Tell the brain where the job started; refuse unknown floors in the code | later |
| 8 | The coloured boxes look small from the rack stops (about 18 of 640 pixels), and a large blue crate stands next to the blue box at `rack_U1` | Seen in real pictures. Qwen named the red and the blue box correctly in one try each | Read what Qwen says in the 5c logs | 5c |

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

## Solved

| Issue | Solution | Date |
|---|---|---|
| 26: on the upper floor the robot swung up to 74 cm beside its route | Nav2's map lies at height 0. Seen from the tilted body 3.3 m above it, the route seemed shifted. Nav2 now uses `base_footprint`: the same place, upright and at height 0 | 31 Dec |
| The robot scraped the railing on the landing | A half circle instead of two corners. `climb_test.py` and `drive_route.py` still drive the two corners | 31 Dec |
| It stopped 80 cm short when its route passed close to the goal before turning around | Nav2 has to have place and direction right at the same moment | 31 Dec |
| A brain test sent the real robot to `dock` during a test drive | `tests/test_brain.py` always uses its own ROS network (domain 44) | 31 Dec |
| 3: seven stops were too close to what they face, and the two at the ramp as well | Moved back, `stairs_top` now faces the ramp. `scripts/check_routes.py` tests every stop, also for a robot standing 25 cm too far | 31 Dec |
| 4: the Nav2 files described the old Spot scene | Rewritten for this building; three old files deleted | 31 Dec |
| The robot overshot its stops by up to 61 cm | Every route ends with 1.2 m straight, and the stop command comes one braking distance (0.4 m) early | 31 Dec |
| The robot swung 30 degrees to both sides of its route | It answers a turn command late: the controller now aims 1.0 m ahead instead of 0.6 m | 31 Dec |
| 6: Ollama was not installed | Version 0.40.26 with `qwen3-vl:4b-instruct` | 30 Dec |
| 21: would Qwen stay off the graphics card? | Yes: `ollama ps` says 100% CPU, and it takes no graphics memory | 30 Dec |
| 22: does the answer format work? | Yes: every one of 42 sentences got a usable answer | 30 Dec |
| Qwen went to the ramp first when told to go upstairs, and to `rack_G1` when told `rack G7` | The instructions now say that `go_to` takes the ramp by itself, and that made-up names must not be swapped | 30 Dec |
| 14: `Status.md` pointed to the deleted `training/env62` and `training/runs` | Corrected, and rewritten in tables | 30 Dec |
| 15: `README.md` didn't mention the extra download for the lidar | It does now | 31 Dec |
| 16: `robot-brain-mac-setup.md` downloaded the thinking version of Qwen | Now `qwen3-vl:8b-instruct` | 30 Dec |
| 17: `scripts/check_ros.py` turned on the spot and could make the robot fall | Turns in a curve; no fall in 3 runs. It still fails sometimes because of 19 and 20 | 30 Dec |
| Lidar points were smeared by about 20 cm while turning | Every point has its own time; `scripts/cloud.py` works out where the robot was. The first rule (one position per 50 ms) was wrong, see the next line | 30 Dec |
| Floor far from the robot showed up as thousands of small obstacles (7,275 cells) | Each 100 ms lidar turn is drawn in three pieces, seen from the robot's position at 0, 10 and 60 ms. Measured on two recordings. Now 0 such cells on the ground floor of the recorded drive. Two earlier explanations (distance, one fixed delay) were wrong | 31 Dec |
| Floor under the upper rack and between the ramp's flights was marked free | Floor that the robot can't get to from where it walked no longer counts as free | 31 Dec |
| The ramp's handrail was partly taken for floor | The rule that drops rails now looks 3 cells sideways instead of 1 | 31 Dec |
| Lidar points were 3.5 cm too low | The real mounting height is read from the model | 30 Dec |
| A third of the lidar clouds got lost | Receive `/points` with "reliable" delivery, not "best effort" | 30 Dec |
| The arm floated 2.8 cm above the back | It stands on the back now, and `scripts/build_robot.py` checks it | 27 Dec |
