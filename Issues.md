# Open issues

Things that are wrong, missing or untested, and when to deal with them. Test results are in `Status.md`, the plan in `quadruped-vlm-brain-project.md`.
**How sure:** *seen* = it happened or was checked in the files; *calculated* = worked out, not tried in the simulator; *not measured* = nobody knows yet.

*Last updated: 1 Jan 2027*

## Affects the next phases

| # | Issue | How sure | What to do | Phase |
|---|---|---|---|---|
| 1 | On the ramp the robot can fall when it turns on the spot, or when it stands after a stop | Seen with the ramp's policy: 7 of 32 fell. On the floors solved on 1 Jan: 0 of 32 | On the ramp drive in curves only and don't stop for long. Not measured yet with the new ramp policy (1 Jan) | 4 |
| 2 | The walking policy doesn't see walls, edges or columns | Seen | The map must mark every edge and railing; the coverage check also tests for floor that is wrongly marked free | 1, 2 |
| 20 | Told to stand on the ramp, the robot sometimes walks off by itself | Seen with the old ramp policy; not measured yet with the new one. On the floors solved on 1 Jan: 0 cm in 30 s, on both floors | The brain still stops the simulator's time while Qwen thinks. On the floors that may no longer be needed (`--no-pause`): not tried yet | 5, arm |
| 24 | Where the lidar has seen little, the map can be wrong at edges. With only 1 point in 6 kept, 82 cells beyond the upper floor's railing and 32 on the ramp came out free; with all points, none | Seen on the recorded drive | Never use a map that `scripts/check_coverage.py` has not passed. Don't thin the lidar data | 2, 3 |
| 27 | The rule for lidar timing was measured on this simulator version, at one render rate | Seen on 2 recordings and confirmed live | After changing Isaac Sim or the render rate, run `scripts/check_lidar.py` and the coverage check again | all |
| 25 | While the robot is still at the top of the ramp, the upper floor is measured 7 cm too low; it corrects itself once the robot is on it | Seen on the recording | Don't save the map while the robot is on the ramp | 1, 2 |
| 42 | The robot doesn't see what comes from the side or from behind, and doesn't foresee where something moving is going: it reacts to where it is now | Known limit. In the last 30 walks no crate touched it, but the nearest was 6 cm away; moving ones (0.3 to 0.4 m/s) 10 cm | Keep it in mind for faster things; the lidar could look all around, at more computing power | 8 |
| 43 | Something very low (under 10 cm) is not taken for an obstacle, and something low and nearer than 70 cm is below the picture | By design, see `scripts/see_obstacles.py`. What it saw before, it remembers | Nothing low lies around in this warehouse | 8 |
| 44 | With the faster start, the robot tilted 35 degrees once on the way up the ramp (usually 28) | Seen in 1 of 6 trips up on 1 Jan, no fall | Watch it; slower at the foot of the ramp if it happens again | 8 |

## Brain

| # | Issue | How sure | What to do | Phase |
|---|---|---|---|---|
| 7 | Qwen needs 20 to 36 s for an answer with a picture. Without one: 2 to 4 s | Seen, with the simulator running, on the processor. All of Qwen on the graphics card takes 2 s, but needs 4.6 GB (peak 5.8) next to Isaac Sim's 2.9 GB and the desktop's 1.7 GB: too much for 8 GB | Time stands still meanwhile, so it only costs waiting | later |
| 23 | The check of the multi-step jobs can't tell "I see the blue box" from "I see no blue box" | Seen. The runner is written (`brain/run_jobs.py`) | Read the log of every passed job | 5c |
| 30 | Qwen sometimes takes a picture that the command doesn't need ("go to rack G1"). The rule against it helped at `rack_U2`, not at `rack_G1` | Seen | Costs about 20 s each time, nothing else | later |
| 32 | Asked to look and decide in one answer, Qwen missed the blue box right in front of it. Now it lists what it sees first and decides from that text: "find the blue box" passes (1 run) | Seen. But it reported the box "on the left side", where a blue crate stands; the box is in the middle | Give the boxes clearer names or shapes, or let the check compare the position | 5c |
| 33 | Phase 5c was counted as done after 1 of its 10 jobs. Not tried: the blocked path, refusing to carry something, and 7 others | Not measured | `python3 brain/run_jobs.py --need 8` when wanted, about 20 to 40 minutes (estimate) | later |
| 37 | After a fall the robot can't get up, and Qwen kept trying to walk (5 useless tries) | Changed on 1 Jan: the job ends at once, and "Back to home" puts the robot back. Putting it back is tested live; a real fall during a job only in `tests/` | Watch it at the next real fall | next |
| 31 | "Return to where you started" makes Qwen ask where it is, and "go to the racks upstairs" sends it to the top of the ramp only | Seen on 1 Jan: 29 of 30 and 11 of 12 sentences. "Go to the third floor" is refused now | Tell the brain where the job started | later |
| 8 | The coloured boxes look small from the rack stops (about 18 of 640 pixels), and a large blue crate stands next to the blue box at `rack_U1` | Seen in real pictures. Qwen named the red and the blue box correctly in one try each | Read what Qwen says in the 5c logs | 5c |

## Arm

| # | Issue | How sure | What to do |
|---|---|---|---|
| 10 | The arm can't reach a box lying on the floor, and it reaches only about 19 cm into a shelf | Calculated. The pallet's edge at the dock works: seen | Keep boxes near the edge, or a longer arm (plan, 6.5) |
| 38 | The check by the wall needs a flat wall behind the rack, within 4 m, with a pattern on it or posts in front of it. Without one the robot goes by its steps, and most first grips miss: the gripper has 9 mm to spare on each side | Seen. It then backs up, looks again and retries, up to 3 times, but a missed box is pushed 5 to 8 cm deeper and turned | Fine at the racks G1, G2 and U1. Not tried at U2 |
| 39 | A box that stands with its 10 cm side to the robot can't be gripped | Seen: it says so | None, the gripper opens 7.8 cm |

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
| The robot made loops before its goal, above all upstairs | Nav2 was told never to turn on the spot, a rule from the old walk. Now the routes are direct | 1 Jan |
| 19: the robot walked slower and later than told | The simulator took one message per frame from a queue, so commands waited up to half a second. It now reads all of them, and only the newest command counts | 1 Jan |
| It tipped over while told to turn slowly (0.3 rad/s) after a stop | At that speed the walk takes no real steps. Slow commands are made faster or zero (`lift_speed.py`), and it takes a few steps when it leans, also during slow commands | 1 Jan |
| It fell after a full stop from 0.8 m/s backwards | Backwards is limited to 0.5 m/s in `run_sim.py` | 1 Jan |
| It sometimes fell between two picks, after stopping from a small step back and left | The floors' walk has a weak spot there: 11% of such stops ended in a fall at 0.4 m/s, and now and then one at 0.24. `SafeToStop` in `go2_policy.py` walks left first and then back, at 0.3 m/s at most. Numbers in `Status.md` | 1 Jan |
| 41: Qwen had not yet brought a box from upstairs | It did, on its first run with a clean Nav2 (job `bring_blue`, 242 s, first grip). Two runs before it failed because a second Nav2, left over from a test, was still running: start only one | 1 Jan |
| 1, 20, 29 on the floors: crooked walk, falls after turning, wandering off | A second walking policy for the floors; the old one only on the ramp. Numbers in `Status.md` | 1 Jan |
| 29 on the ramp: limping, hind feet 11 cm apart | A new published policy for the ramp, MoE-CTS, at 0.8 m/s on the slopes. At 0.6 m/s it nearly stalled and reared up 38 degrees | 1 Jan |
| 9: facing the rack, the arm is too short | The robot walks in until its head is under the shelf's beam | 1 Jan |
| 40: put down with its feet badly placed, the robot slowly sank and fell, because the floors' policy takes no step when told to stand | When it leans more than 6 degrees for 1 s, it takes a few steps. 3 of 3 starting spots stable | 1 Jan |
| 36: closing the chat page let the robot walk off | The simulator stays paused. Tested with the real page: 0 cm | 1 Jan |
| 5: stopping `run.sh` left the simulator running, and two could run at once | The simulator ends together with `run.sh`, and a second one is refused (`runs/sim.lock`). Tested live | 1 Jan |
| 35: after a Stop on the ramp the robot could not go on | It walks off the ramp the way it faces, then on to its goal. Tested live once, on the way up: `rack_U1` reached | 1 Jan |
| 34: right after a pause, `where_am_i` said the simulator was stopped | It waits for a new position. Tested live | 1 Jan |
| Told "2.0 m from stairs_bottom", Qwen believed it was there already, or went there first | It is told a place only when it stands at it | 1 Jan |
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
