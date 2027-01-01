# Status: 1 January 2027

**Goal:** a Go2 robot dog finds its way between two warehouse floors in Isaac Sim, with a vision-language model (Qwen) deciding what to do next. It picks small boxes with its D1 arm and brings them to the dock.

**Now:** the robot walks between the floors over a ramp and builds a map of both floors and the ramp with its lidar. It drives by itself to named places on both floors, over the ramp. Qwen picks what to do next, and found the blue box on the upper floor that way.

Plan: `quadruped-vlm-brain-project.md` · Open problems: `Issues.md` · How to run everything: `README.md`

## Phases

| Phase | State |
|---|---|
| Walk between the floors over ROS 2 | Done 27 Dec, over the ramp. The staircase is not reliable |
| Lidar | Done 30 Dec |
| 1. Layered map of both floors and the ramp | **Done 31 Dec**, live in the simulator |
| 2. Mapping run, at least 97% coverage | **Done 31 Dec**, 98.1%. Not seen: some floor behind crates, marked unknown |
| 3. Nav2 on each floor | **Done 31 Dec**: 10 of 10 goals on each floor |
| 4. `go_to` between the floors | **Done 31 Dec**: 10 of 10 trips |
| 5a. Skills, called by a script | **Done 31 Dec**: 12 of 12 steps over both floors |
| 5b. Qwen, one-step commands | **Done 31 Dec**: 30 of 30 test sentences, and 3 of 3 commands with the robot |
| 5c. Qwen, longer jobs | **Counted as done 31 Dec, by decision:** "find the blue box" passed. The other 9 of the 10 planned jobs, the blocked path among them, were not run (Issue 33) |
| 6. Proper walk on the ramp | **Done 1 Jan**, 10 of 10 trips |
| 7. Arm: pick boxes and bring them | **Done 1 Jan**: 24 of 24 picking tries right, 3 boxes brought to the dock, one of them from upstairs. With Qwen: 4 of 4 jobs, including the blue box from upstairs (2 more runs failed because of a leftover Nav2, see `Issues.md`) |
| 8. Direct, smooth and dynamic driving | **Done 1 Jan**: 22 of 22 goals, 30 of 30 walks around crates |

## What works

| Part | Details |
|---|---|
| Warehouse | Two floors, racks and boxes, from NVIDIA's pieces. Dark |
| Way up | Ramp with a landing: two flights of 17 degrees, 8 m long in all. Back to the staircase: `stairs: kind` in `config/layout.yaml` |
| Robot | Go2 with the D1 arm standing on its back |
| Walking | Two published policies, changed by place. Floors: walks straight and stands still. Ramp: MoE-CTS since 1 Jan, which climbs with its feet apart and doesn't limp |
| Lidar | Ouster OS0 on the head, 10 clouds a second, about 51,000 points each. `./run.sh --lidar` |
| ROS 2 in | `/cmd_vel` drives, `/arm_command` moves the arm |
| ROS 2 out | `/odom`, `/tf`, `/joint_states`, `/front_cam/*`, `/clock`; with `--lidar` also `/points` |

## Test results

### Direct, smooth and dynamic driving (1 Jan)

Nav2 plans direct routes, MPPI follows them, and the front camera shows what is not on the map. All runs in the warehouse, scored with the true position.

| Test | Result |
|---|---|
| 22 goals in a row, both floors | **PASS, 22 of 22**, 3 to 9 cm off, 579 s. With direct routes but the old route follower: 18 of 22 and 640 s |
| Ramp to `rack_U1` | 3.1 m and 120 degrees of turning. Before: a planned route of 9.1 m and 360 degrees |
| 10 more trips between the floors | **PASS, 10 of 10**. `home` to `rack_U1` 67 s, back 71 s (before: 84 to 96 s). Worst tilt 35 degrees uphill, once; else 27 to 30 |
| `dodge_test.py`: a crate stands, appears 1.6 m ahead, crosses, comes towards it, or stands on the goal | **PASS, 30 of 30 walks**, no touch, nearest 6 cm, no fall. 15 of them before the last change of settings, 15 after it. Earlier versions touched a crate once and fell once |
| Bringing red, green and blue to the dock, `bring_test.py` | **PASS, 3 of 3** |
| `pick_test.py`, boxes at random places, some moved or taken away | **PASS, 24 of 24** |
| `check_routes.py`, no simulator | PASS: 84 of 84 routes, at most 5% longer than the straight line where that is free, at least 0.62 m from anything solid |
| How fast the walk reacts (63% of 0.5 m/s) | 0.5 to 0.7 s. Full stop from 0.9 m/s: 20 cm |

### Falls after stopping from a step back and left (1 Jan)

Between two picks the robot fell 3 times in 20 picks: it stopped after a small step, sank onto its back left leg and couldn't get up. The cause is the published walk for the floors. Measured on the test field, many robots at once, arm raised, random slow steps and sudden stops:

| | Before | **Now** |
|---|---|---|
| Falls, all directions | 11 in 1250 stops | **2 in 2788** |
| Falls after stepping back and left (before: several ways of helping it up, together) | 17 in 383 at 0.4 m/s, 1 in 712 slower | **0 in 707** |
| `pick_test.py --tricks` in the warehouse | fell at try 3, 8 and 12 in three runs | **PASS, 24 of 24**, never more than 4 degrees of tilt after a stop |

- **Now** it walks left first and then back, never both at once, at 0.3 m/s at most (`SafeToStop` in `scripts/go2_policy.py`).
- Tried and dropped: helping it up earlier (half as many falls alone, no gain on top of this rule), one more step after the stop (much worse).
- Left over: about 1 fall in 1400 stops, in other directions.
- Everything else was run once more with it: 12 of 12 goals on both floors, 5 of 5 crate walks, red from the ground floor and blue from upstairs brought to the dock. The 22 goals and 10 ramp trips above were before it.
- The script for this test (random stops) is not in the repository; it was a changed copy of `scripts/go2_stair_test.py`.

### New ramp policy, no more limping (1 Jan)

MoE-CTS, published by wty-yy (MIT licence), trained by its author on stairs and slopes. Nothing was trained here. It doesn't need the ground's height or the body's exact speed from the simulator, which the old one did.

On a test field, with the arm on, 24 robots each, 0.8 m/s:

| | Old policy | **New** |
|---|---|---|
| 17 degree ramp | 24 of 24 | **24 of 24** |
| Stairs, 15 x 40 cm | 24 of 24 | **24 of 24** |
| Feet apart going up, front / hind | 26 / 16 cm | **34 / 34 cm** |
| Feet apart going down, front / hind | 8 / 15 cm | **17 / 34 cm** |
| Leans to one side | 4.6 degrees | **0.6 degrees** |

- At 0.5 m/s it is too slow: 0.25 m/s uphill, and only 8 of 24 climb the stairs.
- Going down stairs its hind legs stand high and wide. It works, but looks odd.
- Another published policy, HIMLoco, climbed neither with the arm on: 0 of 24.

In the warehouse, with Nav2 and 0.8 m/s on the slopes:

| Test | Result |
|---|---|
| 10 trips between the floors | **PASS, 10 of 10**, 84 to 96 s each, 21 to 25 cm off, no fall or touch |
| Worst tilt | 29 degrees uphill, 12 downhill, on a slope of 17. At 0.6 m/s it nearly stalled and reared up 38 degrees |
| Change of policy while walking | 20 times, at most 17 degrees of tilt |

### New walk: one policy for the floors, one for the ramp (1 Jan)

The old policy walked crooked. No published policy was found that walks straight **and** climbs the ramp, so two take turns.

With the arm on, on a test field, without steering:

| Test | Old policy | NVIDIA's (rough, 5.1) | **New on the floors** |
|---|---|---|---|
| Feet apart, front / hind | 16 / 11 cm | 24 / 19 cm | **32 / 33 cm** |
| Nose up | 12.5 degrees | 7 degrees | **1.3 degrees** |
| Curve, then stand 15 s: fell | 3 of 32 | 0 of 32 | **0 of 32**, wandered 1 cm at most |
| Turn on the spot, then stand 15 s: fell | 7 of 32 | 1 of 32 | **0 of 32**, wandered 2 cm at most |
| 17 degree ramp | **36 of 36** | 35 of 36 | 0 of 12 |

In the warehouse, with both policies and Nav2:

| Test | Result |
|---|---|
| 10 trips between the floors | **PASS, 10 of 10**, 1 to 23 cm off |
| 10 goals on the ground floor, 10 on the upper floor | **PASS, 10 of 10 each**, 10 to 23 cm off |
| Falls, touches | None in 30 goals and 22 changes of policy. Worst tilt just after a change: 26 degrees |
| Standing 30 s, on each floor | 0 cm |
| On the floors | Nose up 1.2 degrees, worst tilt 11 degrees. On the ramp still the old walk |

- **Nav2's stopping distance had to change,** because the new policy brakes much faster. The 30 goals ran with 0.20 m and mostly ended a bit past the place. Now it is 0.30 m: 4 of 4 goals, 14 to 18 cm off.
- **Not used:** NVIDIA's other Go2 policies (crouched, hardly lifted their feet) and `unitree-go2-walk-rough` by the same author as the new one (0 of 12 on the ramp). Not tried: walk-these-ways-go2 (MIT, needs more converting work).

### Walking, old policy everywhere (27 Dec, arm folded on the back)

| Test | Result |
|---|---|
| Ramp, `climb_test.py --trips 5`, turning in curves | **PASS 3 times: 15 round trips, no fall.** Two runs were almost identical, so they count for less. An earlier run hit a column because of a mistake in the route, since fixed |
| Plain 17 degree ramp, up and down | 24 of 24 robots |
| Curve for 6 s (0.3 m/s, 0.5 rad/s), no standing afterwards | 64 of 64, tilt at most 18 degrees |
| Turn on the spot 4 s, stop, stand 15 s | 53 of 64 (40 of 64 with the arm at its old height) |
| Same, after a 2 s pause | 32 of 64 |
| Same, in short bursts as with a keyboard | 40 of 64 |
| Staircase in the warehouse | 5 round trips, 2 falls, both while turning on the spot on the landing |

### Lidar and driving (30 Dec)

| Test | Result |
|---|---|
| `check_lidar.py`, while turning | PASS. Floor 0.0 cm off, walls within 0.4 cm (31 Dec: within 1.2 cm). 80% of the points within 0.6 cm (floor) and 4.4 cm (walls); better since the timing fix, see below |
| Ramp with the lidar on, `climb_test.py` | PASS, 1 round trip, no fall |
| `check_ros.py`, now turning in a curve | **PASS 1 of 3, no fall.** It walked 1.29 to 1.62 m where 2.0 m was asked (limit 1.4 m), and once it still moved 5.8 cm in the last second after a stop (limit 5 cm) |
| Speed without a window | 1.5 to 1.7 times real time |
| Graphics memory without the lidar | About 2.5 GB for the simulator; 4.7 of 8 GB in use with the desktop |

### Coverage check (30 Dec, on maps with known mistakes)

Floor the robot can reach, from the 3D model: ground 468.3 m², ramp 11.7 m², upper 72.5 m². Another 15.7 m² under the ramp is closed to it.

| Test map | Result, as it should be |
|---|---|
| The truth itself | PASS, 100% |
| Ramp missing | FAIL. The total alone would pass with 97.9%, so every layer is judged by itself |
| Shifted by 0.25 m | FAIL, 1.0 to 1.8% unsafe |
| Everything free | FAIL, 62.5% unsafe |
| Free floor in the air beside the upper floor | FAIL on that layer, although the total is under the limit |

### Layered map, live in the simulator (31 Dec)

The robot drove the route `short` (up the ramp, round the upper floor, back) in 205 s of its own time, without a fall. The map was built while it drove.

| Layer | Covered (needs 97%) | Wrongly free (limit 0.5%) |
|---|---|---|
| Ground | 97.8% | 0.01% |
| Ramp | 99.7% | 0.00% |
| Upper | 99.4% | 0.00% |
| **All** | **98.1%, PASS** | **0.00%, PASS** |

| Test | Result |
|---|---|
| Heights | Median error 0.2 cm, 95% under 0.7 cm |
| Right after the drive, before the robot had stood still | PASS too, but closer: ground 97.2% |
| The drive before it, with the wrong lidar timing | FAIL: 90.8% covered, 1.9% wrongly free on the upper floor |
| `check_lidar.py` with the right timing | PASS. 80% of the points within 0.1 cm (floor) and 2.4 cm (walls) |
| `tests/test_layered_map.py`, `tests/test_coverage.py` | 21 of 21 and 23 of 23 |
| Largest places not seen yet | Ground floor: 6 m² behind the crates in the south-east, 2 m² beside the ramp's landing |

### Qwen as the brain (31 Dec, simulator running, Qwen on the processor)

The simulator's time stands still while Qwen thinks (`/pause`), because the robot can't stand still by itself (Issue 20). So these results are about Qwen's choices and the driving, not about standing.

| Test | Result |
|---|---|
| Scripted job (5a), without the pause | PASS, 12 of 12 steps in 194 s, ended 0.1 m from `home` |
| Pause for 40 s | The robot moved 0 mm. After another pause it walked 5.7 m to the dock |
| `brain/score.py`, 30 sentences and 12 extra ones | 30 of 30, and 10 of 12. Wrong: "return to where you started" and "go to the third floor" (Issue 31) |
| `run_jobs.py` with `single_steps_robot.yaml` (5b) | PASS, 3 of 3, before looking and deciding were split |
| "find the blue box" (5c) | PASS on the 3rd run, in 231 s: G1, G2, ramp, U1. In the first two Qwen looked and decided in one answer and got stuck. It named the right rack, but pointed to the blue crate instead of the box (Issue 32) |
| Chat page, `brain/chat.py`, used through a browser | PASS: "go to the dock and tell me what you see there" in 63 s. Stop during a walk: still after 0.15 s and 9 cm, and the next command worked |
| `tests/test_chat.py` | 7 of 7 |
| Answer time | 2 to 5 s for a decision, 20 to 26 s for a picture |
| `tests/test_brain.py` | 79 of 79 |

### Brain and chat page with the new walk (1 Jan)

| Test | Result |
|---|---|
| "find the red box", through the chat page's code | PASS in 145 s: looked at the dock first, then found it at `rack_G1` |
| "go home" | PASS in 41 s, 17 cm off |
| Closing the real chat page | PASS: time stands still, the robot moved 0 cm |
| Stop on the ramp (way up), then go on to `rack_U1` | PASS, 1 run, with the old walk |
| Putting the robot back at `home` from the upper floor, then driving | PASS, 1 run, with the old walk |
| `brain/score.py`, 30 sentences and 12 extra ones | 29 of 30 and 11 of 12 (Issue 31) |
| All tests in `tests/` | 182 of 182 |

### Nav2 on each floor, old walk and old routes (31 Dec)

"Reached" is measured from the robot's true position once it stands: within 0.25 m and 20 degrees, no fall, nothing touched.

| Test | Result |
|---|---|
| `check_routes.py`, no simulator | PASS: all 84 routes found, also from 25 cm past a stop. Tightest curve 0.86 m, at least 0.18 m from anything solid |
| Ground floor, 10 goals | **PASS, 10 of 10.** 6 to 17 cm off, at most 13 degrees; at least 48 cm from anything solid |
| Upper floor, 10 goals | **PASS, 10 of 10.** 6 to 13 cm off, at most 21 cm beside the route, at least 39 cm from anything solid. Before the flat robot frame (see `Issues.md`): 9 of 10 and up to 74 cm beside it |
| Falls | None in any Nav2 run |

One run each with the final settings. The ground floor needed four tries (2, 6 and 7 of 10 before); what was wrong each time is in `Issues.md` under "Solved".

### Trips between the floors, old walk (31 Dec)

Nav2 to the ramp, over it along a fixed path, the other floor's map is loaded on the landing, Nav2 to the place.

| Test | Result |
|---|---|
| 10 trips in a row, changing floors every time | **PASS, 10 of 10.** 4 to 11 cm off, at most 11 degrees |
| Room | At least 18 cm from the ramp's edges, 42 cm from anything on the floors |
| Falls | None |
| One trip | 82 to 109 s of robot time |

One run. The test counts everything beside the ramp as solid, so a touch of its railing fails it. The first try failed that way.

### Brain (30 Dec, robot not moving)

| Test | Result |
|---|---|
| `tests/test_brain.py`, scripted replies | 77 of 77 |
| Qwen3-VL 4B on 30 one-step commands | 27 of 30; **30 of 30** after making the instructions clearer |
| 12 new commands, not used for that change | 11 of 12. "Return to where you started" gave `where_am_i` instead of `home` |
| Answer time on the processor, no simulator, no picture | Median 2.1 to 2.7 s, slowest 3.5 s; 7.3 s the first time |
| `look` and `where_am_i` with the simulator | PASS: right floor and place, picture arrives |

### Picking boxes (1 Jan, no AI model on the arm, no simulator coordinates)

The front camera measures colour and depth, which gives the box's place. The robot remembers it, walks in facing the rack, measures by the wall behind the rack where it really stands, reaches out, and feels with the gripper whether it holds something 6 cm wide. Camera noise is added, and after every look its own position gets an error of up to 2% of the way walked and 0.5 degrees. The true places are used for scoring only.

| Test | Result |
|---|---|
| Hand at a planned point, standing beside the rack (`reach_test.py`) | **PASS, 4 of 4**, 0.6 to 1.6 cm off |
| 12 picks on the ground floor, boxes at random places and turned (`pick_test.py --tricks`) | **PASS, 12 of 12**, every box at the first grip. Two were moved 10 to 15 cm after the first look: picked. Two were taken away: "I see no green box". It never claimed a box it didn't have |
| 8 picks on the upper floor, same test | **PASS, 8 of 8**, one at the second grip |
| Position by the wall (`same_wall.py`), on 6 pairs of pictures from both floors, with 48 added errors of up to 3 cm | At most 3 mm left over. In the 12 picks on the ground floor the robot was 0.2 to 2.8 cm off, more than the gripper's 9 mm in 6 of 10 |
| The same picks before that check, older code | 2 of 7 boxes |
| Rack to dock with Nav2, green and red (`bring_test.py`) | **PASS, 2 of 2**, side by side on the pallet, about 90 s each |
| Qwen: "the red box is on rack G1. Bring it to the dock" | **PASS**, 96 s, 5 steps |
| Qwen: "find the green box and bring it to the dock" | **PASS**, 195 s: looked at two racks, found it, put it beside the red one |
| Qwen: "bring me one of the barrels" | **PASS**, refused at once |
| Blue box from the upper floor, over the ramp, to the dock (`bring_test.py blue`) | **PASS**, 137 s, once. An earlier run failed because the check by the wall didn't work upstairs yet |

### Arm (27 Dec, robot standing)

| Test | Result |
|---|---|
| `arm_test.py` | PASS, 10 of 10 poses, robot moved 3 cm |
| `arm_test.py --load`, 0.3 kg fixed in the gripper (`./run.sh --payload 0.3`) | 6 of 7 poses hold, robot stays up. Only "stretched level" fails, as calculated |
| Same with 0.6 kg | 3 of 7 poses hold |

## The old policy's weaknesses, no longer used since 1 Jan

- **It limps** (measured 31 Dec): front feet lift about 1 cm, hind feet 5.5 cm and only 11 cm apart, tail sagging. It is the policy's habit: the motors work at 42% of their limit, and the feet don't slip.
- **It falls or wanders off** after turning on the spot or stopping. So: don't stop on the ramp for long, and never turn on the spot there.
- **Tried without success:** a standing pose after a stop, firmer joints, steering it back to its spot, and a policy for a Go2 with a Z1 arm (0 of 12 on the ramp).

## Our own training (27 Dec): not used

1200 updates with 2048 robots took 65 minutes. The result did better on one turning test, but failed on the stairs. Why is not known.

| Test | Published policy | Ours |
|---|---|---|
| Left turn, stop, stand; arm as fixed weight | 46 of 64 | 59 of 64 |
| Same with the real, moving arm | 53 of 64 | 53 of 64 |
| Staircase in the warehouse | 5 round trips, 2 falls | Failed in all 3 runs |

- **What is left:** the converted policy in `assets/policies/go2_arm_v1` and the scripts in `training/`. The checkpoints and Isaac Lab were deleted on 30 Dec to free 8 GB.
- **To train again:** run `training/setup_env.sh` (installs Isaac Lab 3.0.0, the release for Isaac Sim 6.2), then `training/run_long.py`, `export_policy.py` and `pictures.sh`. 2048 robots fit in 8 GB, 4096 don't.
- **Lessons:** check the robot model first, and test in the warehouse during the training, not only afterwards.

## Other robots we looked at

| Option | Finding |
|---|---|
| ANYmal-D | Best alternative, not tried. NVIDIA publishes a policy for rough ground and stairs. About three times heavier, so the arm matters less |
| GR00T 2 | For arms and hands; no stairs or robot dogs in its paper. Not released on 27 Dec |
| Robot with an arm and a published policy proven on stairs | None found |

## Remember

| Topic | Note |
|---|---|
| Never publish | `assets/policies/go2_stairs` and `assets/d1_arm`: no licence stated. `.gitignore` keeps them out |
| Repository | https://github.com/aravinds1610/mezzhound (public) |
| Boxes to pick | 10 x 6 x 8 cm, 0.3 kg, because the gripper opens only 7.8 cm. Arm limits: `README.md` |
