# Status: 31 December 2026

**Goal:** a Go2 robot dog finds its way between two warehouse floors in Isaac Sim, with a vision-language model (Qwen) deciding what to do next. Picking up boxes with its D1 arm comes later.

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
| Later: arm | Moves on command. Picking not started |

## What works

| Part | Details |
|---|---|
| Warehouse | Two floors, racks and boxes, from NVIDIA's pieces. Dark |
| Way up | Ramp with a landing: two flights of 17 degrees, 8 m long in all. Back to the staircase: `stairs: kind` in `config/layout.yaml` |
| Robot | Go2 with the D1 arm standing on its back |
| Walking | Published policy (go2-stairs-rl). Walls and drops are hidden from it, because it got stuck or fell when it saw them |
| Lidar | Ouster OS0 on the head, 10 clouds a second, about 51,000 points each. `./run.sh --lidar` |
| ROS 2 in | `/cmd_vel` drives, `/arm_command` moves the arm |
| ROS 2 out | `/odom`, `/tf`, `/joint_states`, `/front_cam/*`, `/clock`; with `--lidar` also `/points` |

## Test results

### Walking (27 Dec, arm folded on the back)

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

### Nav2 on each floor (31 Dec)

"Reached" is measured from the robot's true position once it stands: within 0.25 m and 20 degrees, no fall, nothing touched.

| Test | Result |
|---|---|
| `check_routes.py`, no simulator | PASS: all 84 routes found, also from 25 cm past a stop. Tightest curve 0.86 m, at least 0.18 m from anything solid |
| Ground floor, 10 goals | **PASS, 10 of 10.** 6 to 17 cm off, at most 13 degrees; at least 48 cm from anything solid |
| Upper floor, 10 goals | **PASS, 10 of 10.** 6 to 13 cm off, at most 21 cm beside the route, at least 39 cm from anything solid. Before the flat robot frame (see `Issues.md`): 9 of 10 and up to 74 cm beside it |
| Falls | None in any Nav2 run |

One run each with the final settings. The ground floor needed four tries (2, 6 and 7 of 10 before); what was wrong each time is in `Issues.md` under "Solved".

### Trips between the floors (31 Dec)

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

### Arm (27 Dec, robot standing)

| Test | Result |
|---|---|
| `arm_test.py` | PASS, 10 of 10 poses, robot moved 3 cm |
| `arm_test.py --load`, 0.3 kg fixed in the gripper (`./run.sh --payload 0.3`) | 6 of 7 poses hold, robot stays up. Only "stretched level" fails, as calculated |
| Same with 0.6 kg | 3 of 7 poses hold |

## Main weakness: turning on the spot, then standing

| Question | Answer |
|---|---|
| What happens | The robot tips over while standing after a stop, or ignores the turn |
| How to avoid it | Turn while walking. On the keyboard: `u` and `o` instead of `j` and `l`. Even so, it fell in the 4th round in two keyboard runs |
| Likely reasons | The policy's authors call stopping its weakest behaviour, and it never had an arm. The hind feet are only 11 cm apart on flat ground (normal: 34 cm). Not proven |
| Tried without success | Moving the legs to a standing pose after a stop; firmer joints |
| Helped a little | Mounting the arm further forward |

## The limp (31 Dec)

Straight walk at 0.5 m/s in the warehouse, measured from the joints 50 times a second.

| | With the arm | Arm 98% lighter |
|---|---|---|
| Hardest any leg motor worked | 42% of its limit | 26% |
| Body | Tail sags, nose up 13 degrees | Nose up 3 degrees |
| Front feet lift | About 1 cm or less | Same |
| Hind feet lift | 5.5 cm | 4 cm |
| Hind feet apart | 11 cm | 11 cm |

- **Cause:** the uneven steps and the narrow hind feet come from the policy, because they stay when the weight is gone. The weight adds the sag. The motors are strong enough, and the feet don't slip.
- **Tried:** a published policy for a Go2 with a Z1 arm (`m3/go2z1-walking-rsl-rl-v2`, Apache-2.0, flat ground only). Its undocumented input order was worked out from the weights.

| Test, 32 robots each | Current policy | Go2 + Z1 policy |
|---|---|---|
| Turn on the spot 4 s, then stand 15 s | 27 of 32 (2 fell, 3 left their lane) | 31 of 32 (1 fell) |
| Curve 6 s, then stand 5 s | 30 of 32 (2 left their lane) | 32 of 32 |
| 17 degree ramp, 12 robots | Climbs it (see above) | **0 of 12** |
| Straight walk | Straight, tail sagging | Crouched, one hind leg dragging, drifts to the side, motors at their limit |

**Not used:** it can't climb the ramp and walks worse.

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
