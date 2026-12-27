# Status: 2026-12-27

**Goal:** a Go2 robot dog with a D1 arm, in a two-floor warehouse in Isaac Sim, fetches a box when you type a command.

**Where it stands:** the robot walks from the ground floor to the upper floor and back over a ramp, driven over ROS 2, and the arm moves on
command while it stands. It does this reliably only if it **turns in curves while walking**. Next: Nav2 on both floors.

| Phase | State |
|---|---|
| 1. Go2 + D1 in the warehouse, up and down between the floors over ROS 2 | Done with the ramp. The stairs are not reliable |
| 2. Nav2 (route planning) on both floors | Next. The Nav2 files still describe the old single-aisle scene: don't launch them |
| 3. Picking up boxes with the arm | The arm moves (10 of 10 poses). Picking not started |
| 4. VLM brain (Qwen3-VL through Ollama) that turns a typed command into actions | Not started. Handoff for the Mac is written |

## Done
- **Warehouse:** two floors, racks and boxes, built from NVIDIA's pieces. Dark, as wanted.
- **Way up:** a ramp with a landing, in the staircase's place: two flights of 17 degrees, 8 m long in all. Back to the staircase: `stairs: kind` in `config/layout.yaml`.
- **Robot:** Go2 with a D1 arm. The arm floated 2.8 cm above the back; it stands on it now, and `build_robot.py` checks that.
- **Walking:** a published policy (go2-stairs-rl). Our own further training did not give a better one (below).
- **ROS 2:** drive with `/cmd_vel`, move the arm with `/arm_command` (joint names and positions). Out come position, joints and camera images.
- **What the policy sees:** walls and drops around the robot are hidden from it, because it got stuck or fell when it saw them.

## Test results (2026-12-27, arm on the back, published policy)
| Test | Result |
|---|---|
| Ramp in the warehouse, `climb_test.py --trips 5`, turning in curves | **PASS 3 times, 15 round trips, no fall.** Two of the runs were almost identical, so they count for less. An earlier run walked into a column: a mistake in the route, fixed |
| Plain 17 degree ramp, up and down, 24 robots | 24/24 |
| Turning in a curve (0.3 m/s, 0.5 rad/s) for 6 s, 64 robots, no standing afterwards | 64/64, tilt at most 18 degrees |
| Turning left on the spot 4 s, stop, stand 15 s, 64 robots | 53/64 (40/64 with the arm at its old height) |
| The same after a 2 s pause / in short bursts, as with a keyboard | 32/64 / 40/64 |
| Stairs in the warehouse | 5 round trips and 2 falls, both while turning on the landing (turning on the spot) |
| `arm_test.py` | PASS, 10/10 poses, robot moved 3 cm |
| `arm_test.py --load` with 0.3 kg fixed in the gripper (`./run.sh --payload 0.3`) | 6/7 poses hold, robot stays up. Only "stretched level" fails, as calculated. With 0.6 kg: 3/7 |
| `check_ros.py` | Not run again. It turns on the spot, so expect it to fail |

## Known weakness: turning on the spot and standing afterwards
- The policy tips while it stands after a stop, or ignores the turn and stays put. Its authors call stopping its weakest behaviour, and it never had an arm.
- **Way around it:** turn while walking (`climb_test.py` does; Nav2 must be set up that way too). With the keyboard: `u` and `o` instead of `j` and `l`.
- Driving with the keyboard gives the same falls, only not often: in two runs the robot fell in the 4th round.
- Its hind feet are only 11 cm apart on flat ground (34 cm in the normal stance), which probably adds to it. Not proven.
- **Did not help:** moving the legs to a standing pose after a stop, firmer joints, mounting the arm further forward (helped a little).

## Our own training (2026-12-27): works, but the result is not used
1200 updates with 2048 robots took 65 minutes (`training/run_long.py`, result in `training/runs/arm_v1`, converted to `assets/policies/go2_arm_v1`).

| | Published policy | Ours |
|---|---|---|
| Left turn, stop, stand; arm as fixed weight | 46/64 | 59/64 |
| The same with the real, moving arm | 53/64 | 53/64 |
| Stairs in the warehouse | 5 round trips, 2 falls | failed in all 3 runs |

Why it fails on the stairs is not known. Lessons: check the robot model first, and test in the warehouse during the training, not only after it.
Setup from scratch: `training/setup_env.sh`. Other steps: `training/export_policy.py`, `training/pictures.sh`. 2048 robots fit in 8 GB, 4096 don't.

## Other robots we looked at
- **ANYmal-D:** NVIDIA publishes a policy for rough ground and stairs, and the robot is about three times heavier, so the arm matters less. Best alternative. Not tried.
- **GR00T 2:** for arms and hands, no stairs or robot dogs in its paper; not released on 2026-12-27.
- **Nothing found** that has an arm and a published policy proven on stairs.

## Next
1. Nav2 on both floors: new map from `config/layout.yaml`, no turning on the spot, keep away from edges and columns (the policy doesn't see them).
2. Picking: see the arm's limits in `README.md`. The four boxes are 10 x 6 x 8 cm and 0.3 kg now, because the gripper opens only 7.8 cm.

## Remember
- **Isaac Lab:** only `training/env62` is left (3.0.0, the release for Isaac Sim 6.2). The older ones were deleted on 2026-12-27.
- The walking policy and the D1 arm model state no licence: **never publish** `assets/policies/go2_stairs` or `assets/d1_arm`.
- Git repository since 2026-12-27, linked to https://github.com/aravinds1610/mezzhound (public). `.gitignore` keeps the unlicensed files out.
- How to run everything, and the known limits: `README.md`.
