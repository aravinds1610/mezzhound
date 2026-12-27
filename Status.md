# Status: resumed on 2026-12-27

**Goal:** a Go2 robot dog with a D1 arm, in a two-floor warehouse in Isaac Sim, fetches a box when you type a command.

**Where it stands:** the robot walks and climbs the stairs to the upper floor and back, driven over ROS 2. It is not reliable yet:
it sometimes tips or falls when it turns left after walking. Phase 1 is finished when `climb_test.py --trips 5` passes.

| Phase | State |
|---|---|
| 1. Go2 + D1 in the warehouse, up and down the stairs over ROS 2 | Nearly done, one open problem (below) |
| 2. Nav2 (route planning) on both floors | Not started. The Nav2 files still describe the old single-aisle scene: don't launch them |
| 3. Picking up boxes with the arm | Not started. The arm stays folded |
| 4. VLM brain (Qwen3-VL through Ollama) that turns a typed command into actions | Not started |

## Done
- **Warehouse:** two floors, stairs, racks and boxes, built from NVIDIA's pieces. Dark, as wanted.
- **Robot:** started with a Husky, then Spot with its arm. No published Spot policy we found climbs these 15 cm steps with the arm on,
  so we switched to the Go2 with a D1 arm.
- **Walking:** a published policy (go2-stairs-rl). We don't train our own.
- **ROS 2:** drive with `/cmd_vel`; the simulator sends position, joints and camera images.
- **Stair landing:** now 2.6 m deep instead of 1.6 m, with railings on its three open sides.
- **What the policy sees:** walls and drops around the robot are hidden from it, because it got stuck or fell when it saw them.

## Last test results (2026-12-23)
| Test | Result |
|---|---|
| `climb_test.py --trips 5` | **FAIL:** 2 full round trips, then a fall on trip 3 on the flat floor at the foot of the stairs |
| Flights of stairs in that run | 8/8 clean |
| Turns on the landing in that run | 8/8 clean |
| `check_ros.py` | **FAIL, 3 of 5 passed:** tilted 27.8 degrees, still sliding after the stop. It passed 5/5 before |
| 48 robots turning for 8 s (`go2_stair_test.py`) | 48/48 stayed upright, so this test does not show the problem |

## Open problem
The robot tips or falls during a left turn that follows walking. Seen at the foot of the stairs and near home, so it is not the place.
The cause is **not known**.

- **Tested 2026-12-27, does not explain it:** the turn starting at a bad moment in the robot's step. With starts spread over 1.2 s
  (`go2_stair_test.py --stagger 1.2`), left turns were 32/32 upright, worst tilt 22 degrees.
- **New: right turns can fall too.** 2 of 32 fell in that test, at neighbouring start times (0.15 and 0.19 s). With all robots starting
  together: 16/16 upright, worst 35 degrees. So timing matters for right turns.
- **From the recording:** of 17 turns, the only bad ones are 2 of the 3 left turns at the foot of the stairs (47 degrees, then the fall).
- **Ruled out there:** the floor (a flat box, as in the test), obstacles nearby, what the policy sees (flat ground), and the physics settings.
- **Difference not tested yet:** the robot walks about 14 s before that turn, the test robots only 3 to 4 s.
- **Recording of the fall:** `runs/record_foot_fall.jsonl` (path, command, leg angles and ground heights, 5 times a second).

## When we continue
1. In `go2_stair_test.py`, let the robots walk about 14 s before the turn, with spread-out starts.
2. If left turns fall now, look at what builds up during the walk. If none fall, repeat the climb test's own steering in the test.
3. Run `check_ros.py` and `climb_test.py --trips 5` again. Both must pass.
4. Then phase 2, Nav2 on both floors. It has to keep the robot away from edges, because the walking policy no longer sees them.

## Remember
- The walking policy and the D1 arm model state no licence: **never publish** `assets/policies/go2_stairs` or `assets/d1_arm`.
- Git repository since 2026-12-27, linked to https://github.com/aravinds1610/mezzhound (public). `.gitignore` keeps the unlicensed files out.
- How to run everything, and the known limits: `README.md`.
