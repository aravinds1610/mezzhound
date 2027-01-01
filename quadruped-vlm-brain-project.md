# Quadruped mobile manipulator with a VLM brain (Isaac Sim)

*Project plan · Ad · 22 Dec 2026, revised 31 Dec 2026 · status: walking, lidar and the map done (98.1% covered), Nav2 and trips between the floors done, Qwen as the brain (5a to 5c) counted as done. Test results: `Status.md` · open problems: `Issues.md`*

---

## 1. Summary

A four-legged robot with an arm works in a two-floor warehouse in Isaac Sim. You give it a plain-language command like "bring the blue box from upstairs to the dock". It walks up the ramp to the rack, stops, finds the box with its camera, picks it with the arm, walks back down and places it.

The twist is the **brain**: a vision-language model (Qwen3-VL 4B Instruct) that reads the command and the camera image, then picks the robot's next step from a fixed list of skills. It runs on the laptop's processor, so the graphics card stays free for Isaac Sim. The 8B on a second computer (a Mac) is the fallback.

**Current scope (decided 30 Dec 2026): navigation between the floors, with the VLM as the orchestrator.** The arm stays folded. Picking comes later, as extra skills.

The robot isn't following a script. It decides what to do next, notices when a step fails, and retries.

---

## 2. Why this project

- **Next step up in scale.** The UR5e + cuMotion AprilTag-cube pick-and-place was small: one fixed arm on a table. This one adds a mobile base, navigation, perception and decision-making.
- **A stepping stone to the 5-robot warehouse.** It's basically one robot from that plan. Build the hard parts once here, and scaling to five later is mostly copying and coordinating.
- **Fits the hardware.** One robot runs fine on the laptop's 8 GB RTX 4060. Five would not.
- **State of the art, at home scale.** A language model calling robot skills is the pattern big labs use right now. This builds the real thing, in sim, with free tools.
- **Ties into the D1 Ultra work.** Quadruped locomotion and mapping connect to the Leukerbad hackathon robot.
- **Portfolio.** A demo where you speak a command and the robot works it out is easy to show and easy to understand.

---

## 3. Goals, non-goals, success

### Goals
1. Quadruped + arm in a two-floor warehouse in Isaac Sim, controlled through ROS 2.
2. Reliable navigation between named locations on both floors (racks, dock).
3. Reliable pick-and-place with the robot **standing still**.
4. A skills layer that turns all of that into clean, checkable actions.
5. A VLM brain that turns a spoken or typed command into a sequence of skills, with retries.

### Non-goals (for now)
- Walking and moving the arm at the same time (whole-body loco-manipulation is research-level).
- Training a locomotion policy (use a pretrained one). We tried once to continue its training; the result was worse on the stairs.
- Climbing stairs. A ramp joins the floors; the staircase can be switched back on later.
- Fine-tuning the brain model (prompting first, fine-tuning only if needed).
- Multiple robots (that's the follow-up project).
- Real hardware.

### Success means
- A typed command gets the box from shelf to drop zone, start to finish, without help.
- Picks work reliably, and a failed pick gets noticed and retried.
- The full run is recorded as a clean demo video.

---

## 4. System at a glance

```mermaid
flowchart TB
    U["Your command<br/>(text, later voice)"] --> B
    subgraph LAPTOP["Your laptop (Ubuntu 24.04, RTX 4060 8 GB)"]
        B["Brain: Qwen3-VL 4B Instruct<br/>Ollama, on the processor"]
        S["Skills<br/>go_to · look · where_am_i · report<br/>later: find · pick · place"]
        subgraph SIM["Isaac Sim 6.2.0 + ROS 2 Jazzy"]
            L["Locomotion policy"]
            N["Nav2"]
            C["cuMotion (arm)"]
            K["Camera"]
        end
    end
    B -- "next skill (JSON)" --> S
    S -- "result + camera image" --> B
    S --> L & N & C
    K --> S
```

**The core loop:** the brain picks a skill → the skills node runs it → the result plus a fresh camera image goes back to the brain → the brain decides again → repeat until done or it gives up.

**The key safety rule:** the brain never touches joints, velocities or poses. It can only call named skills, and the skills node checks every call before running it.

---

## 5. Machines and roles

| Machine | Specs | Runs |
|---|---|---|
| Your laptop (Legion 5i) | i9-14900HX, RTX 4060 Laptop 8 GB, 32 GB RAM, Ubuntu 24.04 (X11) | Isaac Sim 6.2.0 (headless), ROS 2 Jazzy, Nav2, skills, Ollama + Qwen3-VL 4B Instruct on the processor; later cuMotion |
| Second computer (a Mac) | M5 Pro, 24 GB unified memory | Fallback: Ollama + Qwen3-VL 8B Instruct, if the 4B isn't good enough |
| NVIDIA Brev (optional) | ~$500 credits | Heavier models later (Cosmos Reason 2), multi-robot runs |

**Measured 30 Dec 2026:** the headless simulator without the lidar takes about 2.5 GB of graphics memory. The desktop and other programs took another 2.1 GB, so about 3.5 of 8 GB was free. 19 GB of RAM stayed free. The 4B needs an estimated 5 to 6 GB, which is why it runs on the processor. Its speed there is not measured yet.

The Mac setup is described step by step in the separate handoff file, `robot-brain-mac-setup.md`.

---

## 6. Layer 1: robot stack (Isaac Sim + ROS 2)

### 6.1 Scene (built)
- NVIDIA's warehouse hall with an upper floor at 3.3 m, loaded racks on both floors, pallets, a dock, and four small coloured boxes to fetch.
- A ramp with a landing joins the floors: two flights of 17°, each 1.3 m wide. It replaces a staircase on which the robot fell too often.
- Everything is placed by `config/layout.yaml`.

### 6.2 Robot (built)
- **Base:** Unitree Go2. We started with Spot, but found no published Spot policy that climbs the stairs with its arm on.
- **Arm:** Unitree D1, 3.15 kg, 6 joints plus a gripper, standing on the robot's back.
- **Camera:** one on the robot's front. A wrist camera is a later upgrade.

### 6.3 Locomotion (works, with one rule)
- Two published policies, one for the floors and one for the ramp (since 1 Jan MoE-CTS, which doesn't limp), turn `cmd_vel` (vx, vy, yaw rate) into leg joint targets, so Nav2 doesn't care that the robot has legs.
- **The rule on the ramp: turn in curves while walking, never on the spot** (on the floors it is safe since 1 Jan 2027). With the old walk, in curves 64 of 64 robots stayed up; after turning on the spot and standing, 11 of 64 fell.
- The policy doesn't see walls, edges or columns. Whoever steers has to keep away from them.
- **If it isn't good enough later:** ANYmal-D, a heavier robot with a policy published by NVIDIA, is the best alternative we found. Not tried yet.

### 6.4 Navigation between the floors (next)
**Decided 30 Dec 2026:** one layered 3D map, from which two flat maps for Nav2 are exported.

- **Why not one flat map:** the upper floor lies right above part of the ground floor. A flat map has one value per spot, so the floors would overwrite each other.
- **Layered map:** each 5 cm cell keeps a floor height and a state (free, blocked, unknown) per layer: `ground`, `ramp` and `upper`. The idea comes from the PCT planner (point cloud tomography).
- **Position:** the simulator's exact position for now, so this is mapping, not SLAM. A real robot would need 3D SLAM.
- **Changing floors:** Nav2 drives to the ramp, a fixed ramp routine (as in `climb_test.py`) goes up or down, the flat map is switched, Nav2 drives on. The ramp is blocked in both flat maps, so Nav2 never plans over it.
- **Driving:** direct routes (Smac 2D), followed by MPPI, with obstacles from the front camera. See "Phase 8 in detail".
- **Named locations** are in `config/layout.yaml` (`home`, `dock`, `rack_G1`, `rack_U1`, ...). The brain only ever uses these names.

**Shared formats, so that separately built parts fit together:**

| Item | Definition |
|---|---|
| Grid | x from -11.0 m (430 cells), y from -13.0 m (640 cells), 0.05 m per cell. Arrays are `[layer, row = y, column = x]` |
| `maps/layered.npz` | `x0`, `y0`, `res`, `layers` (`ground`, `ramp`, `upper`), `height` (float32, NaN = unknown), `state` (int8: 0 free, 100 blocked, -1 unknown) |
| `maps/truth.npz` | The same format, worked out from the 3D model, for checking only. Also `reachable` and `reachable_with_under_ramp` (true or false per cell) |
| `maps/ground.*`, `maps/upper.*` | The two flat maps (`.pgm` + `.yaml`) for Nav2's map server |
| ROS topics | `/layered_map` (PointCloud2, one coloured point per known cell at its true height), `/map_ground` and `/map_upper` (OccupancyGrid, drawn at 0 m and 3.3 m). Frame `map` |
| Coverage | Of all cells where the robot's middle fits (0.30 m from anything solid) and that it can reach from `home`: the share that the map marks free at the right height (within 0.10 m). Within 0.5 m of where the ramp meets a floor, either layer's name counts. At least 97% for each layer and in total |
| Safety | Of all cells the map marks free: under 0.5% may be blocked or without floor in the truth, for each layer and in total. One cell (5 cm) is forgiven at borders |

The space underneath the ramp is closed to the robot. It is left out of the 97%, and the check also reports the figure with it included.

### 6.5 Manipulation (plain inverse kinematics)
- **One camera, no AI model on the arm** (decided 1 Jan 2027): the front camera also measures depth. Colour, depth and the known size of a box give its place (`scripts/find_box.py`). The simulator's true positions are for scoring only.
- **See first, then walk in and reach.** Close to the rack the camera is below the shelf and sees no box. So the robot looks from about 1.5 m, remembers the place and walks in facing the rack, its head under the beam (51 cm of room).
- **The body stands still during every pick.** In the simulator the hand then sways by 0.1 mm.
- **The arm is light-duty:** Unitree gives it 0.5 kg. With the robot's middle 22 to 30 cm from the shelf's edge it reaches boxes up to 19 cm in (calculated, with the 0.3 kg box at 55 to 80% of the motors' strength). From further away it can't.
- **The gripper opens at most 7.8 cm**, so it takes the boxes (10 x 6 x 8 cm) by their 6 cm side.
- **Joint angles** come from `scripts/arm_ik.py`: numpy and scipy, no extra package. Collisions between the robot's own parts are switched off in the model, so this code has to keep the arm out of the body.

**Other arms for the Go2** (looked up 1 Jan 2027; reach calculated from the models, robot's middle 25 cm from the shelf's edge, head-on):

| Arm | Weight | Payload | Gripper opens | Reaches boxes up to | Model |
|---|---|---|---|---|---|
| **Unitree D1** (ours) | 3.15 kg in our model (Unitree: 2.4) | 0.5 kg | 6.5 to 7.8 cm | 22 cm in, limited by its weak shoulder | No licence |
| ARX X5 | 3.6 kg | 2 kg? | 8.8 cm | 37 cm | No licence |
| Trossen WidowX AI | 4.0 kg | 1.5 kg | 8 cm | 37 cm | BSD-3 |
| AgileX PiPER | 4.2 kg | 1.5 kg | 7 to 10 cm | 37 cm | MIT |
| Unitree Z1 | 5.0 kg with gripper | 2 kg | not found | 50 cm | BSD-3, ready in Isaac Sim |

- **We stay with the D1** as long as the boxes lie within about 17 cm of the edge. For deeper or heavier boxes the WidowX AI looks best (open licence, strong shoulder). Nobody was found who has shown it on a Go2, and our walking policies would have to carry 1 kg more: test that first with a dummy weight.
- **How Spot does it:** it walks to a fixed distance, a camera in the gripper takes the last look, one controller keeps the balance and another moves the arm. We copy the distance and the split, not the camera.

### 6.6 Lesson carried over from the UR5e project
An early version of the UR5e setup failed partly because Isaac Sim stamped `/joint_states` with sim time while ROS 2 used wall-clock time.
**From day one:** publish `/clock` from Isaac Sim and set `use_sim_time: true` on **every** node (Nav2, cuMotion/MoveIt, skills, brain client).

---

## 7. Layer 2: skills node (ROS 2)

One ROS 2 node that wraps the robot stack into a few clean actions. It's the only thing the brain can talk to.

### 7.1 Skill list

**Now (navigation):**

| Skill | Arguments | What it does | Success check | Failure examples |
|---|---|---|---|---|
| `go_to` | `location` (name from `config/layout.yaml`) | Drives there, changing floors if needed | Within 0.25 m of the place | Unknown name, path blocked, timeout, fell |
| `look` | none | Returns a fresh camera image | An image less than 2 s old | No camera image |
| `where_am_i` | none | Returns the floor and the nearest place | Always, once `/odom` arrives | No position yet |
| `report` | `text` | Tells you something | Always succeeds | n/a |
| `done` | `summary` | Ends the task | n/a | n/a |
| `give_up` | `reason` | Ends the task as failed | n/a | n/a |

**Later (arm):** `find(description)` gives a 3D position of an object, `pick(target_id)` and `place(location)` use cuMotion. They are added to the same list; the brain itself doesn't change.

**Who decides what:** the brain decides *what* to do next. `go_to` is a fixed state machine that decides *how*: drive to the ramp → climb → switch map → drive to the goal, or stop and report. Going around obstacles is Nav2's job, not the brain's.

### 7.2 Design rules
- **Every skill returns a structured result:** `success: bool`, `message: str`, plus data (pose, object id). The brain decides from this, not from guessing.
- **Validate before running.** Unknown location? Reject. `pick` while walking? Reject. Arm not at home before walking? Move it home first.
- **Timeouts on everything.** A skill that hangs must fail cleanly.
- **Use ROS 2 actions** (not services) for `go_to`, `pick` and `place`, since they take time and should report progress and allow cancelling.
- **Log every call:** skill, arguments, result, duration and the image it was based on. These logs are your debugging record and, later, your fine-tuning data.

### 7.3 Suggested package layout

```
~/quad_ws/src/
├── quad_interfaces/   # .action / .msg definitions (GoTo, Pick, Place, SkillResult)
├── quad_bringup/      # launch files, Nav2 params, named locations YAML, use_sim_time everywhere
├── quad_skills/       # skills node: action servers wrapping Nav2 + cuMotion + camera
└── quad_brain/        # brain client: talks to Ollama, runs the decision loop
```

---

## 8. Layer 3: the brain

### 8.1 What it gets and returns
**Input each turn:**
- The original command
- The list of skills, with their arguments and the known location names
- The history so far: skills called and their results
- The latest camera image

**Output:** exactly one skill call, as JSON. Nothing else.

```json
{"skill": "go_to", "args": {"location": "rack_U1"}, "reason": "The blue box is on rack U1"}
```

### 8.2 Prompt contract (sketch)

```
You control a warehouse robot. You can only act by choosing ONE skill per turn.
Skills: go_to(location), look(), where_am_i(), report(text), done(summary), give_up(reason)
Locations: home, dock, pallets, rack_G1, rack_G2 (ground floor); rack_U1, rack_U2, pallets_upper (upper floor)
Rules:
- Reply with a single JSON object: {"skill": ..., "args": {...}, "reason": "..."}
- If a skill fails, try a different approach at most twice, then give_up.
```

### 8.3 Decision loop (pseudocode)

```python
history = []
for turn in range(MAX_TURNS):              # e.g. 15
    image = skills.look().image
    reply = ollama_chat(model="qwen3-vl:4b-instruct",
                        system=PROMPT, command=command,
                        history=history, image=image,
                        format="json", keep_alive="30m")
    call = parse_and_validate(reply)       # reject unknown skills or args, re-ask once
    if call.skill in ("done", "give_up"):
        break
    result = skills.run(call)              # blocks until the action finishes or times out
    history.append((call, result))
    log(turn, image, call, result)
```

### 8.4 How often it runs
- Only **between skills**: roughly once every few seconds, or right after a failure. Never once per frame.
- That's why the processor is fast enough for this loop. The time per decision still has to be measured.
- Set Ollama's `keep_alive` (for example `"30m"`) so the model doesn't unload between test runs. By default it unloads after 5 minutes of inactivity.

### 8.5 Keeping a small model reliable
- **Fixed choices:** skill names and location names come from a closed list. Small models behave much better that way.
- **JSON output:** use Ollama's JSON format option, and validate every reply against a schema.
- **One re-ask:** if the reply is invalid, send the error back once, then fall back to `give_up`.
- **Use the Instruct model, not Thinking.** Thinking variants write 2 to 4 times longer answers, which is too slow for this loop. Always write the full name: on Ollama, plain `qwen3-vl:4b` and `qwen3-vl:8b` are the thinking versions (checked 30 Dec 2026).
- **Turn limit:** stop after about 15 turns, so it can never loop forever.

### 8.6 Grounding ("find the blue box")
- Qwen3-VL and Gemma 4 can both return object locations in the image (boxes and points).
- Gemma 4 returns `box_2d` as `[y1, x1, y2, x2]`, normalised to 0–1000, plus a label. Rescale to the image size.
- Qwen3-VL uses relative coordinates as well. *To check: the exact format in its grounding cookbook.*
- Pipeline: image → box or point from the VLM → centre pixel → depth lookup → 3D point in the camera frame → transform (TF) to the robot's base frame → grasp target for cuMotion.
- Simpler fallback for early phases: read object poses straight from the sim (ground truth), and bring in VLM grounding later.

---

## 9. Networking: Tailscale + Ollama (only for the Mac fallback)

- **Tailscale** is a private network between your own devices. The laptop and the Mac act like they're on the same Wi-Fi from anywhere. Each gets a fixed `100.x.y.z` address. Your normal internet is unaffected.
- **Cost:** the free Personal plan covers up to 6 users and unlimited devices, for non-commercial use.
- **Ollama** listens on port `11434`. It has **no password**, so bind it to the Mac's Tailscale address only, not to every network:
  `launchctl setenv OLLAMA_HOST "100.x.y.z:11434"`, then restart Ollama (redo after each reboot).
- **Test from the laptop:**
  `curl http://100.x.y.z:11434/api/tags` should list `qwen3-vl:8b-instruct`.
- **If the Mac is offline:** the brain client should fail fast with a clear error, and the robot stays put. Never let a network drop leave a skill half-run.

---

## 10. Model choices

| Model | Size (Ollama) | Role | Why | Notes |
|---|---|---|---|---|
| **Qwen3-VL 4B Instruct** (`qwen3-vl:4b-instruct`) | 3.3 GB | **Primary brain**, on the laptop's processor | Slightly better at tool calling than the 8B, fits next to the simulator | Weaker at long multi-step instructions |
| Qwen3-VL 8B Instruct (`qwen3-vl:8b-instruct`) | 6.2 GB | Fallback, on the Mac | Stronger at longer jobs, runs comfortably in 24 GB | Needs the Mac to be on |
| **Gemma 4 12B** (`gemma4:12b`) | ~8 GB | Side-by-side comparison | Built-in tool calling, clean JSON boxes | Fits next to the 8B on 24 GB |
| Cosmos Reason 2 (NVIDIA) | 2B / 8B / 32B | Later experiment on Brev | Built on Qwen3-VL, trained for physical reasoning and robot planning | Officially needs 24 GB+ GPU memory, Linux; no longer actively developed |
| ~~Llama 3.2 Vision~~ | n/a | Skip | Broken on recent Ollama versions | n/a |
| ~~LLaVA~~ | n/a | Skip | Not updated since 2024 | n/a |

**Plan:** start with the 4B on the laptop. If it picks the wrong skill too often on the test jobs, run the same jobs through the 8B on the Mac and compare.

---

## 11. Phase plan

Each phase ends with something you can **see working** before the next one starts.

| Phase | What | Done when |
|---|---|---|
| **Walk** ✅ | Go2 with the arm folded, between both floors, driven by `cmd_vel` | `climb_test.py --trips 5` passes: done 27 Dec, over the ramp |
| **Lidar** ✅ | 3D lidar on the head (`./run.sh --lidar`) | `check_lidar.py` passes: done 30 Dec, floor and walls within 0.4 cm, one ramp trip without a fall |
| **1. Layered map** ✅ | Lidar points become one map of both floors and the ramp, shown live in RViz2 | It matches the 3D model on a short drive: done 31 Dec, 98.1% covered |
| **2. Mapping run** ✅ | The robot drives both floors and the ramp; the layered map is saved and two flat maps exported | At least 97% coverage, ramp included: done 31 Dec, 98.1% |
| **3. Nav2 per floor** ✅ | Load a flat map and drive to named places, turning in curves | 9 of 10 goals reached on each floor: done 31 Dec, 10 of 10 on each |
| **4. Between floors** ✅ | `go_to(place)`: Nav2 → ramp routine → switch map → Nav2, with a clear result | 9 of 10 trips between the floors, both directions: done 31 Dec, 10 of 10 |
| **5a. Skills** ✅ | `go_to`, `look`, `where_am_i`, `report`, `done`, `give_up`, called by a scripted fake brain | The scripted job runs from start to finish: done 31 Dec |
| **5b. Qwen, single steps** ✅ | Qwen replaces the script for one-step commands | It picks the right skill for a fixed list of test sentences: done 31 Dec, 30 of 30 |
| **5c. Qwen, full brain** ✅ | Multi-step jobs, such as "find the blue box" | 8 of 10 test jobs, including one with a blocked path. Counted as done 31 Dec by decision, after "find the blue box" passed; the other 9 jobs were not run |
| **6. Proper stance on the ramp and stairs** ✅ | A published policy that climbs without limping; no training | See "Phase 6 and 7 in detail" |
| **7. Arm** ✅ | `find`, `pick` and `place` as extra skills: front camera, known box size, inverse kinematics | See "Phase 6 and 7 in detail" |
| **8. Better driving** ✅ | Direct routes, smooth walking, and obstacles that are not in the map | See "Phase 8 in detail" |

Phases 1 to 4 need no AI model. A phase counts as done only when its test passes in the simulator, whatever was prepared for it beforehand.

**Order of work:** the map builder (1), the coverage check (2) and the skills and brain (5a, 5b) don't need a moving robot, so they are built in parallel, on recorded lidar data, the 3D model and scripted replies. The mapping run (2), Nav2 (3) and changing floors (4) are built and tested in Isaac Sim, one after the other.

### Phase 3 in detail: Nav2 on each floor (planned and done 31 Dec 2026)

**Goal:** give Nav2 the name of a place on the robot's own floor, and it plans a route on the flat map and drives there. Changing floors is phase 4.

| Step | What happens | Simulator | Passes when |
|---|---|---|---|
| **3.1 Stops** ✅ | Move the stops back | no | From 25 cm past every stop the robot can curve away (0.9 m radius) with at least 0.15 m to spare |
| **3.2 Routes only** ✅ | New Nav2 settings and launch file; Nav2 plans between all places of a floor, nothing drives | no | A route for all 30 pairs on the ground floor and 12 on the upper floor; no curve tighter than 0.8 m, always 0.10 m or more from the robot's outline to anything solid |
| **3.3 First drive** ✅ | `home` to `dock` and back, seen in RViz2 | yes | Arrives, no fall, at most 0.25 m beside the route |
| **3.4 Ground floor** ✅ | 10 goals in a row, including every place | yes | 9 of 10 reached |
| **3.5 Upper floor** ✅ | `drive_route.py` takes the robot up, then 10 goals in a row | yes | 9 of 10 reached |

**Reached** means: the robot's middle within 0.25 m and 20 degrees of the place, no fall, and nothing touched on the way. The test script measures this from `/odom` and the building's 3D model; Nav2's own "succeeded" doesn't count. One fall or one touch fails the whole step.

| Part of Nav2 | Choice | Why |
|---|---|---|
| Map | `maps/ground.yaml` or `maps/upper.yaml`; unknown floor is closed | Checked maps only |
| Position | From the simulator, as now | No SLAM yet |
| Route planner | Smac Hybrid-A*, forwards only ("Dubins"), curves of 0.8 m or wider | The robot falls when it turns on the spot. On the recorded drive it managed 0.5 to 0.6 m, so 0.8 m leaves room to correct |
| Route follower | Regulated Pure Pursuit, up to 0.5 m/s and 0.5 rad/s, turning on the spot and reversing off | Aims at a point on the route ahead and slows down in curves |
| When stuck | Wait, plan again, then report failure. No spinning, no backing up | Both are untested or unsafe with this walking policy |

**What changed on the way:** the stops moved back 0.8 to 0.9 m instead of 0.6 m, because the robot may stand 25 cm past a stop and must still get away. The two ramp stops moved as well. Every route now passes a point 1.2 m before the stop and ends straight, and Nav2 plans once per goal instead of all the time.

**Not in phase 3:** changing floors, and obstacles that are not in the map. Live obstacles come right after 3.5, because the brain's "blocked path" job needs them.

### Phase 6 and 7 in detail (planned 1 Jan 2027)

No training. No run of more than a few minutes, except the full test lists.

| Step | What happens | Passes when |
|---|---|---|
| **6.1 Search** ✅ | Published policies for ramps and stairs, for the Go2 or similar robots | Done: MoE-CTS (wty-yy, MIT), trained on stairs up to 25 cm and slopes up to 30 degrees |
| **6.2 Test field** ✅ | Convert the best two and measure their stance ON the slope and on 15 cm stairs, with the arm | Feet about 25 cm apart or more, feet clearly lifted, at most 1 of 24 falls on the ramp |
| **6.3 Warehouse** ✅ | The winner takes over the ramp | 10 of 10 trips between the floors, no fall |
| **7.1 Reach** ✅ | Inverse kinematics, and a hand that stands still at the rack | Hand within 3 cm, sways less than 1 cm, 4 of 4 places |
| **7.2 Eyes** ✅ | Boxes placed at random, turned and removed; the robot finds them from rack_G1 | At least 95% found, none reported that is gone, within 2 cm |
| **7.3 Walk in** ✅ | Look, remember, walk in facing the rack, stop where the arm can reach | 9 of 10 within 4 cm |
| **7.4 Pick** ✅ | Grip, lift, check that the box is really in the hand | 8 of 10 boxes at random places |
| **7.5 Place** ✅ (5 boxes, not 10) | Carry it away and put it down | 8 of 10 |
| **7.6 Changing scene** ✅ | Boxes moved or removed between looking and gripping | It notices: looks again, or says that the box is gone. Never claims a box it doesn't have |
| **7.7 Brain** ✅ | `pick` and `put_down` as skills for Qwen; finding is what `look` and `go_to` already do | "Bring the red box to the dock" |

**No cheating:** boxes are found with the camera only. Code outside the tests may not read `/truth`. What still comes from the simulator is the robot's own position (`/odom`), as in all phases before.

### Phase 8 in detail: direct, smooth and dynamic driving (planned 1 Jan 2027)

**Why:** the old walk could fall when turning on the spot, so Nav2 planned like a car without reverse gear. From the ramp to `rack_U1` that made 9.1 m and a full circle out of 2.4 m. The new walk on the floors turns on the spot without falling (0 of 32).

| Step | What happens | Passes when |
|---|---|---|
| **8.1 Direct** ✅ | Nav2 may plan corners; the robot turns towards its route on the spot, then walks. The ramp stays as it is | From the ramp to `rack_U1` under 3.5 m; 10 of 10 goals on each floor; no fall, also with a box in the gripper |
| **8.2 Smooth** ✅ | MPPI follows the route: it tries many short movements ahead and takes the best one, so the robot turns while walking | No stop on the way, faster than 8.1, 10 of 10 goals on each floor |
| **8.3 Dynamic** ✅ | The front camera's depth marks what is not in the map, and the route is planned again about once a second | Walks around a box put in its way; waits for or avoids something that moves; says so when the way is blocked |
| **8.4 Ramp** ✅ | No pause between floor and ramp | 10 of 10 trips between the floors, faster than 84 to 96 s |

**Limit:** the front camera sees only ahead, not what comes from the side or from behind.

**What changed on the way:**
- **Nav2 doesn't walk sideways.** With MPPI free to do so, the robot shuffled along like a crab, 46 degrees off its path. Sideways steps are only for the last 35 cm, where `travel.py` takes over from Nav2 and steps onto the place.
- **Commands came late.** The simulator took one message per frame from a queue of 10, so the robot obeyed commands up to half a second old. Fixed, and the robot reacts about twice as fast.
- **The walk ignores slow commands**, and can tip over at the edge of that. `scripts/lift_speed.py` makes them fast enough or zero.
- **Back and left at once makes it fall** when it then stops: a weak spot of the published walk. The simulator's command input turns that into first left, then back (`SafeToStop` in `go2_policy.py`).
- **When stuck**, `travel.py` forgets old obstacles, looks again, turns towards the new route and goes on. Every second try it first steps back half a metre the way it came.

---

## 12. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| The robot falls when it turns on the spot or stands after a stop | Falls in every phase | Turn in curves; keep stops short except for picking; if that isn't enough, try ANYmal-D |
| The D1 is only good for light boxes (0.5 kg) | Heavier boxes can't be picked | Boxes of 0.3 kg, short reach; for up to 2 kg a stronger arm, after testing the walking with it |
| Arm reach unbalances the body | Falls during picks | Short reach, light boxes, settle before grasping, check body tilt before `pick` |
| 8 GB VRAM too tight for scene + policy + cuMotion | Crashes, low FPS | Small scene, headless runs, brain on the processor, one simulator at a time, lidar only for mapping |
| Sim time vs wall clock again | Planners reject state | `/clock` + `use_sim_time` on every node from phase 0 |
| Brain picks nonsense | Wasted turns | Closed skill list, JSON schema, validation, turn limit |
| Ollama not answering | Brain unavailable | Fail fast, robot holds still |
| The 4B is too slow or too weak for multi-step jobs | Poor decisions, long waits | Measure both on the test jobs; the 8B on the Mac as fallback |
| Grounding inaccurate | Missed grasps | Ground truth first, VLM grounding later; depth + TF checks; retry `find` from another angle |
| Scope creep | Never finishes | Non-goals list above; one phase at a time |

---

## 13. What you'll learn (fundamentals per phase)

The point is understanding, not just a working demo. Let AI do the plumbing (launch files, configs, boilerplate), and keep the thinking for yourself.

| Phase | Concepts worth understanding properly |
|---|---|
| Walk | What an RL locomotion policy is, observation and action spaces, why `cmd_vel` is a clean interface |
| 1 | How a building is sliced into layers, why a flat map can't hold two floors, mapping vs SLAM |
| 2 | Coverage, what a lidar can and can't see, checking a map against the truth |
| 3 | Costmaps, planners vs controllers in Nav2, footprint and inflation, turning radius (Hybrid-A*) |
| 4 | State machines, handing over between controllers, map switching |
| 5 | Prompting for structured output, tool calling, why closed choices make small models reliable |
| Later | IK, motion planning, collision checking, camera intrinsics, TF |

**Rule:** never keep code you can't explain. If something's unclear, ask for a step-by-step explanation before moving on.

---

## 14. Open questions

1. ~~Which quadruped?~~ Go2.
2. ~~Which arm?~~ Unitree D1, put together by `scripts/build_robot.py`.
3. RGB-D on the body only, or a wrist camera too?
4. ~~Upgrade Isaac Sim?~~ Done: 6.2.0 is installed.
5. ~~Can the D1 reach boxes on the 0.7 m shelf?~~ Yes, close to the shelf: see 6.5. Earlier calculation: Calculated from the arm model, without collisions or load: facing the rack no (0.66 m needed, 0.62 m possible), standing side-on yes (0.49 m). It can't reach a box lying on the floor. To be tested in the simulator.
6. Does the robot stand safely long enough for a pick? It did for the arm test, but it sometimes tips after a turn.
7. Can the Mac stay on during your test sessions? (Only if the fallback is needed.)
8. How fast does the 4B answer on the processor, with and without a picture, while the simulator runs?

---

## 15. After this project

- **Fine-tune the brain** on the logged decisions if it keeps making the same mistakes.
- **Cosmos Reason 2 on Brev** as a physics-aware alternative brain, compared against Qwen.
- **The 5-robot warehouse:** copy the robot, add a task allocator above the brains, and run it on Brev.
- **Voice in, voice out:** speech-to-text for commands and spoken status updates.
- **Walking while manipulating:** only once everything else is solid.

---

## 16. References

- [Best local vision models 2026 (PromptQuorum)](https://www.promptquorum.com/power-local-llm/local-vision-models-llava-ollama-2026)
- [Which Ollama models support vision (PromptQuorum)](https://www.promptquorum.com/prompt-bites/which-ollama-models-support-vision)
- [Qwen3-VL 4B vs 8B (Codersera)](https://codersera.com/blog/qwen3-vl-4b-vs-qwen3-vl-8b-benchmarks-vram-guide/)
- [Qwen3-VL on GitHub](https://github.com/qwenlm/qwen3-vl)
- [Gemma image understanding (Google)](https://ai.google.dev/gemma/docs/capabilities/vision/image.md.txt)
- [Cosmos-Reason2-8B (Hugging Face)](https://huggingface.co/nvidia/Cosmos-Reason2-8B)
- [Cosmos Reason as a planner for manipulation (AY-Robots)](https://www.ay-robots.com/blog/en/cosmos-reason-as-a-planner-for-manipulation)
- [Ollama FAQ](https://docs.ollama.com/faq)
- [PCT planner: point cloud tomography](https://arxiv.org/abs/2403.07631), the idea behind the layered map
- [RAEM: multi-floor exploration with a quadruped](https://arxiv.org/abs/2608.25366)
- [TravExplorer: finding objects across floors with a Go2](https://arxiv.org/abs/2605.19958)
- [ODYSSEY: long tasks with a Go2 and an arm](https://arxiv.org/abs/2508.08240)
- [Tailscale pricing](https://tailscale.com/pricing?plan=personal)
