# The brain

You type a command. A vision-language model picks **one skill at a time** from a fixed list. Tested code carries it out.
The model never steers the robot.

- **Looking and deciding are two questions.** After `look`, the model lists what it sees. It then decides from that text, and still knows it at the next rack. In the terminal every job starts with an empty memory; the chat page remembers (see below).
- **The simulator's time stands still while the model thinks**, because the robot drifts and can fall when it has to stand (Issue 20). `--no-pause` turns that off. A real robot can't do this.

| File | What it is |
|---|---|
| `skills.py` | The list of skills (`go_to`, `look`, `where_am_i`, `report`, `done`, `give_up`; with `--arm` also `pick` and `put_down`) and the check every choice passes |
| `robot_skills.py` | The ROS 2 side: camera picture and position. `go_to` drives over both floors with `scripts/travel.py` |
| `brain.py` | The loop: ask the model, check, run the skill, repeat |
| `chat.py` | A chat page in the browser: commands, pictures, what the model gets and answers, and a Stop button |
| `run_jobs.py` | Runs whole jobs with the robot in the simulator and checks each one |
| `watch.py` | Shows live what the model gets and answers. For a terminal of its own |
| `score.py` | How often the model picks the right first skill, without moving the robot |
| `jobs/` | `single_steps.yaml` (30 sentences), `single_steps_robot.yaml` (3 short jobs), `multi_step.yaml` (10 jobs), `arm.yaml` (4 jobs with the arm), `demo_script.yaml` (fixed calls, no model) |

## Install Ollama (once)
Ollama is the program that runs the model on your own computer. The official install command from ollama.com:

    curl -fsSL https://ollama.com/install.sh | sh       # asks for your password; starts Ollama as a background service
    ollama pull qwen3-vl:4b-instruct                    # downloads the model, 3.3 GB

Always write the full name: plain `qwen3-vl:4b` is the slow "thinking" version, and the scripts refuse it.
The scripts ask Ollama to use the processor only. After the first run, check that `ollama ps` says `100% CPU`,
and look in `nvidia-smi` that Ollama takes no graphics memory from the simulator.

## Run
In the project folder, with ROS 2 sourced. `look` and `where_am_i` need the simulator (`./run.sh`) in another terminal, `go_to` also needs
Nav2 (`ros2 launch launch/nav.launch.py`) in a third.

    /usr/bin/python3 brain/brain.py --script brain/jobs/demo_script.yaml   # no model needed
    /usr/bin/python3 brain/brain.py "where are you?"                       # with the model
    /usr/bin/python3 brain/run_jobs.py --only find_blue                    # a checked job; without --only: all 10
    /usr/bin/python3 brain/watch.py                                        # in another terminal: what the model gets and says
    /usr/bin/python3 brain/score.py                                        # no simulator needed
    /usr/bin/python3 -m pytest tests/test_brain.py                         # no simulator, no Ollama

### With the arm
Start the simulator with `./run.sh --arm` and add `--arm` to `brain.py`, `chat.py` or `run_jobs.py`. Qwen can then also pick up a small red, green, blue or yellow box at a rack
and put it down on the pallet at the dock: "bring the red box to the dock". How it finds and grips the box is in `scripts/pick.py`; Qwen only names the colour.

    /usr/bin/python3 brain/run_jobs.py --arm --jobs brain/jobs/arm.yaml

### The chat page
Once: install its packages into the project's own folder `.venv`, apart from ROS 2 and Isaac Sim.

    /usr/bin/python3 -m venv --system-site-packages .venv
    .venv/bin/pip install -r brain/requirements-chat.txt

Then, with the simulator and Nav2 running and ROS 2 sourced:

    .venv/bin/python brain/chat.py                       # opens http://127.0.0.1:7860, for this computer only
    .venv/bin/python -m pytest tests/test_chat.py        # its tests: no simulator, no Ollama

| Button | What it does |
|---|---|
| **Stop** | Stops at once, also while the model thinks |
| **Back to home** | Puts the robot back at `home` on its feet, such as after a fall. Only possible in simulation |
| **Forget** | Empties the robot's memory and the chat |

- **Memory:** the page remembers what the robot saw at each place (`runs/brain/memory.json`, also after a restart) and the last 4 commands.
- **The simulator is paused between two commands and stays paused when you close the page**, because the robot can't stand still by itself. To go on without the page, press Play in the simulator's window, or:

      ros2 service call /pause std_srvs/srv/SetBool '{data: false}'

- **After a fall** the job ends at once and the page asks you to press "Back to home".

### Without the page
Ctrl+C stops the job and cancels the running skill. Useful options: `--max-turns 15`, `--model-time-limit 120`
(seconds; raise it if the first answer times out), `--host http://ADDRESS:11434` (Ollama on another machine).

Exit code: 0 done, 1 error (such as no Ollama), 3 gave up (a script also: any step failed), 130 Ctrl+C.
Without Nav2, `go_to` fails and the demo script ends with 3.

## Read the output
One line per turn:

    turn  2 | go_to(location=dock) | 'ground floor, the dock' | FAILED: Nav2 is not running (launch/nav.launch.py) | model 0.0 s, skill 0.0 s
    turn    | what was chosen      | why (the model's words)  | result                                            | seconds

Each run also gets a folder `runs/brain/<date-time>/` with the pictures (`turn03.jpg`) and `log.jsonl`, one JSON object
per line. `event` says what the line is:

| `event` | Holds |
|---|---|
| `job` | command, model, the rules the model was given |
| `answer` | what the model was sent (`prompt`) and said (`reply`), why it was rejected (`error`), `seconds` |
| `seen` | the picture (`image`) and what the model saw in it (`text`) |
| `start` | a skill began |
| `skill` | skill, arguments, reason, `success`, `message`, `data`, picture taken (`image`), picture it was chosen from (`based_on`) |
| `end` | `outcome` (done, gave_up, error, interrupted) and the last message |

    grep '"event": "answer"' runs/brain/*/log.jsonl | grep -v '"error": null'     # every rejected answer

## Add a skill
Write its function and add one entry in `skill_list()` in `skills.py`. The loop, the prompt and the check follow.
