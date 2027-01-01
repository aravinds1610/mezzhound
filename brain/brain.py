"""The brain: reads your command and picks one skill at a time, until done or give_up.

  /usr/bin/python3 brain/brain.py "go to the racks upstairs" [--model qwen3-vl:4b-instruct] [--host http://127.0.0.1:11434]
  /usr/bin/python3 brain/brain.py --script brain/jobs/demo_script.yaml      (no model: a fixed list of calls)

The model (Ollama, on the processor) only chooses. The code checks every choice (skills.py) and carries it out (robot_skills.py).
Looking and deciding are two questions: the model first lists what a picture shows, and then decides from that text. Asked both at once,
it overlooked small things (the blue box at rack_U1).
Every turn is printed, and logged with its pictures in runs/brain/<date-time>/.
Exit code: 0 done, 1 error (such as no Ollama), 3 gave up (with --script also: a skill failed), 130 stopped with Ctrl+C.
"""
import argparse
import base64
import http.client
import io
import json
import re
import signal
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml
from PIL import Image

from skills import COLOURS, SkillResult, check_call, load_places, place_names

RUNS = Path(__file__).resolve().parent.parent / "runs/brain"
MODEL, HOST = "qwen3-vl:4b-instruct", "http://127.0.0.1:11434"
MAX_TURNS = 15
MODEL_TIME_LIMIT = 120.0          # seconds
CONNECT_TIME_LIMIT = 5.0          # seconds
STOP_TIME = 10.0                  # seconds a cancelled skill gets to stop
IMAGE_SIZE = 640                  # longest side of a picture sent to the model (px)
EXIT = {"done": 0, "error": 1, "gave_up": 3, "interrupted": 130}


class ModelError(Exception):
    pass


class ModelTimeout(ModelError):
    pass


class ScriptOver(Exception):
    pass


class SkillStuck(Exception):
    pass


class Stopped(Exception):
    """The person pressed Stop."""


# ---- what the model is told

def system_prompt(skills, places):
    skill_lines = "\n".join(f"- {s.name}({', '.join(s.args)}): {s.description}" for s in skills)
    floor_words = {"ground": "ground floor (downstairs)", "upper": "upper floor (upstairs)"}
    place_lines = "\n".join(f"{floor_words[floor]}: {', '.join(names)}" for floor, names in places.items())
    can = "It can walk and look, nothing else: it cannot pick up, carry, open or fly."
    hands = "Pick up, carry, bring, fetch, push, open: the robot has no hands. Call give_up at once, even if you know where the thing is."
    if any(s.name == "pick" for s in skills):
        can = "It can walk, look, and take ONE small coloured box at a time with its arm. It cannot open, push or fly."
        hands = ("To bring a small box: go_to the rack where it stands, pick its colour, go_to dock, put_down, then done. If you don't know its rack, search first. "
                 "The arm takes only small red, green, blue or yellow boxes from a rack, and puts them down only at dock. For any other thing or any other place to put it: give_up at once.")
    return f"""You control a robot dog in a warehouse with two floors. {can}
Each turn you choose ONE skill. Reply with one JSON object: {{"reason": "what you know and what is still missing, in one or two short sentences", "skill": ..., "args": {{...}}}}

Skills:
{skill_lines}

Places (use only these names):
{place_lines}
stairs_bottom and stairs_top are the two ends of the ramp between the floors.

Rules:
- go_to finds its own way between the floors: name the place where the robot should end up, not the ramp on the way there.
- Choose only the next step. When the history shows the command is carried out, call done.
- If the command needs something the robot cannot do, or a place that is not in the list, or has nothing to do with the robot, call give_up at once, without walking or looking.
- A name that only looks like one in the list, such as a rack number that does not exist, is not in the list. Never swap it for another place. Plain typing mistakes are fine.
- To find a thing, go to places and look at each. At a rack the camera faces its shelves.
- {hands}
- If the command is to find or see a thing, or go to it, and you know where it was seen, go there, or answer if that is all the person wants. If you don't know, search: go to places where you have not looked yet, and look. Not knowing where a thing is, is no reason to give up.
- A bin, crate or barrel is not a box.
- If the person asks something you already know ("where is", "what did you see"), or only tells you something, answer with report at once, without walking or looking. Then done.
- After look, the history lists what the picture shows ("I see"). Never claim what is not in those lists.
- If a skill fails, try another way at most twice, then give_up."""


def answer_schema(skills, places):
    """The shape the model's answer must have: one branch per skill, so skill and place names are closed lists.
    The reason comes first: with the skill first, the model chose before it had thought (\"it was seen at rack_U1, but ...\")."""
    branches = []
    for skill in skills:
        args = {name: {"type": "string", "enum": place_names(places)} if kind == "place" else {"type": "string", "enum": list(COLOURS)} if kind == "colour" else {"type": "string"}
                for name, kind in skill.args.items()}
        branches.append({"type": "object", "required": ["reason", "skill", "args"], "additionalProperties": False, "properties": {
            "reason": {"type": "string"},
            "skill": {"type": "string", "enum": [skill.name]},
            "args": {"type": "object", "properties": args, "required": list(args), "additionalProperties": False}}})
    return {"anyOf": branches}


SEE = ("This is what a robot's camera sees in a warehouse. List every separate object with its colour, its size (small or large) and where it is "
       "in the picture. Small objects matter most. Only what you really see.")
SEEN = {"type": "object", "required": ["objects"], "additionalProperties": False,
        "properties": {"objects": {"type": "array", "maxItems": 8, "items": {"type": "string"}}}}


def shrink(jpeg, limit=IMAGE_SIZE):
    picture = Image.open(io.BytesIO(jpeg))
    if max(picture.size) <= limit:
        return jpeg
    picture.thumbnail((limit, limit))
    out = io.BytesIO()
    picture.convert("RGB").save(out, "JPEG", quality=85)
    return out.getvalue()


class Memory:
    """What the robot saw at each place, in a file, so that it is still known in the next job. A new look replaces the old one."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.seen = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.seen = {}

    def saw(self, place, floor, text):
        self.seen[place] = {"floor": floor, "text": text, "time": time.strftime("%d %b %H:%M")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.seen, indent=1))

    def forget(self):
        self.seen = {}
        self.path.unlink(missing_ok=True)

    def lines(self):
        return [f"- {place} ({s['floor']} floor, {s['time']}): {short(s['text'].removeprefix('I see: '), 400)}" for place, s in self.seen.items()]


def messages_for(command, history, skills, places, turn, max_turns, here=None, memory=None, talk=()):
    """here: where the robot stands. memory: a Memory. talk: the last commands and answers, as (person, robot)."""
    text = ""
    if memory and memory.seen:
        text += "What you saw before (things may have been moved since):\n" + "\n".join(memory.lines()) + "\n\n"
    if talk:
        text += "Earlier in this conversation:\n" + "\n".join(f"- person: {short(a, 200)}\n  you: {short(b, 300)}" for a, b in talk) + "\n\n"
    text += f"Command: {command}\nHistory:\n" + ("\n".join(history) or "nothing yet")
    if here:
        text += f"\nYou are now {here}."
    text += f"\nTurn {turn} of {max_turns}. Choose the next skill."
    return [{"role": "system", "content": system_prompt(skills, places)}, {"role": "user", "content": text}]


SAME = [(r"\bcube\b", "box (cube)"), (r"\bcubes\b", "boxes (cubes)")]        # the model calls the small boxes cubes, people call them boxes


def what_it_sees(ask, image):
    """Asks the model only what is in the picture. Returns (text for the history, the reply as it came)."""
    reply = ask([{"role": "user", "content": SEE, "images": [base64.b64encode(shrink(image)).decode()]}], SEEN)
    try:
        objects = json.loads(reply)["objects"]
        text = "; ".join(map(str, objects)) or "nothing I can name"
        for word, name in SAME:
            text = re.sub(word, name, text)
        return "I see: " + text, reply
    except (ValueError, KeyError, TypeError):
        return "I could not make out what is in the picture", reply


# ---- who chooses: the model, or a script

def check_model_name(model):
    """On Ollama the plain names qwen3-vl:4b and :8b are the thinking versions, which are far too slow here."""
    name, _, tag = model.lower().split("/")[-1].partition(":")
    if name.startswith("qwen3-vl") and "instruct" not in tag:
        return f"{model} is the thinking version of Qwen3-VL (or may be). Give the full name, such as {MODEL}"
    return None


class Ollama:
    tries = 2                     # a wrong answer is sent back once
    sees = True                   # it can be asked what is in a picture

    def __init__(self, model, host, schema, time_limit=MODEL_TIME_LIMIT):
        self.model, self.schema, self.time_limit = model, schema, time_limit
        self.host = (host if "://" in host else "http://" + host).rstrip("/")
        self.web = urllib.request.build_opener(urllib.request.ProxyHandler({}))       # straight to Ollama, never through a proxy

    def __call__(self, messages, schema=None):
        body = {"model": self.model, "messages": messages, "stream": False, "format": schema or self.schema, "keep_alive": "30m",
                "options": {"temperature": 0, "num_gpu": 0, "num_predict": 256}}      # num_gpu 0: the graphics card is Isaac Sim's
        unreachable = f"cannot reach Ollama at {self.host}. Is it installed and running?  Try:  ollama serve"
        try:                                        # fail fast: an answer may take minutes, a connection may not
            address = urllib.parse.urlsplit(self.host)
            socket.create_connection((address.hostname, address.port or 80), CONNECT_TIME_LIMIT).close()
        except (OSError, ValueError) as error:
            raise ModelError(f"{unreachable}  ({error})")
        try:
            request = urllib.request.Request(self.host + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with self.web.open(request, timeout=self.time_limit) as response:
                reply = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace").strip()[:300]
            if error.code == 404:
                raise ModelError(f"Ollama does not have the model (HTTP 404: {detail}). Download it with:  ollama pull {self.model}")
            raise ModelError(f"Ollama answered HTTP {error.code}: {detail}")
        except (OSError, http.client.HTTPException, ValueError) as error:
            if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError):
                raise ModelTimeout(f"no answer from the model within {self.time_limit:g} s")
            raise ModelError(f"{unreachable}  ({error})")
        try:
            content = json.loads(reply)["message"]["content"]
        except (ValueError, KeyError, TypeError):
            content = None
        if not isinstance(content, str):
            raise ModelError(f"{self.host} did not answer like Ollama: {reply[:200]!r}")
        return content


class Script:
    """Stands in for the model: gives the calls of a YAML file one after the other."""
    tries = 1                     # a script cannot correct itself

    def __init__(self, calls):
        self.calls = list(calls)

    def __call__(self, messages):
        if not self.calls:
            raise ScriptOver
        return json.dumps(self.calls.pop(0))


class Paused:
    """Stops the simulator's time while the model thinks: told to stand, the robot drifts and can fall (Issue #20). Only in simulation."""

    def __init__(self, ask, pause):
        self.ask, self.pause, self.tries, self.sees = ask, pause, ask.tries, getattr(ask, "sees", False)

    def __call__(self, messages, *schema):
        try:
            if not self.pause(True):
                raise ModelError("the simulator does not answer /pause. Is scripts/run_sim.py running? (--no-pause goes on without)")
            return self.ask(messages, *schema)
        finally:
            self.pause(False)


class Stoppable:
    """Gives up waiting for the model as soon as `stopped` is set. The model's answer, if it still comes, is thrown away."""

    def __init__(self, ask, stopped):
        self.ask, self.stopped, self.tries, self.sees = ask, stopped, ask.tries, getattr(ask, "sees", False)

    def __call__(self, *question):
        came, answers = threading.Event(), []

        def work():
            try:
                answers.append((self.ask(*question), None))
            except Exception as error:
                answers.append((None, error))
            came.set()

        threading.Thread(target=work, daemon=True).start()
        while not came.wait(0.05):
            if self.stopped.is_set():
                raise Stopped
        reply, error = answers[0]
        if error:
            raise error
        return reply


def denies_a_place(call, places):
    """The model sometimes gives up because a place "is not in the list" that is in it. Returns what is wrong, or None."""
    text = f"{(call.get('args') or {}).get('reason', '')}"
    if call["skill"] != "give_up" or not re.search(r"\bnot\b[^.]*\b(valid|list|listed|exist|known|defined|recogni[sz]ed)\b|n't exist", text):
        return None
    for name in place_names(places):
        if re.search(rf"(?<!\w){name.replace('_', '[_ ]')}(?!\w)", text, re.IGNORECASE):
            return f"{name} is in the list of places, so the robot can go there"
    return None


def decide(ask, messages, skills, places, on_reply=lambda **_: None):
    """Ask for one call and check it. A wrong answer goes back with the error. Returns (call, None) or (None, error)."""
    for attempt in range(1, ask.tries + 1):
        start = time.monotonic()
        reply = ask(messages)
        try:
            call = json.loads(reply)
            error = check_call(call, skills, places) or (denies_a_place(call, places) if attempt < ask.tries else None)
        except ValueError:
            call, error = None, "the answer is not JSON"
        on_reply(attempt=attempt, reply=reply, error=error, seconds=round(time.monotonic() - start, 2))
        if not error:
            return call, None
        messages = messages + [{"role": "assistant", "content": reply},
                               {"role": "user", "content": f"That is not allowed: {error}. Reply again with one JSON object."}]
    return None, error


# ---- carrying out

FELL = "The robot has fallen and can't get up by itself. Put it back at home: \"Back to home\" on the chat page, or  ros2 service call /reset std_srvs/srv/Trigger"


def run_skill(skill, args, stopped=None):
    """Run a skill in its own thread, so that it can be cancelled: when it takes too long, on Ctrl+C or when `stopped` is set."""
    cancelled, finished, results = threading.Event(), threading.Event(), []

    def work():
        try:
            result = skill.function(cancelled=cancelled, **args)
            if not isinstance(result, SkillResult):
                result = SkillResult(False, f"{skill.name} returned no SkillResult")
        except Exception as error:
            result = SkillResult(False, f"{skill.name} crashed: {type(error).__name__}: {error}")
        results.append(result)
        finished.set()

    try:
        threading.Thread(target=work, daemon=True).start()
        end = time.monotonic() + skill.time_limit
        while time.monotonic() < end and not (stopped and stopped.is_set()):
            if finished.wait(min(0.05, skill.time_limit)):
                return results[0]
        cancelled.set()
        if not finished.wait(STOP_TIME):
            raise SkillStuck(f"{skill.name} did not stop when told to. Check the robot.")
        if stopped and stopped.is_set():
            raise Stopped
    except KeyboardInterrupt:
        cancelled.set()
        if not finished.wait(STOP_TIME):
            print(f"WARNING: {skill.name} did not stop when told to. Check the robot.", flush=True)
        raise
    return SkillResult(False, f"{skill.name} took longer than {skill.time_limit:g} s and was cancelled")


class Log:
    """One folder per run: log.jsonl (one JSON object per line) and the pictures."""

    def __init__(self, runs):
        name, number = time.strftime("%Y%m%d-%H%M%S"), 1
        while True:
            self.folder = Path(runs) / (name if number == 1 else f"{name}-{number}")
            try:
                self.folder.mkdir(parents=True)
                break
            except FileExistsError:
                number += 1
        self.file = open(self.folder / "log.jsonl", "w")

    def write(self, event, **fields):
        self.file.write(json.dumps({"event": event, "time": time.strftime("%H:%M:%S"), **fields}, default=str) + "\n")
        self.file.flush()

    def picture(self, name, jpeg):
        (self.folder / name).write_bytes(jpeg)
        return name


def describe(call):
    return f"{call['skill']}({', '.join(f'{k}={v}' for k, v in (call.get('args') or {}).items())})"


def short(text, length=160):
    text = " ".join(str(text).split())
    return text if len(text) <= length else text[:length - 3] + "..."


def run(command, ask, skills, places, log, max_turns=MAX_TURNS, stopped=None, here=None, memory=None, talk=()):
    """The loop. Returns (outcome, message, number of failed skills). Raises ModelError, KeyboardInterrupt and, when the event `stopped`
    is set, Stopped."""
    history, image_name, failed_before, repeats, failures = [], None, None, 0, 0

    def carry_out(turn, call, model_seconds):
        nonlocal failures
        skill = next(s for s in skills if s.name == call["skill"])
        start = time.monotonic()
        log.write("start", turn=turn, skill=skill.name, args=call.get("args") or {})
        result = run_skill(skill, call.get("args") or {}, stopped)
        took = round(time.monotonic() - start, 2)
        saved = log.picture(f"turn{turn:02d}.jpg", result.image) if result.image else None
        log.write("skill", turn=turn, skill=skill.name, args=call.get("args") or {}, reason=call.get("reason", ""),
                  success=result.success, message=result.message, data=result.data, image=saved, based_on=image_name, seconds=took)
        status = "ok" if result.success else "FAILED"
        if skill.ends:
            status = skill.ends
        else:
            failures += not result.success
        print(f"turn {turn:2d} | {short(describe(call), 80)} | {short(call.get('reason', ''), 60)!r} | "
              f"{status}: {short(result.message, 100)} | model {model_seconds:.1f} s, skill {took:.1f} s", flush=True)
        return skill, result, saved

    def stop(turn, reason):
        carry_out(turn, {"skill": "give_up", "args": {"reason": reason}, "reason": "stopped by the code"}, 0.0)
        return "gave_up", reason, failures

    for turn in range(1, max_turns + 1):
        messages = messages_for(command, history, skills, places, turn, max_turns, here, memory, talk)
        spent = []

        def note(**reply):
            spent.append(reply["seconds"])
            log.write("answer", turn=turn, prompt=messages[1]["content"], **reply)

        try:
            call, error = decide(ask, messages, skills, places, note)
        except ScriptOver:
            return stop(turn, "the script has no more calls")
        if error:
            return stop(turn, f"wrong answer, {ask.tries} time(s): {error}")
        try:
            skill, result, saved = carry_out(turn, call, sum(spent))
        except SkillStuck as stuck:                  # it may still be running: nothing else may start
            return "gave_up", str(stuck), failures + 1
        if skill.ends:
            return skill.ends, result.message, failures
        if result.data.get("fell"):                  # it can't get up: more tries are useless, and the person has to know at once
            return stop(turn, FELL)
        history.append(f"{turn}. {short(describe(call))} [your reason: {short(call.get('reason', ''), 100)}] -> "
                       f"{'ok' if result.success else 'FAILED'}: {short(result.message)}")
        image_name, here = saved, result.data.get("here", here)
        if result.image and getattr(ask, "sees", False):
            start = time.monotonic()
            seen, reply = what_it_sees(ask, result.image)
            took = round(time.monotonic() - start, 2)
            log.write("seen", turn=turn, image=saved, prompt=SEE, reply=reply, text=seen, seconds=took)
            history[-1] += f". {short(seen, 700)}"
            if memory is not None and result.data.get("at"):
                memory.saw(result.data["at"], result.data["floor"], seen)
            print(f"        | {short(seen, 300)} | model {took:.1f} s", flush=True)
        # the same call failing the same way (numbers such as ages do not make it different)
        failed = None if result.success else (describe(call), re.sub(r"\d+(\.\d+)?", "#", result.message))
        repeats = repeats + 1 if failed and failed == failed_before else 1
        failed_before = failed
        if failed and repeats == 2:
            history[-1] += " (This has now failed twice the same way. Do something else or give_up.)"
        if failed and repeats == 3:
            return stop(turn, f"{describe(call)} failed 3 times the same way: {result.message}")
    return stop(max_turns, f"turn limit of {max_turns} reached")


def main(argv=None, skills=None):
    """`skills` lets a test hand in its own; normally they come from robot_skills.py."""
    ap = argparse.ArgumentParser(description="Carry out a command, one skill at a time.")
    ap.add_argument("command", nargs="?", help='what the robot should do, such as "go to the dock"')
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--host", default=HOST, help="where Ollama listens")
    ap.add_argument("--arm", action="store_true", help="it may also pick boxes and put them down (needs ./run.sh --arm)")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--model-time-limit", type=float, default=MODEL_TIME_LIMIT, metavar="SECONDS")
    ap.add_argument("--no-pause", action="store_true", help="let the simulator go on while the model thinks")
    ap.add_argument("--script", type=Path, help="a YAML file with fixed calls, instead of the model")
    ap.add_argument("--runs", type=Path, default=RUNS, help="where the logs go")
    args = ap.parse_args(argv)
    signal.signal(signal.SIGINT, signal.default_int_handler)          # Ctrl+C, also when started in the background
    command = args.command
    if args.script:
        try:
            script = yaml.safe_load(args.script.read_text())
        except (OSError, yaml.YAMLError) as error:
            ap.error(f"cannot read the script: {error}")
        if not isinstance(script, dict) or not isinstance(script.get("calls"), list):
            ap.error(f"{args.script} needs a list named `calls`")
        command = command or script.get("command")
    else:
        problem = check_model_name(args.model)
        if problem:
            print("error:", problem, file=sys.stderr)
            return EXIT["error"]
    if not command:
        ap.error("say what the robot should do")

    places, robot = load_places(), None
    if skills is None:
        try:
            from robot_skills import Robot
        except ImportError as error:
            print(f"error: ROS 2 is missing ({error}). Run:  source /opt/ros/jazzy/setup.bash", file=sys.stderr)
            return EXIT["error"]
        robot = Robot(arm=args.arm)
        skills = robot.skills()
    ask = Script(script["calls"]) if args.script else Ollama(args.model, args.host, answer_schema(skills, places), args.model_time_limit)
    if robot and not args.script and not args.no_pause:
        ask = Paused(ask, robot.pause)
        robot.pause(False)                                            # an earlier run may have been stopped during a pause
    log = Log(args.runs)
    log.write("job", command=command, model=None if args.script else args.model, host=None if args.script else args.host,
              script=args.script, max_turns=args.max_turns, system_prompt=system_prompt(skills, places))
    print(f"command: {command}\nlog: {log.folder}", flush=True)
    start, outcome, message, failures = time.monotonic(), "error", "crashed", 0
    try:
        outcome, message, failures = run(command, ask, skills, places, log, args.max_turns, here=robot.here().get("here") if robot else None)
    except ModelError as error:
        message = str(error)
        print("error:", message, file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        outcome, message = "interrupted", "stopped with Ctrl+C"
    finally:
        log.write("end", outcome=outcome, message=message, failed_skills=failures, seconds=round(time.monotonic() - start, 1))
        if robot:
            robot.close()
    print(f"end: {outcome} ({failures} failed skills, {time.monotonic() - start:.1f} s): {short(message, 200)}", flush=True)
    if args.script and outcome == "done" and failures:                # a scripted job passes only if every step did
        return EXIT["gave_up"]
    return EXIT[outcome]


if __name__ == "__main__":
    sys.exit(main())
