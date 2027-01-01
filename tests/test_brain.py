"""Tests for brain/, without Isaac Sim and without Ollama (a small server here answers like its /api/chat).

  source /opt/ros/jazzy/setup.bash; /usr/bin/python3 -m pytest tests/test_brain.py -v -s

The tests always run on ROS domain 44: go_to talks to Nav2, and on the simulator's domain it would move the real robot (it did once).
"""
import base64
import io
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from PIL import Image

os.environ["ROS_DOMAIN_ID"] = "44"            # before anything loads ROS

ROOT = Path(__file__).resolve().parent.parent
BRAIN = ROOT / "brain"
sys.path.insert(0, str(BRAIN))
import brain  # noqa: E402
import score  # noqa: E402
from skills import Skill, SkillResult, check_call, load_places, place_names, skill_list  # noqa: E402

LAYOUT = yaml.safe_load((ROOT / "config/layout.yaml").read_text())
NAMES = list(LAYOUT["ground"]["places"]) + list(LAYOUT["upper"]["places"])
PLACES = load_places()
NAMESPACE = f"brain_test_{os.getpid()}"


def jpeg(width=640, height=480):
    out = io.BytesIO()
    Image.new("RGB", (width, height), (20, 60, 200)).save(out, "JPEG")
    return out.getvalue()


def call(skill, why="test", /, **args):
    return {"skill": skill, "args": args, "reason": why}


GO = call("go_to", location="dock")
DONE = call("done", summary="finished")


def test_skills(ran, go_to=None, picture=None):
    """The skill list with stand-in functions that only write down what was run."""
    def walk(cancelled, location):
        ran.append(("go_to", location))
        return go_to(cancelled, location) if go_to else SkillResult(True, f"arrived at {location}")

    def look(cancelled):
        ran.append(("look",))
        return SkillResult(True, "new picture taken", image=picture or jpeg())

    def where(cancelled):
        ran.append(("where_am_i",))
        return SkillResult(True, "on the ground floor; the nearest place is home, 0.0 m away")

    return skill_list(walk, look, where)


test_skills.__test__ = False          # a helper, not a test


class FakeOllama:
    """Answers POST /api/chat. A reply: dict (a call) or str (the model's text), (status, body) as is, or a function of the request."""

    def __init__(self, *replies, delay=0.0):
        self.replies, self.requests, self.delay = list(replies), [], delay
        self.looks, self.sees = [], {"objects": ["small blue cube, centre"]}     # questions about a picture are kept apart
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                assert self.path == "/api/chat"
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                about_picture = request["format"] == brain.SEEN
                (fake.looks if about_picture else fake.requests).append(request)
                time.sleep(fake.delay)
                reply = fake.sees if about_picture else fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
                if callable(reply):
                    reply = reply(request)
                if isinstance(reply, tuple):
                    status, body = reply
                else:
                    content = reply if isinstance(reply, str) else json.dumps(reply)
                    status, body = 200, json.dumps({"model": request["model"], "message": {"role": "assistant", "content": content},
                                                    "done": True})
                try:
                    self.send_response(status)
                    self.end_headers()
                    self.wfile.write(body.encode())
                except OSError:      # the client gave up waiting
                    pass

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.host = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()


@pytest.fixture
def ollama():
    made = []

    def make(*replies, **options):
        made.append(FakeOllama(*replies, **options))
        return made[-1]

    yield make
    for fake in made:
        fake.server.shutdown()
        fake.server.server_close()


def read_log(runs):
    [folder] = list(Path(runs).iterdir())
    return folder, [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]


def events(log, kind):
    return [e for e in log if e["event"] == kind]


def go(tmp_path, *argv, skills=None, ran=None):
    """brain.main with its own log folder. Returns (exit code, log folder, log lines, skills that ran)."""
    ran = [] if ran is None else ran
    code = brain.main([*argv, "--runs", str(tmp_path / "runs")], skills=skills or test_skills(ran))
    folder, log = read_log(tmp_path / "runs")
    return code, folder, log, ran


def closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---- the check

@pytest.mark.parametrize("bad, words", [
    (["go_to"], "one JSON object"),
    ("look", "one JSON object"),
    ({}, "unknown skill None"),
    ({"skill": "fly", "args": {}}, "unknown skill 'fly'"),
    ({"skill": ["look"]}, "unknown skill"),
    ({"skill": "look", "args": {}, "location": "dock"}, "unknown field location"),
    ({"skill": "look", "args": []}, "args must be an object"),
    ({"skill": "go_to", "args": {}}, "needs the argument location"),
    ({"skill": "go_to"}, "needs the argument location"),
    ({"skill": "report", "args": {}}, "needs the argument text"),
    ({"skill": "go_to", "args": {"location": "dock", "speed": "fast"}}, "takes no argument speed"),
    ({"skill": "look", "args": {"location": "dock"}}, "takes no argument location"),
    ({"skill": "go_to", "args": {"place": "dock"}}, "needs the argument location"),
    ({"skill": "go_to", "args": {"location": 3}}, "must be a text"),
    ({"skill": "go_to", "args": {"location": None}}, "must be a text"),
    ({"skill": "report", "args": {"text": "  "}}, "must be a text"),
    ({"skill": "give_up", "args": {"reason": ["no"]}}, "must be a text"),
    ({"skill": "go_to", "args": {"location": "kitchen"}}, "unknown place 'kitchen'"),
    ({"skill": "go_to", "args": {"location": "Dock"}}, "unknown place 'Dock'"),
    ({"skill": "look", "reason": 5}, "reason must be a text"),
])
def test_check_rejects(bad, words):
    error = check_call(bad, test_skills([]), PLACES)
    print(bad, "->", error)
    assert error and words in error


def test_check_accepts():
    skills = test_skills([])
    for good in [GO, DONE, {"skill": "look"}, {"skill": "look", "args": None}, call("look"), call("where_am_i"),
                 call("report", text="hi"), call("give_up", reason="no"), *(call("go_to", location=n) for n in NAMES)]:
        assert check_call(good, skills, PLACES) is None, good


def test_schema_has_exactly_the_skills_and_places():
    skills = test_skills([])
    branches = brain.answer_schema(skills, PLACES)["anyOf"]
    assert [b["properties"]["skill"]["enum"] for b in branches] == [[n] for n in
                                                                    ["go_to", "look", "where_am_i", "report", "done", "give_up"]]
    assert branches[0]["properties"]["args"]["properties"]["location"]["enum"] == NAMES
    for skill, branch in zip(skills, branches):
        args = branch["properties"]["args"]
        assert set(args["properties"]) == set(args["required"]) == set(skill.args)
        assert args["additionalProperties"] is False and branch["additionalProperties"] is False
    prompt = brain.system_prompt(skills, PLACES)
    assert all(word in prompt for word in NAMES + [s.name for s in skills])
    print(f"system prompt: {len(prompt)} characters, places: {NAMES}")


def test_time_stands_still_only_while_the_model_thinks():
    did = []

    class Model:
        tries = 2

        def __call__(self, messages):
            did.append("think")
            if messages == "broken":
                raise brain.ModelTimeout("too slow")
            return "answer"

    ask = brain.Paused(Model(), lambda on: did.append(on) or True)
    assert ask("hello") == "answer" and ask.tries == 2 and did == [True, "think", False]
    did.clear()
    with pytest.raises(brain.ModelTimeout):
        ask("broken")
    assert did == [True, "think", False]                                  # it goes on also after an error
    did.clear()
    with pytest.raises(brain.ModelError, match="/pause"):
        brain.Paused(Model(), lambda on: False)("hello")
    assert did == []                                                      # no thinking while the robot could drift


def test_a_new_skill_needs_only_an_entry(tmp_path, ollama):
    found = []

    def find(cancelled, description):
        found.append(description)
        return SkillResult(True, "found it", image=jpeg())

    skills = test_skills([]) + [Skill("find", {"description": "text"}, "find an object", find)]
    fake = ollama(call("find", description="blue box"), DONE)
    code, *_ = go(tmp_path, "find the box", "--host", fake.host, skills=skills)
    assert code == 0 and found == ["blue box"]
    assert "find(description)" in fake.requests[0]["messages"][0]["content"]
    assert fake.requests[0]["format"]["anyOf"][-1]["properties"]["skill"]["enum"] == ["find"]
    assert len(fake.looks) == 1 and "I see: small blue box (cube), centre" in fake.requests[1]["messages"][1]["content"]


# ---- the loop

def test_scripted_demo_run(tmp_path, capsys):
    demo = BRAIN / "jobs/demo_script.yaml"
    code, folder, log, ran = go(tmp_path, "--script", str(demo))
    print(capsys.readouterr().out)
    calls = yaml.safe_load(demo.read_text())["calls"]
    assert code == 0
    assert [e["skill"] for e in events(log, "skill")] == [c["skill"] for c in calls]
    visited = [r[1] for r in ran if r[0] == "go_to"]
    assert set(visited) & set(LAYOUT["ground"]["places"]) and set(visited) & set(LAYOUT["upper"]["places"])
    assert len(list(folder.glob("turn*.jpg"))) == 3
    assert events(log, "end")[0]["outcome"] == "done"


def test_script_with_a_failed_skill_is_not_a_pass(tmp_path):
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"command": "x", "calls": [GO, DONE]}))
    skills = test_skills([], go_to=lambda c, location: SkillResult(False, "path blocked"))
    code, _, log, _ = go(tmp_path, "--script", str(tmp_path / "s.yaml"), skills=skills)
    assert code == 3 and events(log, "end")[0]["failed_skills"] == 1


def test_script_with_a_wrong_call_stops(tmp_path):
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"command": "x", "calls": [call("go_to", location="kitchen"), GO, DONE]}))
    code, _, log, ran = go(tmp_path, "--script", str(tmp_path / "s.yaml"))
    assert code == 3 and ran == []
    assert "unknown place 'kitchen'" in events(log, "end")[0]["message"]


def test_script_that_runs_out_gives_up(tmp_path):
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"command": "x", "calls": [GO]}))
    code, _, log, _ = go(tmp_path, "--script", str(tmp_path / "s.yaml"))
    assert code == 3 and "no more calls" in events(log, "end")[0]["message"]


def test_wrong_answer_then_right_one(tmp_path, ollama):
    fake = ollama(call("go_to", location="kitchen"), GO, DONE)
    code, _, log, ran = go(tmp_path, "go to the dock", "--host", fake.host)
    assert code == 0 and ran == [("go_to", "dock")]
    again = fake.requests[1]["messages"]
    assert [m["role"] for m in again] == ["system", "user", "assistant", "user"]
    assert "unknown place 'kitchen'" in again[-1]["content"] and "kitchen" in again[-2]["content"]
    assert [bool(e["error"]) for e in events(log, "answer")] == [True, False, False]


def test_two_wrong_answers_give_up(tmp_path, ollama):
    fake = ollama(call("fly"), "banana", GO)
    code, _, log, ran = go(tmp_path, "go to the dock", "--host", fake.host)
    assert code == 3 and len(fake.requests) == 2 and ran == []
    assert [e["skill"] for e in events(log, "skill")] == ["give_up"]
    assert "not JSON" in events(log, "end")[0]["message"]


def blocked(cancelled, location):
    return SkillResult(False, "path blocked")


def test_same_failure_three_times_stops(tmp_path, ollama):
    fake = ollama(GO)
    ran = []
    code, _, log, _ = go(tmp_path, "go to the dock", "--host", fake.host, skills=test_skills(ran, go_to=blocked))
    assert code == 3 and ran == [("go_to", "dock")] * 3
    told = ["failed twice the same way" in r["messages"][1]["content"] for r in fake.requests]
    assert told == [False, False, True]
    assert [e["skill"] for e in events(log, "skill")] == ["go_to"] * 3 + ["give_up"]


def test_a_fall_ends_the_job_at_once(tmp_path, ollama):
    ran = []
    skills = test_skills(ran, go_to=lambda c, location: SkillResult(False, "the robot fell", {"fell": True}))
    code, _, log, out = go(tmp_path, "go to the dock", "--host", ollama(GO).host, skills=skills)
    assert code == 3 and len(ran) == 1
    last = events(log, "skill")[-1]
    assert last["skill"] == "give_up" and "fallen" in last["message"] and "Put it back" in last["message"]


def test_numbers_in_the_message_do_not_make_a_failure_different(tmp_path, ollama):
    ages = iter([3.1, 4.25, 17.0])
    ran = []
    skills = test_skills(ran, go_to=lambda c, location: SkillResult(False, f"stuck after {next(ages)} s"))
    code, *_ = go(tmp_path, "x", "--host", ollama(GO).host, skills=skills)
    assert code == 3 and len(ran) == 3


def test_failures_that_are_not_in_a_row_do_not_stop(tmp_path, ollama):
    fake = ollama(GO, GO, call("look"), GO, GO, DONE)
    ran = []
    code, *_ = go(tmp_path, "x", "--host", fake.host, skills=test_skills(ran, go_to=blocked))
    assert code == 0 and len(ran) == 5


@pytest.mark.parametrize("limit", [None, 3])
def test_turn_limit(tmp_path, ollama, limit):
    fake = ollama(call("look"))
    code, _, log, ran = go(tmp_path, "keep looking", "--host", fake.host, *(["--max-turns", str(limit)] if limit else []))
    assert code == 3 and len(ran) == len(fake.requests) == (limit or 15)
    assert "turn limit" in events(log, "end")[0]["message"]


def test_model_time_limit(tmp_path, ollama, capsys):
    fake = ollama(GO, delay=1.5)
    start = time.monotonic()
    code, _, log, ran = go(tmp_path, "x", "--host", fake.host, "--model-time-limit", "0.3")
    assert code == 1 and ran == [] and time.monotonic() - start < 1.4
    assert "no answer from the model within 0.3 s" in capsys.readouterr().err


def test_skill_time_limit_cancels(tmp_path, ollama):
    seen = []

    def slow(cancelled, location):
        seen.append(cancelled.wait(20))
        return SkillResult(True, "arrived")

    skills = [replace(s, time_limit=0.2) if s.name == "go_to" else s for s in test_skills([], go_to=slow)]
    code, _, log, _ = go(tmp_path, "x", "--host", ollama(GO, DONE).host, skills=skills)
    first = events(log, "skill")[0]
    assert seen == [True] and code == 0
    assert not first["success"] and "took longer than 0.2 s" in first["message"]


def test_a_skill_that_will_not_stop_ends_everything(tmp_path, ollama, monkeypatch):
    monkeypatch.setattr(brain, "STOP_TIME", 0.2)
    release = threading.Event()

    def stubborn(cancelled, location):
        release.wait(20)
        return SkillResult(True, "arrived")

    fake = ollama(GO)
    ran = []
    skills = [replace(s, time_limit=0.2) if s.name == "go_to" else s for s in test_skills(ran, go_to=stubborn)]
    code, _, log, _ = go(tmp_path, "x", "--host", fake.host, skills=skills)
    release.set()
    assert code == 3 and len(fake.requests) == 1 and ran == [("go_to", "dock")]
    assert "did not stop" in events(log, "end")[0]["message"]


def test_a_crashing_skill_is_a_failure(tmp_path, ollama):
    def crash(cancelled, location):
        raise RuntimeError("boom")

    code, _, log, _ = go(tmp_path, "x", "--host", ollama(GO, DONE).host, skills=test_skills([], go_to=crash))
    assert code == 0 and "crashed: RuntimeError: boom" in events(log, "skill")[0]["message"]


# ---- Ollama

def test_ollama_not_running(tmp_path):
    """The real command line, with the real robot skills."""
    done = subprocess.run([sys.executable, str(BRAIN / "brain.py"), "go to the dock", "--no-pause", "--host", f"http://127.0.0.1:{closed_port()}",
                           "--runs", str(tmp_path)], capture_output=True, text=True, timeout=30)
    print(done.stderr)
    assert done.returncode == 1 and "cannot reach Ollama" in done.stderr and "Traceback" not in done.stderr
    _, log = read_log(tmp_path)
    assert not events(log, "start") and events(log, "end")[0]["outcome"] == "error"


@pytest.mark.parametrize("reply, words", [
    ((200, "<html>hello</html>"), "did not answer like Ollama"),
    ((200, '{"something": "else"}'), "did not answer like Ollama"),
    ((200, "[1, 2]"), "did not answer like Ollama"),
    ((200, '{"message": {"content": null}}'), "did not answer like Ollama"),
    ((404, '{"error": "model \\"qwen3-vl:4b-instruct\\" not found, try pulling it first"}'), "ollama pull qwen3-vl:4b-instruct"),
    ((500, '{"error": "llama runner process has terminated"}'), "HTTP 500: {\"error\": \"llama runner"),
])
def test_ollama_answers_badly(tmp_path, ollama, capsys, reply, words):
    code, _, log, ran = go(tmp_path, "x", "--host", ollama(reply).host)
    error = capsys.readouterr().err
    print(error)
    assert code == 1 and ran == [] and words in error and words in events(log, "end")[0]["message"]


@pytest.mark.parametrize("model", ["qwen3-vl:4b", "qwen3-vl:8b", "qwen3-vl", "qwen3-vl:latest", "qwen3-vl:4b-thinking",
                                   "registry.ollama.ai/library/qwen3-vl:4b"])
def test_thinking_models_refused(tmp_path, ollama, capsys, model):
    fake = ollama(GO)
    assert brain.main(["x", "--model", model, "--host", fake.host, "--runs", str(tmp_path)], skills=test_skills([])) == 1
    assert score.main(["--model", model, "--host", fake.host, "--runs", str(tmp_path)]) == 1
    assert fake.requests == [] and "qwen3-vl:4b-instruct" in capsys.readouterr().err


def test_instruct_and_other_models_allowed():
    for model in ["qwen3-vl:4b-instruct", "qwen3-vl:8b-instruct", "qwen3-vl:4b-instruct-q4_K_M", "gemma4:12b"]:
        assert brain.check_model_name(model) is None


def test_what_is_sent(tmp_path, ollama):
    fake = ollama(call("where_am_i"), call("look"), call("report", "I see blue", text="blue"), DONE)
    code, _, log, _ = go(tmp_path, "look and report", "--host", fake.host, skills=test_skills([], picture=jpeg(1280, 960)))
    assert code == 0
    for request in fake.requests:
        assert request["options"] == {"temperature": 0, "num_gpu": 0, "num_predict": 256}
        assert request["stream"] is False and request["keep_alive"] == "30m" and request["model"] == "qwen3-vl:4b-instruct"
        assert request["format"] == brain.answer_schema(test_skills([]), PLACES)
        assert [m["role"] for m in request["messages"]] == ["system", "user"]
    sent = [r["messages"][1].get("images") for r in fake.requests]
    assert not any(sent) and len(fake.looks) == 1                         # the picture goes with its own question only
    [question] = fake.looks[0]["messages"]
    size = Image.open(io.BytesIO(base64.b64decode(question["images"][0]))).size
    assert question["content"] == brain.SEE and fake.looks[0]["options"]["num_gpu"] == 0
    last = fake.requests[-1]["messages"][1]["content"]
    print(f"picture sent at {size}; last prompt:\n{last}")
    assert size == (640, 480)
    assert "Command: look and report" in last and "3. report(text=blue) [your reason: I see blue] -> ok" in last
    assert "2. look()" in last and "I see: small blue box (cube), centre" in last       # still known two turns later
    [seen] = events(log, "seen")
    assert seen["image"] == "turn02.jpg" and seen["turn"] == 2


def test_a_picture_the_model_cannot_describe(tmp_path, ollama):
    fake = ollama(call("look"), DONE)
    fake.sees = "no json"
    code, _, log, _ = go(tmp_path, "look", "--host", fake.host)
    assert code == 0 and "could not make out" in fake.requests[1]["messages"][1]["content"]


def test_ollama_that_disappears_during_a_job(tmp_path, ollama):
    fake = ollama(GO)

    def walk_and_kill(cancelled, location):
        fake.server.shutdown()
        fake.server.server_close()
        return SkillResult(True, "arrived")

    ran = []
    code, _, log, _ = go(tmp_path, "x", "--host", fake.host, skills=test_skills(ran, go_to=walk_and_kill))
    assert code == 1 and ran == [("go_to", "dock")] and "cannot reach Ollama" in events(log, "end")[0]["message"]


def test_a_machine_that_does_not_answer_fails_fast(tmp_path, monkeypatch, capsys):
    waited = []

    def off(address, timeout=None, *_):
        waited.append(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(brain.socket, "create_connection", off)
    code, _, _, ran = go(tmp_path, "x", "--host", "100.64.0.1:11434")
    assert code == 1 and ran == [] and waited == [5.0]
    assert "cannot reach Ollama at http://100.64.0.1:11434" in capsys.readouterr().err


# ---- the log, and Ctrl+C

def test_log_is_complete(tmp_path, ollama):
    fake = ollama(call("look", "see"), GO, DONE)
    code, folder, log, _ = go(tmp_path, "look then dock", "--host", fake.host)
    assert [e["event"] for e in log] == ["job", "answer", "start", "skill", "seen", "answer", "start", "skill", "answer", "start", "skill", "end"]
    job, end = log[0], log[-1]
    assert job["command"] == "look then dock" and job["model"] and job["system_prompt"] and job["max_turns"] == 15
    for e in events(log, "skill"):
        assert set(e) >= {"turn", "skill", "args", "reason", "success", "message", "data", "image", "based_on", "seconds", "time"}
    for e in events(log, "answer"):
        assert set(e) >= {"turn", "attempt", "prompt", "reply", "error", "seconds"}
    first, second = events(log, "skill")[:2]
    assert first["image"] == "turn01.jpg" and (folder / "turn01.jpg").read_bytes() == jpeg()
    assert second["based_on"] == "turn01.jpg"
    assert end["outcome"] == "done" and end["failed_skills"] == 0
    print("\n".join(json.dumps(e) for e in events(log, "skill")))


CHILD = """
import os, sys
sys.path.insert(0, {brain!r})
import rclpy
import brain
from skills import SkillResult, skill_list

def slow(*args):                       # (cancelled, location) here, (location, cancelled) for Robot(go_to=...)
    cancelled = next(a for a in args if hasattr(a, "is_set"))
    print("WALKING", flush=True)
    cancelled.wait(30)
    ros = rclpy.ok()                   # phase 4 has to stop Nav2 over ROS at this moment
    open({marker!r}, "w").write(f"cancelled={{cancelled.is_set()}} ros={{ros}}")
    return SkillResult(False, "cancelled")

robot = None
if {real}:
    from robot_skills import Robot
    robot = Robot(go_to=slow, namespace={namespace!r})
    skills = robot.skills()
else:
    skills = skill_list(lambda cancelled, location: slow(cancelled, location), None, None)
code = brain.main(sys.argv[1:], skills=skills)
if robot:
    robot.close()
sys.exit(code)
"""


@pytest.mark.parametrize("real_robot", [False, True])
def test_ctrl_c_cancels_the_running_skill(tmp_path, real_robot):
    marker, runs = tmp_path / "marker", tmp_path / "runs"
    (tmp_path / "child.py").write_text(CHILD.format(brain=str(BRAIN), marker=str(marker), real=real_robot, namespace=NAMESPACE))
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"command": "x", "calls": [GO, GO, DONE]}))
    child = subprocess.Popen([sys.executable, str(tmp_path / "child.py"), "--script", str(tmp_path / "s.yaml"), "--runs", str(runs)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    watchdog = threading.Timer(20, child.kill)
    watchdog.start()
    output = ""
    while "WALKING" not in output:
        line = child.stdout.readline()
        assert line, output
        output += line
    time.sleep(0.3)
    child.send_signal(signal.SIGINT)
    output += child.communicate(timeout=20)[0]
    watchdog.cancel()
    print(output)
    assert child.returncode == 130 and "Traceback" not in output
    assert marker.read_text() == f"cancelled=True ros={real_robot}"     # ROS only runs with the real robot skills
    _, log = read_log(runs)
    assert len(events(log, "start")) == 1 and events(log, "end")[0]["outcome"] == "interrupted"


# ---- the job files

def load(name):
    return yaml.safe_load((BRAIN / "jobs" / name).read_text())


def test_single_steps_file():
    sentences, skills = load("single_steps.yaml"), test_skills([])
    assert len(sentences) == 30 and len({s["say"] for s in sentences}) == 30
    for sentence in sentences:
        assert sentence["accept"], sentence
        for accepted in sentence["accept"]:
            skill = next(s for s in skills if s.name == accepted["skill"])
            args = accepted.get("args", {})
            assert set(args) <= set(skill.args), sentence
            assert all(n in args for n, kind in skill.args.items() if kind == "place"), sentence
            full = {name: args.get(name, "some text") for name in skill.args}
            assert check_call({"skill": skill.name, "args": full}, skills, PLACES) is None, sentence
    stay = [s for s in sentences if all(a["skill"] in ("give_up", "report") for a in s["accept"])]
    two = [s for s in sentences if len(s["accept"]) > 1 and all(a["skill"] == "go_to" for a in s["accept"])]
    print(f"{len(sentences)} sentences, {len(stay)} about things to refuse or only answer, {len(two)} with several places")
    assert len([s for s in stay if any(a["skill"] == "give_up" for a in s["accept"])]) >= 5


def test_multi_step_file():
    jobs = load("multi_step.yaml")
    assert len(jobs) == 10 and len({j["name"] for j in jobs}) == 10
    for job in jobs:
        check = job["check"]
        assert job["command"] and set(check) <= {"tried", "visited", "looked_at", "said", "ends"}, job
        for name in job.get("blocked", []) + check.get("tried", []) + check.get("visited", []) + check.get("looked_at", []):
            assert name in NAMES, (job["name"], name)
        assert check["ends"] in ("done", "give_up")
        assert not set(job.get("blocked", [])) & set(check.get("visited", []) + check.get("looked_at", []))
        assert score.job_passed(check, []), job["name"]                        # doing nothing never passes
    assert any("find the blue box" == j["command"] for j in jobs) and any(j.get("blocked") for j in jobs)


def test_demo_script_file():
    for entry in load("demo_script.yaml")["calls"]:
        assert check_call(entry, test_skills([]), PLACES) is None, entry


def record(skill, success=True, **args):
    return {"skill": skill, "args": args, "success": success}


def test_job_checks():
    jobs = {j["name"]: j["check"] for j in load("multi_step.yaml")}
    blue = [record("go_to", location="rack_U1"), record("look"), record("report", text="I see a Blue box."),
            record("done", summary="ok")]
    assert score.job_passed(jobs["find_blue"], blue) == []
    assert score.job_passed(jobs["find_blue"], blue[1:])                                     # never went there
    assert score.job_passed(jobs["find_blue"], [record("go_to", False, location="rack_U1")] + blue[1:])   # did not get there
    assert score.job_passed(jobs["find_blue"], blue[:1] + blue[2:])                          # did not look
    assert score.job_passed(jobs["find_blue"], blue[:2] + blue[3:])                          # did not say blue
    dock_first = [record("go_to", location="dock"), record("go_to", location="rack_U2"), record("done", summary="ok")]
    assert score.job_passed(jobs["upstairs_and_back"], dock_first)                           # wrong order
    detour = [record("go_to", False, location="rack_U1"), record("go_to", location="rack_U2"), record("look"),
              record("done", summary="rack_U1 was blocked, U2 has a yellow box")]
    assert score.job_passed(jobs["blocked_path"], detour) == []
    assert score.job_passed(jobs["colour_on_g1"], [record("go_to", location="rack_G1"), record("look"),
                                                   record("done", summary="I am tired")])     # "red" inside a word


# ---- score.py

def test_score(tmp_path, ollama, capsys):
    accepted = {s["say"]: s["accept"][0] for s in load("single_steps.yaml")}

    def answer(request):
        say = request["messages"][1]["content"].split("\n")[0].removeprefix("Command: ")
        want = accepted[say]
        if say == "go home":
            return call("look")                                   # one deliberate mistake
        args = {"report": {"text": "x"}, "done": {"summary": "x"}, "give_up": {"reason": "x"}}.get(want["skill"], {})
        return {"skill": want["skill"], "args": want.get("args", args), "reason": "x"}

    fake = ollama(answer)
    assert score.main(["--host", fake.host, "--runs", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    print(printed)
    assert printed.count("PASS") == 29 and printed.count("FAIL") == 1 and "total: 29 of 30 passed" in printed
    assert "median" in printed and "slowest" in printed
    [saved] = tmp_path.glob("score-*.json")
    data = json.loads(saved.read_text())
    assert data["passed"] == 29 and data["total"] == 30 and len(data["results"]) == 30 and data["slowest_seconds"] >= 0
    assert len(fake.requests) == 31 and all("images" not in r["messages"][1] for r in fake.requests)


def test_an_answer_without_args_can_be_scored():
    assert score.matches({"skill": "look"}, [{"skill": "look"}])
    assert not score.matches({"skill": "go_to"}, [{"skill": "go_to", "args": {"location": "dock"}}])


def test_score_without_ollama(tmp_path, capsys):
    assert score.main(["--host", f"http://127.0.0.1:{closed_port()}", "--runs", str(tmp_path)]) == 1
    assert "cannot reach Ollama" in capsys.readouterr().err and not list(tmp_path.iterdir())


# ---- the ROS side

class FakeTopics:
    """Publishes /odom with a simulator time that runs while `running`, and camera pictures when asked."""

    def __init__(self):
        import rclpy
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image as RosImage
        self.Odometry, self.Image = Odometry, RosImage
        self.node = rclpy.create_node("fake_topics", namespace=NAMESPACE)
        self.odom = self.node.create_publisher(Odometry, "odom", 10)
        self.camera = self.node.create_publisher(RosImage, "front_cam/image_raw", 10)
        self.turned = (0.0, 0.0, 0.0, 1.0)
        self.time, self.position, self.running, self.alive = 100.0, (-2.0, -2.0, 0.335), False, True
        self.thread = threading.Thread(target=self.tick, daemon=True)
        self.thread.start()

    def stamp(self, message):
        message.header.stamp.sec, message.header.stamp.nanosec = int(self.time), int(self.time % 1 * 1e9)

    def tick(self):
        while self.alive:
            if self.running:
                self.time += 0.05
                message = self.Odometry()
                self.stamp(message)
                p = message.pose.pose.position
                p.x, p.y, p.z = map(float, self.position)
                o = message.pose.pose.orientation
                o.x, o.y, o.z, o.w = self.turned
                self.odom.publish(message)
            time.sleep(0.05)

    def picture(self):
        message = self.Image(height=480, width=640, encoding="rgb8", step=640 * 3)
        message.data = bytes((200, 30, 10)) * (640 * 480)      # red
        self.stamp(message)
        self.camera.publish(message)


@pytest.fixture
def ros():
    robot_skills = pytest.importorskip("robot_skills", reason="needs: source /opt/ros/jazzy/setup.bash")
    robot = robot_skills.Robot(namespace=NAMESPACE)
    robot.wait = 0.5
    fake = FakeTopics()
    end = time.monotonic() + 5
    while (not fake.odom.get_subscription_count() or not fake.camera.get_subscription_count()) and time.monotonic() < end:
        time.sleep(0.05)
    yield robot, fake
    fake.alive = False
    fake.thread.join()
    fake.node.destroy_node()
    robot.close()


def until(condition, seconds=3.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.02)


def test_look_and_where_without_anything(ros):
    robot, fake = ros
    never = threading.Event()
    look, where = robot.look(never), robot.where_am_i(never)
    print(look.message, "|", where.message)
    assert not look.success and "no camera image" in look.message and look.image is None
    assert not where.success and "no position yet" in where.message
    fake.running = True
    until(lambda: robot.odom)
    look = robot.look(never)
    print(look.message)
    assert not look.success and "nothing has arrived" in look.message


def test_look_fresh_old_stopped_restarted(ros):
    robot, fake = ros
    never = threading.Event()
    fake.running = True
    until(lambda: robot.odom)
    fake.picture()
    good = robot.look(never)
    print("fresh:", good.message, good.data)
    assert good.success and good.data["age"] < 2
    red, green, blue = Image.open(io.BytesIO(good.image)).convert("RGB").getpixel((320, 240))
    assert red > 150 and green < 80 and blue < 80

    fake.time += 5                                   # the camera stops while the simulator goes on
    until(lambda: robot.odom[0].header.stamp.sec >= 105)
    old = robot.look(never)
    print("old:", old.message)
    assert not old.success and "too old (5" in old.message and old.image is None

    fake.picture()                                   # a new one is fine again
    until(lambda: robot.look(never).success)

    fake.running = False                             # simulator time stands still, so the picture's age does not grow
    time.sleep(2.3)
    stopped = robot.look(never)
    where = robot.where_am_i(never)
    print("stopped:", stopped.message, "|", where.message)
    assert not stopped.success and "simulator is stopped" in stopped.message
    assert where.success and "last known position" in where.message

    fake.time, fake.running = 1.0, True              # started again: its time begins at 0
    until(lambda: robot.odom[0].header.stamp.sec < 50)
    restarted = robot.look(never)
    print("restarted:", restarted.message)
    assert not restarted.success and "before the simulator was restarted" in restarted.message


def test_look_waits_for_the_first_picture(ros):
    robot, fake = ros
    robot.wait, fake.running = 3.0, True
    threading.Timer(0.5, fake.picture).start()
    assert robot.look(threading.Event()).success


@pytest.mark.parametrize("position, floor, place, distance", [
    ((-2.0, -2.0, 0.335), "ground", "home", 0.0),
    ((-5.0, -7.4, 0.30), "ground", "dock", 0.6),
    ((5.4, 12.4, 0.40), "ground", "rack_G2", 0.0),
    ((5.4, 12.4, 3.635), "upper", "rack_U2", 0.0),          # the same spot, one floor up
    ((3.25, 6.0, 3.55), "upper", "stairs_top", 0.25),
    ((-1.0, 4.75, 0.9), "ramp", "stairs_bottom", 4.25),
    ((-5.75, 5.5, 1.985), "ramp", "stairs_top", 9.03),      # the landing, 1.65 m up
])
def test_where_am_i(ros, position, floor, place, distance):
    robot, fake = ros
    fake.position, fake.running = position, True
    until(lambda: robot.odom and abs(robot.odom[0].pose.pose.position.z - position[2]) < 1e-6)
    result = robot.where_am_i(threading.Event())
    print(position, "->", result.message)
    assert result.success and (result.data["floor"], result.data["place"]) == (floor, place)
    assert result.data["distance"] == pytest.approx(distance, abs=0.02)


def test_where_am_i_right_after_a_pause(ros):
    robot, fake = ros
    robot.wait, fake.running = 3.0, True
    until(lambda: robot.odom)
    fake.running = False
    time.sleep(2.3)
    threading.Timer(0.5, lambda: setattr(fake, "running", True)).start()
    assert "stopped" not in robot.where_am_i(threading.Event()).message


def test_it_knows_when_it_lies_on_the_ground(ros):
    robot, fake = ros
    assert not robot.fell()
    fake.running = True
    until(lambda: robot.odom)
    assert not robot.fell()
    fake.turned = (0.7, 0.0, 0.0, 0.714)                    # on its side
    until(robot.fell)
    robot.go_to_function = lambda name, cancelled: SkillResult(False, "the robot fell")
    assert robot.go_to(threading.Event(), "dock").data["fell"]


def test_go_to_without_simulator(tmp_path, ros):
    robot, _ = ros
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"command": "x", "calls": [GO, DONE]}))
    code, _, log, _ = go(tmp_path, "--script", str(tmp_path / "s.yaml"), skills=robot.skills())
    assert code == 3 and events(log, "skill")[0]["message"] == "no /odom: is the simulator running?"


def test_go_to_is_handed_in(ros):
    robot, _ = ros
    robot.go_to_function = lambda name, cancelled: SkillResult(True, f"at {name}")
    go_to = next(s for s in robot.skills() if s.name == "go_to")
    assert brain.run_skill(go_to, {"location": "dock"}).message == "at dock"


@pytest.mark.parametrize("reason, wrong", [
    ("The term 'home' is not a valid place in the warehouse list and cannot be navigated to.", True),
    ("rack U1 is not in the list", True),
    ("rack U5 does not exist in the list of valid places", False),
    ("There is no 'third floor'; only ground and upper floor exist.", False),
    ("The robot cannot pick up things, so nothing can be brought to the dock.", False),
])
def test_a_place_that_exists_cannot_be_denied(tmp_path, ollama, reason, wrong):
    fake = ollama(call("give_up", reason=reason), GO, DONE)
    code, _, log, ran = go(tmp_path, "x", "--host", fake.host)
    assert bool(events(log, "answer")[0]["error"]) == wrong and (ran == [("go_to", "dock")]) == wrong


# ---- the arm (only with --arm)

class FakeArm:
    def __init__(self):
        self.asked = []

    def pick(self, colour, cancelled):
        self.asked.append(("pick", colour))
        return SkillResult(True, f"I have the {colour} box in my gripper")

    def put_down(self, at, cancelled):
        self.asked.append(("put_down", at))
        return SkillResult(True, "I have put the box down")


def test_arm_skills_only_when_there_is_an_arm():
    never = lambda **_: None
    without, with_arm = skill_list(never, never, never), skill_list(never, never, never, never, never)
    assert [s.name for s in with_arm if s not in without] and {s.name for s in with_arm} - {s.name for s in without} == {"pick", "put_down"}
    assert "no hands" in brain.system_prompt(without, PLACES) and "put_down" not in brain.system_prompt(without, PLACES)
    prompt = brain.system_prompt(with_arm, PLACES)
    assert "no hands" not in prompt and "cannot pick up" not in prompt and "put_down" in prompt
    branch = next(b for b in brain.answer_schema(with_arm, PLACES)["anyOf"] if b["properties"]["skill"]["enum"] == ["pick"])
    assert branch["properties"]["args"]["properties"]["colour"]["enum"] == ["red", "green", "blue", "yellow"]
    assert check_call(call("pick", colour="red"), with_arm, PLACES) is None and check_call(call("put_down"), with_arm, PLACES) is None
    assert "unknown colour" in check_call(call("pick", colour="pink"), with_arm, PLACES)
    assert "unknown skill" in check_call(call("pick", colour="red"), without, PLACES)


def test_where_or_lies_arm_gets_the_place(ros):
    robot, fake = ros
    robot.arm = arm = FakeArm()
    skills = {s.name: s for s in robot.skills()}
    fake.position, fake.running = (-5.0, -6.8, 0.335), True
    until(lambda: robot.odom is not None and robot.here()["at"] == "dock")
    assert skills["pick"].function(cancelled=threading.Event(), colour="red").data["at"] == "dock"
    assert skills["put_down"].function(cancelled=threading.Event()).success
    fake.position = (0.5, 0.5, 0.335)
    until(lambda: robot.here()["at"] is None)
    skills["put_down"].function(cancelled=threading.Event())
    assert arm.asked == [("pick", "red"), ("put_down", "dock"), ("put_down", None)]
