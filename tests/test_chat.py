"""The chat page's logic, without simulator, Ollama or browser:  .venv/bin/python -m pytest tests/test_chat.py"""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "brain"))
pytest.importorskip("gradio")
import brain  # noqa: E402
import chat  # noqa: E402
from skills import SkillResult, load_places, skill_list  # noqa: E402

JPEG = (Path(__file__).resolve().parent.parent / "images/blue_box.jpg").read_bytes()


def call(skill, **args):
    return json.dumps({"skill": skill, "args": args, "reason": f"because {skill}"})


class Model:
    tries, sees = 2, True

    def __init__(self, *replies, slow=0.0):
        self.replies, self.slow = list(replies), slow

    def __call__(self, messages, schema=None):
        time.sleep(self.slow)
        return json.dumps({"objects": ["small blue cube"]}) if schema else self.replies.pop(0)


def jobs_with(tmp_path, model, walk=None):
    did = []

    def go_to(cancelled, location):
        did.append(f"walk {location}")
        return walk(cancelled) if walk else SkillResult(True, f"arrived at {location}")

    skills = skill_list(go_to, lambda cancelled: SkillResult(True, "new picture taken", image=JPEG), lambda cancelled: SkillResult(True, "on the ground floor"))
    jobs = chat.Jobs(skills, load_places(), model, lambda on: did.append("pause" if on else "play") or True, tmp_path)
    return jobs, did


def texts(messages):
    return [m["content"] if isinstance(m["content"], str) else "PICTURE" for m in messages]


def test_a_whole_job_in_the_chat(tmp_path):
    jobs, did = jobs_with(tmp_path, Model(call("go_to", location="rack_U1"), call("look"), call("report", text="I see it"), call("done", summary="found")))
    steps = list(chat.talk(jobs, " find the blue box ", []))
    last, said = steps[-1], " | ".join(texts(steps[-1]))
    assert last[0] == {"role": "user", "content": "find the blue box"}
    order = ["go_to(location=rack_U1)", "arrived at rack_U1", "PICTURE", "I see: small blue cube", "I see it", "Done:** found"]
    assert [said.index(w) for w in order] == sorted(said.index(w) for w in order)
    folds = [m["metadata"]["title"] for m in last if "metadata" in m]
    assert folds[0].startswith("The rules") and len(folds) == 5                 # the rules and four answers
    picture = next(m["content"]["path"] for m in last if not isinstance(m["content"], str))
    assert Path(picture).read_bytes() == JPEG
    assert any("walks to rack_U1" in texts(s)[-1] for s in steps)               # what goes on is shown meanwhile
    assert did[-1] == "pause" and did[0] == "pause"                             # still between two commands


def test_stop_while_the_model_thinks(tmp_path):
    jobs, did = jobs_with(tmp_path, Model(call("go_to", location="dock"), slow=3.0))
    threading.Timer(0.4, jobs.stop).start()
    start = time.monotonic()
    last = list(chat.talk(jobs, "go to the dock", []))[-1]
    assert time.monotonic() - start < 1.5 and "Stopped" in texts(last)[-1]
    time.sleep(3.2)                                                             # the late answer must change nothing
    assert did[-1] == "pause" and "walk dock" not in did


def test_stop_while_the_robot_walks_and_go_on(tmp_path):
    ended = []

    def walk(cancelled):
        ended.append(cancelled.wait(5))
        return SkillResult(False, "cancelled")

    model = Model(call("go_to", location="dock"), call("done", summary="ready"))
    jobs, did = jobs_with(tmp_path, model, walk)
    threading.Timer(0.6, jobs.stop).start()
    start = time.monotonic()
    last = list(chat.talk(jobs, "go to the dock", []))[-1]
    assert time.monotonic() - start < 2 and ended == [True] and "Stopped" in texts(last)[-1] and did[-1] == "pause"
    assert "Done" in texts(list(chat.talk(jobs, "and now?", last))[-1])[-1]     # the next command works


def test_one_job_at_a_time(tmp_path):
    jobs, _ = jobs_with(tmp_path, Model(call("done", summary="x"), slow=0.5))
    jobs.start("first")
    assert "busy" in texts(list(chat.talk(jobs, "second", []))[-1])[-1]
    jobs.thread.join(3)


def test_a_robot_that_does_not_stop_blocks_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(brain, "STOP_TIME", 0.2)
    jobs, did = jobs_with(tmp_path, Model(call("go_to", location="dock")), lambda cancelled: time.sleep(2) or SkillResult(True, "late"))
    threading.Timer(0.4, jobs.stop).start()
    list(chat.talk(jobs, "go", []))
    assert "can't start anything" in texts(list(chat.talk(jobs, "again", []))[-1])[-1]


def test_errors_are_shown(tmp_path):
    jobs, _ = jobs_with(tmp_path, Model(call("fly"), call("fly")))
    assert "Gave up" in texts(list(chat.talk(jobs, "fly", []))[-1])[-1]
    jobs, _ = jobs_with(tmp_path, Model())
    jobs.ask.pause = lambda on: False                                           # no simulator
    assert "/pause" in texts(list(chat.talk(jobs, "go", []))[-1])[-1]
    assert list(chat.talk(jobs, "  ", [])) == [[]]


def test_the_page_can_be_built(tmp_path):
    assert chat.page(jobs_with(tmp_path, Model())[0])
