"""The skills the brain may use, and the check every call passes before it runs. Used by brain.py, robot_skills.py and score.py.

To add a skill: add one entry in skill_list(). The loop, the prompt and the model's JSON schema are built
from that list. An argument is a "place" (a name in config/layout.yaml), a "colour" (of a small box) or "text" (any words).
"""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

LAYOUT = Path(__file__).resolve().parent.parent / "config/layout.yaml"
FLOORS = ("ground", "upper")
COLOURS = ("red", "green", "blue", "yellow")      # the small boxes the arm can pick, as in scripts/find_box.py


@dataclass
class SkillResult:
    success: bool
    message: str
    data: dict = field(default_factory=dict)
    image: bytes = None          # JPEG


@dataclass
class Skill:
    name: str
    args: dict                   # argument name -> "place", "colour" or "text"
    description: str
    function: object             # called as function(cancelled=threading.Event, **args), returns a SkillResult
    time_limit: float = 10.0     # seconds
    ends: str = ""               # "done" or "gave_up" if this skill ends the job


def load_places():
    """{"ground": {name: [x, y, facing]}, "upper": {...}}"""
    layout = yaml.safe_load(LAYOUT.read_text())
    return {floor: layout[floor]["places"] for floor in FLOORS}


def place_names(places):
    return [name for floor in places.values() for name in floor]


def whereabouts(floor, place=None):
    """Where the robot stands, in words for the model. place: only if it is really there. Told which place is near, the model took it
    for having arrived, or went there first."""
    on = "on the ramp" if floor == "ramp" else f"on the {floor} floor"
    return f"at {place}, {on}" if place else f"{on}, not at any of the places"


def report(cancelled, text):
    return SkillResult(True, "the person has been told")


def done(cancelled, summary):
    return SkillResult(True, summary)


def give_up(cancelled, reason):
    return SkillResult(False, reason)


def skill_list(go_to, look, where_am_i, pick=None, put_down=None):
    """pick and put_down: only when the robot's arm is in use (./run.sh --arm)."""
    arm = [] if pick is None else [
        Skill("pick", {"colour": "colour"}, "take the small box of this colour from the rack in front of you; you must be at that rack", pick, time_limit=400),
        Skill("put_down", {}, "put the box you hold down on the pallet; works only at dock", put_down, time_limit=200)]
    return [
        Skill("go_to", {"location": "place"}, "walk to any place on either floor; it takes the ramp by itself when needed", go_to, time_limit=600),
        Skill("look", {}, "take a picture with the front camera; only when the command asks to find, check or describe something", look),
        Skill("where_am_i", {}, "which floor you are on and the nearest place", where_am_i),
        *arm,
        Skill("report", {"text": "text"}, "tell the person something", report),
        Skill("done", {"summary": "text"}, "the command is carried out", done, ends="done"),
        Skill("give_up", {"reason": "text"}, "the command cannot be carried out", give_up, ends="gave_up"),
    ]


def check_call(call, skills, places):
    """None if the call may run, else what is wrong with it. A call is {"skill": ..., "args": {...}, "reason": ...}."""
    if not isinstance(call, dict):
        return "the answer must be one JSON object"
    extra = [str(key) for key in call if key not in ("skill", "args", "reason")]
    if extra:
        return f"unknown field {', '.join(extra)}; use only skill, args and reason"
    skill = next((s for s in skills if s.name == call.get("skill")), None)
    if skill is None:
        return f"unknown skill {call.get('skill')!r}; the skills are {', '.join(s.name for s in skills)}"
    args = {} if call.get("args") is None else call["args"]
    if not isinstance(args, dict):
        return "args must be an object"
    missing = [name for name in skill.args if name not in args]
    if missing:
        return f"{skill.name} needs the argument {', '.join(missing)}"
    extra = [str(name) for name in args if name not in skill.args]
    if extra:
        return f"{skill.name} takes no argument {', '.join(extra)}"
    for name, kind in skill.args.items():
        value = args[name]
        if not isinstance(value, str) or not value.strip():
            return f"{skill.name}: {name} must be a text that is not empty"
        if kind == "place" and value not in place_names(places):
            return f"unknown place {value!r}; the places are {', '.join(place_names(places))}"
        if kind == "colour" and value not in COLOURS:
            return f"unknown colour {value!r}; the small boxes are {', '.join(COLOURS)}"
    if not isinstance(call.get("reason", ""), str):
        return "reason must be a text"
    return None
