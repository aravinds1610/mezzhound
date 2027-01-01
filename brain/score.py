"""Score the model on one-step commands without moving the robot: each chosen skill is recorded, not carried out.

  /usr/bin/python3 brain/score.py [--model qwen3-vl:4b-instruct] [--host http://127.0.0.1:11434]

Prints PASS or FAIL per sentence of jobs/single_steps.yaml, the total and the seconds per answer; saves runs/brain/score-*.json.
job_passed() checks a multi-step job (jobs/multi_step.yaml) against the skill lines of a brain.py log.
"""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

import yaml

from brain import (HOST, MAX_TURNS, MODEL, MODEL_TIME_LIMIT, RUNS, ModelError, ModelTimeout, Ollama, answer_schema,
                   check_model_name, decide, describe, messages_for)
from skills import load_places, skill_list, whereabouts

HERE = whereabouts("ground")          # where the robot is said to stand

JOBS = Path(__file__).resolve().parent / "jobs"


def matches(call, accepted):
    """An accepted answer names the skill and the arguments that matter; other arguments (free text) may be anything."""
    return any(call["skill"] == a["skill"] and all((call.get("args") or {}).get(k) == v for k, v in a.get("args", {}).items()) for a in accepted)


def has_word(text, word):
    return re.search(rf"(?<![a-z]){re.escape(word.lower())}(?![a-z])", text.lower()) is not None


def in_order(wanted, seen):
    rest = iter(seen)
    return all(item in rest for item in wanted)


def job_passed(check, records):
    """The list of what is wrong; empty means the job passed. `records`: dicts with skill, args, success, in order.
    check: tried / visited (places, in this order), looked_at (places), arm (what it picked and put down, exactly), said (groups of words, one word of each group), ends."""
    tried, visited, looked, said, arm, at, ends = [], [], [], [], [], "home", None
    for r in records:
        skill, args, ok = r["skill"], r["args"], r["success"]
        if skill == "go_to":
            tried.append(args["location"])
            at = args["location"] if ok else None
            if ok:
                visited.append(at)
        elif skill == "look" and ok:
            looked.append(at)
        elif skill in ("pick", "put_down") and ok:
            arm.append(args.get("colour", "put_down"))
        elif skill in ("report", "done"):
            said.append(args.get("text") or args.get("summary", ""))
        if skill in ("done", "give_up"):
            ends = skill
    problems = []
    if not in_order(check.get("tried", []), tried):
        problems.append(f"should have tried to go to {check['tried']}, tried {tried}")
    if not in_order(check.get("visited", []), visited):
        problems.append(f"should have visited {check['visited']} in this order, visited {visited}")
    if arm != check.get("arm", []):
        problems.append(f"should have picked and put down {check.get('arm', [])}, did {arm}")
    problems += [f"did not look at {place}" for place in check.get("looked_at", []) if place not in looked]
    problems += [f"did not say any of {words}" for words in check.get("said", [])
                 if not any(has_word(text, w) for text in said for w in words)]
    if check.get("ends") and ends != check["ends"]:
        problems.append(f"should have ended with {check['ends']}, ended with {ends}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score the model on one-step commands.")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--model-time-limit", type=float, default=MODEL_TIME_LIMIT, metavar="SECONDS")
    ap.add_argument("--jobs", type=Path, default=JOBS / "single_steps.yaml")
    ap.add_argument("--runs", type=Path, default=RUNS, help="where the result goes")
    args = ap.parse_args(argv)
    problem = check_model_name(args.model)
    if problem:
        print("error:", problem, file=sys.stderr)
        return 1

    def never(**_):
        raise RuntimeError("score.py carries out no skills")

    sentences, places, skills = yaml.safe_load(args.jobs.read_text()), load_places(), skill_list(never, never, never)
    ask = Ollama(args.model, args.host, answer_schema(skills, places), args.model_time_limit)

    def one(sentence):
        return decide(ask, messages_for(sentence, [], skills, places, 1, MAX_TURNS, here=HERE), skills, places)

    results = []
    try:
        start = time.monotonic()
        try:
            one(sentences[0]["say"])                                  # loading the model is not part of an answer's time
            print(f"model loaded and answered once in {time.monotonic() - start:.1f} s", flush=True)
        except ModelTimeout as error:
            print("warm-up:", error, flush=True)
        for number, sentence in enumerate(sentences, 1):
            start = time.monotonic()
            try:
                call, error = one(sentence["say"])
            except ModelTimeout as timeout:
                call, error = None, str(timeout)
            took = round(time.monotonic() - start, 2)
            passed = not error and matches(call, sentence["accept"])
            answer = error or describe(call)
            print(f"{'PASS' if passed else 'FAIL'} {number:2d} {sentence['say']!r} -> {answer} ({took:.1f} s)", flush=True)
            results.append({"say": sentence["say"], "passed": passed, "call": call, "error": error, "seconds": took,
                            "accept": sentence["accept"]})
    except ModelError as error:
        print("error:", error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("stopped with Ctrl+C, nothing saved", file=sys.stderr)
        return 130

    passed, times = sum(r["passed"] for r in results), [r["seconds"] for r in results]
    print(f"total: {passed} of {len(results)} passed; seconds per answer: median {statistics.median(times):.1f}, "
          f"slowest {max(times):.1f}")
    args.runs.mkdir(parents=True, exist_ok=True)
    out = args.runs / f"score-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"model": args.model, "host": args.host, "passed": passed, "total": len(results),
                               "median_seconds": statistics.median(times), "slowest_seconds": max(times), "results": results}, indent=1))
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
