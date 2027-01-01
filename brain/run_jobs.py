"""Phase 5c: Qwen as the full brain. Runs the multi-step jobs with the real robot in the simulator and checks each one.

  /usr/bin/python3 brain/run_jobs.py [--jobs brain/jobs/multi_step.yaml] [--only find_blue ...] [--need 8]

The simulator's time stands still while Qwen thinks (Issue #20), so a pass says nothing about the robot standing by itself.
Needs the simulator, launch/nav.launch.py and Ollama. The robot is taken to `home` before every job. Exit code 0 only if at least --need
jobs pass. A job's `blocked` places refuse go_to, as if something stood in the way. What the check can't see (does "I see the blue box"
mean it is there?) has to be read: everything the robot said is printed, and the pictures are in runs/brain/.
"""
import argparse
import json
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import yaml

import brain
from score import JOBS, job_passed
from skills import SkillResult, load_places


def block(skill, places):
    """go_to that refuses these places."""
    def go_to(cancelled, location):
        if location in places:
            return SkillResult(False, f"the way to {location} is blocked, the robot could not get there")
        return skill.function(cancelled=cancelled, location=location)
    return replace(skill, function=go_to)


def main():
    ap = argparse.ArgumentParser(description="Run the multi-step jobs with the robot.")
    ap.add_argument("--jobs", type=Path, default=JOBS / "multi_step.yaml")
    ap.add_argument("--only", nargs="+", metavar="NAME")
    ap.add_argument("--need", type=int, help="how many must pass (default: all)")
    ap.add_argument("--model", default=brain.MODEL)
    ap.add_argument("--host", default=brain.HOST)
    ap.add_argument("--arm", action="store_true", help="it may also pick boxes and put them down (needs ./run.sh --arm)")
    args = ap.parse_args()
    jobs = [j for j in yaml.safe_load(args.jobs.read_text()) if not args.only or j["name"] in args.only]
    if not jobs:
        sys.exit("no such job")
    signal.signal(signal.SIGINT, signal.default_int_handler)          # Ctrl+C, also when started in the background
    from robot_skills import Robot
    robot, places, results = Robot(arm=args.arm), load_places(), []
    skills = robot.skills()
    robot.pause(False)                                               # an earlier run may have been stopped during a pause
    go_to = next(s for s in skills if s.name == "go_to")
    ask = brain.Paused(brain.Ollama(args.model, args.host, brain.answer_schema(skills, places)), robot.pause)
    try:
        for number, job in enumerate(jobs, 1):
            if robot.fell() and not robot.put_back():
                print(f"STOPPED: the robot lies on the ground before {job['name']} and could not be put back", flush=True)
                break
            where = robot.where_am_i(threading.Event())
            if not (where.success and where.data["place"] == "home" and where.data["distance"] < 0.5):
                back = brain.run_skill(go_to, {"location": "home"})
                if not back.success:
                    print(f"STOPPED: the robot could not get home before {job['name']}: {back.message}", flush=True)
                    break
            print(f"\n=== {number} of {len(jobs)}: {job['name']}: {job['command']!r}" + (f" (blocked: {', '.join(job['blocked'])})" if job.get("blocked") else ""), flush=True)
            mine = [block(s, job["blocked"]) if s.name == "go_to" and job.get("blocked") else s for s in skills]
            log, start = brain.Log(brain.RUNS), time.monotonic()
            log.write("job", name=job["name"], command=job["command"], model=args.model, system_prompt=brain.system_prompt(mine, places))
            outcome, message, _ = brain.run(job["command"], ask, mine, places, log, here=robot.here().get("here"))      # no memory: each job is a fresh test
            records = [r for r in map(json.loads, (log.folder / "log.jsonl").read_text().splitlines()) if r["event"] == "skill"]
            answers = [r["seconds"] for r in map(json.loads, (log.folder / "log.jsonl").read_text().splitlines()) if r["event"] == "answer"]
            problems = job_passed(job["check"], records) + (["the robot fell"] if message == brain.FELL else [])
            log.write("end", outcome=outcome, message=message, problems=problems)
            said = [r["args"].get("text") or r["args"].get("summary") or r["args"].get("reason") for r in records if r["skill"] in ("report", "done", "give_up")]
            print(f"{'PASS' if not problems else 'FAIL'} {job['name']}: {time.monotonic() - start:.0f} s, {len(records)} skills, slowest answer {max(answers):.1f} s; "
                  f"{'; '.join(problems) or 'as it should be'}\n     it said: {said}\n     log: {log.folder}", flush=True)
            results.append({"name": job["name"], "passed": not problems, "problems": problems, "said": said, "log": str(log.folder), "slowest_answer": max(answers)})
            if "did not stop when told to" in message:          # it may still be driving: nothing else may start
                print("STOPPED:", message, flush=True)
                break
    except KeyboardInterrupt:
        print("stopped with Ctrl+C")
    except (brain.ModelError, brain.SkillStuck) as error:
        print("error:", error)
    finally:
        robot.close()
    passed, need = sum(r["passed"] for r in results), args.need or len(jobs)
    out = brain.RUNS / f"jobs-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\nRESULT: {'PASS' if passed >= need else 'FAIL'}, {passed} of {len(jobs)} jobs passed, {need} needed. Saved {out}")
    return 0 if passed >= need else 1


if __name__ == "__main__":
    sys.exit(main())
