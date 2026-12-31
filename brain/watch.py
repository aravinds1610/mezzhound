"""Shows live what the model gets and what it answers: follows the newest run in runs/brain/. Run it in a terminal of its own.

  /usr/bin/python3 brain/watch.py
"""
import json
import shutil
import time
from pathlib import Path

from PIL import Image

RUNS = Path(__file__).resolve().parent.parent / "runs/brain"
BLUE, GREEN, RED, GREY, BOLD, END = "\033[96m", "\033[92m", "\033[91m", "\033[90m", "\033[1m", "\033[0m"


def picture(path, width=88):
    """The picture as coloured half blocks: two pixels per character."""
    image = Image.open(path).convert("RGB")
    width = min(width, shutil.get_terminal_size().columns)
    image = image.resize((width, int(width * image.height / image.width) // 2 * 2))
    at = image.load()
    for y in range(0, image.height, 2):
        print("".join("\033[38;2;%d;%d;%dm\033[48;2;%d;%d;%dm▀" % (at[x, y] + at[x, y + 1]) for x in range(width)) + END)


def show(e, folder):
    kind = e["event"]
    if kind == "job":
        print(f"\n{BOLD}{'=' * 88}\nJOB: {e['command']}{END}\n{GREY}the rules it gets every time:\n{e.get('system_prompt', '')}{END}")
    elif kind == "answer":
        print(f"\n{BLUE}{BOLD}--- QWEN GETS (turn {e['turn']}){END}\n{BLUE}{e['prompt']}{END}")
        print(f"{GREEN}{BOLD}--- QWEN ANSWERS after {e['seconds']} s{END}\n{GREEN}{e['reply']}{END}" + (f"\n{RED}not allowed: {e['error']}{END}" if e.get("error") else ""))
    elif kind == "seen":
        print(f"\n{BLUE}{BOLD}--- QWEN GETS this picture and the question what it sees{END}")
        picture(folder / e["image"])
        print(f"{GREEN}{BOLD}--- QWEN SEES, after {e['seconds']} s{END}\n{GREEN}{e['text']}{END}")
    elif kind == "start":
        print(f"{GREY}the robot does: {e['skill']} {e['args']} ...{END}", flush=True)
    elif kind == "skill":
        print(f"{GREY}the robot says: {'ok' if e['success'] else RED + 'FAILED'}: {e['message']} ({e['seconds']} s){END}")
    elif kind == "end":
        print(f"{BOLD}END: {e['outcome']}: {e['message']}" + (f"  CHECK: {'; '.join(e['problems']) or 'passed'}" if "problems" in e else "") + END)


def main():
    done = set(RUNS.glob("2*/log.jsonl"))
    print("waiting for the next job ...", flush=True)
    while True:
        for path in sorted(p for p in RUNS.glob("2*/log.jsonl") if p not in done):
            done.add(path)
            with open(path) as file:
                rest, quiet = "", 0
                while True:
                    line = file.readline()
                    if not line:
                        quiet += 1
                        if any(p not in done for p in RUNS.glob("2*/log.jsonl")) and quiet > 10:       # that run was stopped, a newer one is on
                            break
                        time.sleep(0.2)
                        continue
                    rest, quiet = rest + line, 0
                    if not rest.endswith("\n"):
                        continue
                    event, rest = json.loads(rest), ""
                    show(event, path.parent)
                    if event["event"] == "end":
                        break
        time.sleep(0.3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
