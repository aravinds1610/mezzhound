"""A chat page in the browser: type a command, watch what Qwen gets, sees and decides, and stop the robot at any time.

  source /opt/ros/jazzy/setup.bash
  .venv/bin/python brain/chat.py [--port 7860] [--no-browser]

Needs the simulator, launch/nav.launch.py and Ollama. Only this computer can open the page. One job at a time.
It remembers what it saw at each place (runs/brain/memory.json, also after a restart) and the last commands of the conversation.
The robot can't stand still by itself (Issue 20), so the simulator is paused while Qwen thinks and between two commands,
and stays paused when the page is closed.
"""
import argparse
import json
import os
import queue
import signal
import threading
import time

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"       # nothing is sent to anybody
import gradio as gr  # noqa: E402

import brain  # noqa: E402
from skills import load_places  # noqa: E402

TALK = 4                 # so many earlier commands go along with a new one
EXAMPLES = ["go to rack G1", "find the blue box", "which floor are you on?", "go to the dock and tell me what you see there", "go home"]


class Feed(brain.Log):
    """The normal log of a job, which also hands every line to the page."""

    def __init__(self, runs):
        super().__init__(runs)
        self.events, self.told = queue.Queue(), []

    def write(self, event, **fields):
        super().write(event, **fields)
        if event == "skill" and fields["skill"] == "report":
            self.told.append(fields["args"]["text"])
        self.events.put({"event": event, **fields})


# ---- from log lines to chat messages

def say(text, title=None):
    message = {"role": "assistant", "content": text}
    if title:
        message["metadata"] = {"title": title, "status": "done"}       # a fold-out, closed
    return message


def code(text):
    return "```text\n" + str(text).replace("```", "'''") + "\n```"


def messages_of(e, folder):
    """The chat messages for one line of the log."""
    kind = e["event"]
    if kind == "job":
        return [say(code(e["system_prompt"]), "The rules Qwen gets every time")]
    if kind == "answer":
        inside = f"**Qwen gets**\n{code(e['prompt'])}\n**Qwen answers**\n{code(e['reply'])}"
        shown = [say(inside, f"Turn {e['turn']}: what Qwen got and answered ({e['seconds']:.1f} s)")]
        if e["error"]:
            return shown + [say(f"Not allowed: {e['error']}")]
        call = json.loads(e["reply"])
        return shown + ([say(f"{call.get('reason', '')} → **{brain.describe(call)}**")] if call["skill"] not in ("report", "done", "give_up") else [])
    if kind == "skill":
        text = e["message"]
        if e["skill"] == "report":
            return [say(f"💬 **{e['args']['text']}**")]
        if e["skill"] == "done":
            return [say(f"✅ **Done:** {text}")]
        if e["skill"] == "give_up":
            return [say(f"⚠️ **Gave up:** {text}")]
        if e["success"] and e["skill"] == "look":
            return []                                                 # the picture comes next, with what Qwen saw
        return [say(f"{'✔' if e['success'] else '❌ Failed:'} {text} ({e['seconds']:.0f} s)")]
    if kind == "seen":
        return [say({"path": str(folder / e["image"]), "alt_text": "what the robot's camera sees"}), say(f"👁 {e['text']} ({e['seconds']:.0f} s)")]
    return []


def busy_with(e):
    """What goes on after this line of the log."""
    if e["event"] == "start" and e["skill"] == "go_to":
        return f"The robot walks to {e['args']['location']}"
    if e["event"] == "skill" and e["skill"] == "look" and e["success"]:
        return "Qwen looks at the picture (the simulator is paused)"
    return "Qwen thinks (the simulator is paused)"


# ---- the jobs

class Jobs:
    """Carries out one command at a time, in a thread of its own, so that it goes on when the page is closed."""

    def __init__(self, skills, places, ask, pause, runs=brain.RUNS, here=lambda: None, fell=lambda: False, put_back=lambda: False):
        """here: a function that says in words where the robot stands. fell: whether it lies on the ground. put_back: puts it back at `home`."""
        self.fell, self.put_back = fell, put_back
        self.here, self.memory, self.talk = here, brain.Memory(runs / "memory.json"), []
        self.skills, self.places, self.pause, self.runs = skills, places, pause, runs
        self.stopped, self.one, self.stuck, self.thread = threading.Event(), threading.Lock(), None, None
        self.ask = brain.Paused(brain.Stoppable(ask, self.stopped), pause)

    def start(self, command):
        """Returns the job's Feed, or a text why it can't start."""
        if self.stuck:
            return f"I can't start anything: {self.stuck} Then restart this page."
        if not self.one.acquire(blocking=False):
            return "The robot is still busy. Press Stop first, or wait."
        if self.fell():
            self.one.release()
            return brain.FELL
        self.stopped.clear()
        feed = Feed(self.runs)
        self.thread = threading.Thread(target=self.work, args=(command, feed), daemon=True)
        self.thread.start()
        return feed

    def work(self, command, feed):
        outcome, message = "error", "crashed"
        try:
            feed.write("job", command=command, model=getattr(self.ask.ask.ask, "model", None), system_prompt=brain.system_prompt(self.skills, self.places))
            outcome, message, _ = brain.run(command, self.ask, self.skills, self.places, feed, stopped=self.stopped,
                                             here=self.here(), memory=self.memory, talk=self.talk[-TALK:])
            if "did not stop when told to" in message:                # it may still be driving: nothing else may start
                self.stuck = message
        except brain.Stopped:
            outcome, message = "stopped", "stopped by the person"
        except Exception as error:
            message = str(error) if isinstance(error, brain.ModelError) else f"{type(error).__name__}: {error}"
        finally:
            if not self.stuck:
                self.pause(True)                                      # until the next command
            self.talk.append((command, " ".join(feed.told + [message])))
            self.one.release()
            feed.write("end", outcome=outcome, message=message)

    def stop(self):
        self.stopped.set()

    def home(self, chat):
        """Puts the robot back at `home`, such as after a fall. Not during a job."""
        if self.stuck or not self.one.acquire(blocking=False):
            return (chat or []) + [say("The robot is still busy. Press Stop first, or wait.")]
        try:
            good = self.put_back()
            self.pause(True)
        finally:
            self.one.release()
        return (chat or []) + [say("🏠 The robot stands at `home` again." if good else "❌ I could not put the robot back. Is the simulator running?")]

    def forget(self):
        """Forgets what was seen and said. Not during a job."""
        if self.one.acquire(blocking=False):
            self.memory.forget()
            self.talk = []
            self.one.release()
            return []
        return gr.skip()


def talk(jobs, command, chat):
    """Yields the chat as it grows, until the job ends."""
    command = (command or "").strip()
    if not command:
        yield chat
        return
    chat = chat + [{"role": "user", "content": command}]
    feed = jobs.start(command)
    if isinstance(feed, str):
        yield chat + [say(feed)]
        return
    doing, since = "Starting", time.monotonic()
    while True:
        try:
            e = feed.events.get(timeout=1.0)
        except queue.Empty:
            e = None
        if e:
            if e["event"] == "end":
                break
            chat = chat + messages_of(e, feed.folder)
            doing, since = busy_with(e), time.monotonic()
        yield chat + [say(f"*{doing} … {time.monotonic() - since:.0f} s*")]
    if e["outcome"] == "stopped":
        chat = chat + [say("🛑 **Stopped.** The simulator is paused until your next command.")]
    elif e["outcome"] == "error":
        chat = chat + [say(f"❌ **Error:** {e['message']}")]
    yield chat


def send(jobs, command, chat):
    """Empties the text box once, at the start: later the person may already be typing the next command."""
    box = ""
    for shown in talk(jobs, command, chat or []):
        yield box, shown
        box = gr.skip()


def page(jobs):
    def submit(command, chat):
        yield from send(jobs, command, chat)

    with gr.Blocks(title="Mezzhound", fill_height=True) as blocks:
        gr.Markdown("### Mezzhound\nTell the robot dog what to do. It can walk to places on both floors and look; it can't pick anything up yet.")
        chat = gr.Chatbot(show_label=False, scale=1, height="70vh", buttons=["copy"], placeholder="Type a command below, or pick an example.")
        with gr.Row():
            text = gr.Textbox(show_label=False, placeholder="For example: find the blue box", scale=8, autofocus=True)
            go = gr.Button("Send", variant="primary", scale=1)
            halt = gr.Button("Stop", variant="stop", scale=1)
            home = gr.Button("Back to home", scale=1)
            forget = gr.Button("Forget", scale=1)
        gr.Examples(EXAMPLES, text, label="Examples")
        for event in (go.click, text.submit):
            event(submit, [text, chat], [text, chat], concurrency_limit=None, show_progress="hidden", api_name=False)
        halt.click(jobs.stop, queue=False, show_progress="hidden", api_name=False)       # not in the queue: it acts at once
        home.click(jobs.home, chat, chat, show_progress="hidden", api_name=False)
        forget.click(jobs.forget, None, chat, queue=False, show_progress="hidden", api_name=False)
    return blocks


def main():
    ap = argparse.ArgumentParser(description="Chat with the robot in the browser.")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="don't open the page by itself")
    ap.add_argument("--model", default=brain.MODEL)
    ap.add_argument("--host", default=brain.HOST, help="where Ollama listens")
    ap.add_argument("--arm", action="store_true", help="it may also pick boxes and put them down (needs ./run.sh --arm)")
    args = ap.parse_args()
    for ended in (signal.SIGTERM, signal.SIGHUP):                     # also when its terminal is closed: stop the robot first
        signal.signal(ended, signal.default_int_handler)
    problem = brain.check_model_name(args.model)
    if problem:
        ap.error(problem)
    from robot_skills import Robot
    robot, places = Robot(arm=args.arm), load_places()
    skills = robot.skills()
    jobs = Jobs(skills, places, brain.Ollama(args.model, args.host, brain.answer_schema(skills, places)), robot.pause,
                here=lambda: robot.here().get("here"), fell=robot.fell, put_back=robot.put_back)
    robot.pause(True)
    page(jobs).launch(server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser, share=False,
                      allowed_paths=[str(brain.RUNS)], prevent_thread_lock=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("closing")
    jobs.stop()
    if jobs.thread:
        jobs.thread.join(brain.STOP_TIME + 2)
    if robot.pause(True):                                             # told to stand, the robot walks off by itself (Issue 20)
        print("The simulator stays paused. To go on without this page, press Play in its window or run:\n"
              "  ros2 service call /pause std_srvs/srv/SetBool '{data: false}'")
    robot.close()


if __name__ == "__main__":
    main()
