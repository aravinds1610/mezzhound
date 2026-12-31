"""A chat page in the browser: type a command, watch what Qwen gets, sees and decides, and stop the robot at any time.

  source /opt/ros/jazzy/setup.bash
  .venv/bin/python brain/chat.py [--port 7860] [--no-browser]

Needs the simulator, launch/nav.launch.py and Ollama. Only this computer can open the page. One job at a time.
The robot can't stand still by itself (Issue 20), so the simulator is paused while Qwen thinks and between two commands.
"""
import argparse
import json
import os
import queue
import threading
import time

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"       # nothing is sent to anybody
import gradio as gr  # noqa: E402

import brain  # noqa: E402
from skills import load_places  # noqa: E402

EXAMPLES = ["go to rack G1", "find the blue box", "which floor are you on?", "go to the dock and tell me what you see there", "go home"]


class Feed(brain.Log):
    """The normal log of a job, which also hands every line to the page."""

    def __init__(self, runs):
        super().__init__(runs)
        self.events = queue.Queue()

    def write(self, event, **fields):
        super().write(event, **fields)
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

    def __init__(self, skills, places, ask, pause, runs=brain.RUNS):
        self.skills, self.places, self.pause, self.runs = skills, places, pause, runs
        self.stopped, self.one, self.stuck, self.thread = threading.Event(), threading.Lock(), None, None
        self.ask = brain.Paused(brain.Stoppable(ask, self.stopped), pause)

    def start(self, command):
        """Returns the job's Feed, or a text why it can't start."""
        if self.stuck:
            return f"I can't start anything: {self.stuck} Then restart this page."
        if not self.one.acquire(blocking=False):
            return "The robot is still busy. Press Stop first, or wait."
        self.stopped.clear()
        feed = Feed(self.runs)
        self.thread = threading.Thread(target=self.work, args=(command, feed), daemon=True)
        self.thread.start()
        return feed

    def work(self, command, feed):
        outcome, message = "error", "crashed"
        try:
            feed.write("job", command=command, model=getattr(self.ask.ask.ask, "model", None), system_prompt=brain.system_prompt(self.skills, self.places))
            outcome, message, _ = brain.run(command, self.ask, self.skills, self.places, feed, stopped=self.stopped)
            if "did not stop when told to" in message:                # it may still be driving: nothing else may start
                self.stuck = message
        except brain.Stopped:
            outcome, message = "stopped", "stopped by the person"
        except Exception as error:
            message = str(error) if isinstance(error, brain.ModelError) else f"{type(error).__name__}: {error}"
        finally:
            if not self.stuck:
                self.pause(True)                                      # until the next command
            self.one.release()
            feed.write("end", outcome=outcome, message=message)

    def stop(self):
        self.stopped.set()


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


def page(jobs):
    def send(command, chat):
        yield from (("", c) for c in talk(jobs, command, chat or []))

    with gr.Blocks(title="Mezzhound", fill_height=True) as blocks:
        gr.Markdown("### Mezzhound\nTell the robot dog what to do. It can walk to places on both floors and look; it can't pick anything up yet.")
        chat = gr.Chatbot(show_label=False, scale=1, height="70vh", buttons=["copy"], placeholder="Type a command below, or pick an example.")
        with gr.Row():
            text = gr.Textbox(show_label=False, placeholder="For example: find the blue box", scale=8, autofocus=True)
            go = gr.Button("Send", variant="primary", scale=1)
            halt = gr.Button("Stop", variant="stop", scale=1)
        gr.Examples(EXAMPLES, text, label="Examples")
        for event in (go.click, text.submit):
            event(send, [text, chat], [text, chat], concurrency_limit=None, show_progress="hidden", api_name=False)
        halt.click(jobs.stop, queue=False, show_progress="hidden", api_name=False)       # not in the queue: it acts at once
    return blocks


def main():
    ap = argparse.ArgumentParser(description="Chat with the robot in the browser.")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="don't open the page by itself")
    ap.add_argument("--model", default=brain.MODEL)
    ap.add_argument("--host", default=brain.HOST, help="where Ollama listens")
    args = ap.parse_args()
    problem = brain.check_model_name(args.model)
    if problem:
        ap.error(problem)
    from robot_skills import Robot
    robot, places = Robot(), load_places()
    skills = robot.skills()
    jobs = Jobs(skills, places, brain.Ollama(args.model, args.host, brain.answer_schema(skills, places)), robot.pause)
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
    robot.pause(False)
    robot.close()


if __name__ == "__main__":
    main()
