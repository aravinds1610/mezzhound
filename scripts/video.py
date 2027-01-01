"""Video of a run: the view from behind the robot, its front camera, RViz2 and what Qwen does.

  scripts/video.py record FOLDER [--screen :77]     saves the three views until Ctrl+C. Needs ./run.sh --video, and RViz2 alone on that X screen
  scripts/video.py make FOLDER [--log runs/brain/RUN/log.jsonl]     puts them together in FOLDER/video.mp4

One frame per picture of the follow camera, 20 per second of the simulator's time. That time stands still while Qwen thinks, so the
waiting is not in the video; the panel says how long it was."""
import argparse
import json
import subprocess
import textwrap
import threading
import time
from pathlib import Path

import cv2
import numpy as np

FPS, FOLLOW, FRONT, SCREEN = 20, (1280, 720), (640, 480), (1500, 950)
RVIZ = np.s_[70:910, 364:1484]                     # the 3D view in RViz2's window, without its menus


def writer(path, size, quality=16, preset="ultrafast"):
    return subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS),
                             "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(quality), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                            stdin=subprocess.PIPE, start_new_session=True)


def record(folder, screen):
    import rclpy
    from sensor_msgs.msg import Image
    folder.mkdir(parents=True, exist_ok=True)
    latest = {"front": np.zeros((FRONT[1], FRONT[0], 3), np.uint8), "rviz": np.zeros((SCREEN[1], SCREEN[0], 3), np.uint8)}
    grab = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "x11grab", "-draw_mouse", "0", "-framerate", str(FPS), "-video_size", f"{SCREEN[0]}x{SCREEN[1]}",
                             "-i", screen, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, start_new_session=True)

    def watch():
        n = SCREEN[0] * SCREEN[1] * 3
        while len(data := grab.stdout.read(n)) == n:
            latest["rviz"] = np.frombuffer(data, np.uint8)

    threading.Thread(target=watch, daemon=True).start()
    out = {"follow": writer(folder / "follow.mp4", FOLLOW), "front": writer(folder / "front.mp4", FRONT), "rviz": writer(folder / "rviz.mp4", SCREEN)}
    times, count = open(folder / "times.csv", "w"), 0

    def on_follow(msg):
        nonlocal count
        out["follow"].stdin.write(bytes(msg.data))
        for name in ("front", "rviz"):
            out[name].stdin.write(latest[name].tobytes())
        print(f"{time.time():.3f},{msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9:.3f}", file=times, flush=True)
        count += 1

    rclpy.init()
    node = rclpy.create_node("video")
    node.create_subscription(Image, "/follow_cam/image_raw", on_follow, 50)
    node.create_subscription(Image, "/front_cam/image_raw", lambda m: latest.update(front=np.frombuffer(bytes(m.data), np.uint8)), 5)
    print("recording", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    grab.terminate()
    for process in out.values():
        process.stdin.close()
        process.wait()
    print(f"{count} frames in {folder}")


def steps_of(log):
    """The command, and what the panel shows from which moment on: [(time, kind, text)]. The log's times are whole seconds."""
    day, command, steps = time.strftime("%Y-%m-%d ", time.localtime(log.stat().st_mtime)), "", []
    for e in map(json.loads, log.read_text().splitlines()):
        at = time.mktime(time.strptime(day + e["time"], "%Y-%m-%d %H:%M:%S"))
        if e["event"] == "job":
            command = e["command"]
        elif e["event"] in ("answer", "seen"):
            steps.append((at, "thought", e["seconds"]))
        elif e["event"] == "start":
            told = ", ".join(str(v) for v in e["args"].values())
            steps.append((at, "start", f"{e['skill']}({told})"))
        elif e["event"] == "skill":
            steps.append((at, "ok" if e["success"] else "failed", e["message"]))
    return command, steps


def panel(command, steps, size):
    """What Qwen was told and did so far: the newest step at the bottom."""
    from PIL import Image as Picture, ImageDraw, ImageFont
    font = lambda points, bold=False: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf", points)
    picture = Picture.new("RGB", size, (18, 21, 26))
    draw, lines, thought = ImageDraw.Draw(picture), [], 0.0
    for _, kind, text in steps:
        if kind == "thought":
            thought += text
        elif kind == "start":
            lines.append([text, f"Qwen thought for {thought:.0f} s (cut)", "running", ""])
            thought = 0.0
        elif lines:
            lines[-1][2:] = [kind, text]
    draw.text((24, 16), "Told:", font=font(24), fill=(150, 160, 170))
    draw.text((100, 16), f"\u201c{command}\u201d", font=font(24, True), fill=(255, 255, 255))
    for row, (skill, note, state, text) in enumerate(lines[-5:]):
        y, number = 64 + 66 * row, max(0, len(lines) - 5) + row + 1
        colour = {"running": (255, 190, 60), "ok": (90, 210, 120), "failed": (240, 90, 80)}[state]
        draw.ellipse((26, y + 7, 40, y + 21), fill=colour)
        draw.text((54, y), f"{number}. {skill}", font=font(22, True), fill=(235, 238, 242))
        draw.text((size[0] - 24, y + 3), note, font=font(17), fill=(130, 140, 150), anchor="ra")
        draw.text((54, y + 30), "..." if state == "running" else textwrap.shorten(text, 110, placeholder=" ..."), font=font(17), fill=(170, 180, 190))
    return np.array(picture)


def make(folder, log):
    """Left: behind the robot, and the panel. Right: front camera above RViz2."""
    rows = [[float(v) for v in line.split(",")] for line in (folder / "times.csv").read_text().splitlines()]
    command, steps = steps_of(log) if log else ("", [])
    views = {name: cv2.VideoCapture(str(folder / f"{name}.mp4")) for name in ("follow", "front", "rviz")}
    brighter = (255 * (np.arange(256) / 255) ** (1 / 1.3)).astype(np.uint8)
    out, shown, text = writer(folder / "video.mp4", (1920, 1080), 23, "medium"), -1, None
    frame = np.zeros((1080, 1920, 3), np.uint8)

    def label(words, x, y):
        cv2.rectangle(frame, (x, y), (x + 14 + 11 * len(words), y + 32), (18, 21, 26), -1)
        cv2.putText(frame, words, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    last, used = None, 0
    for wall, sim in rows:
        pictures = {name: view.read()[1] for name, view in views.items()}
        if any(p is None for p in pictures.values()):
            break
        if sim == last:                                # the same moment again, sent while time stands still
            continue
        last, used = sim, used + 1
        pictures = {name: p[:, :, ::-1] for name, p in pictures.items()}
        frame[:675, :1200] = cv2.resize(cv2.LUT(pictures["follow"], brighter), (1200, 675), interpolation=cv2.INTER_AREA)
        frame[:540, 1200:] = cv2.resize(cv2.LUT(pictures["front"], brighter), (720, 540), interpolation=cv2.INTER_LINEAR)
        frame[540:, 1200:] = cv2.resize(pictures["rviz"][RVIZ], (720, 540), interpolation=cv2.INTER_AREA)
        now = sum(s[0] <= wall for s in steps)
        if now != shown:
            shown, text = now, panel(command, steps[:now], (1200, 405))
        frame[675:, :1200] = text
        label("Behind the robot", 0, 0), label("Front camera (what Qwen and the arm use)", 1200, 0), label("RViz2: map, route, driven path", 1200, 540)
        label(f"{(sim - rows[0][1]) // 60:.0f}:{(sim - rows[0][1]) % 60:04.1f}", 1100, 0)
        out.stdin.write(frame.tobytes())
    out.stdin.close()
    out.wait()
    print(f"{folder / 'video.mp4'}: {used / FPS:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("record", "make"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--screen", default=":77")
    ap.add_argument("--log", type=Path)
    args = ap.parse_args()
    record(args.folder, args.screen) if args.what == "record" else make(args.folder, args.log)
