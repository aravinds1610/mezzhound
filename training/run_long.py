"""Long training run that looks after the laptop.   python3 training/run_long.py NAME UPDATES [train_arm.py options ...]

Starts training/train.sh, checks temperatures every 5 s and pauses the training while the GPU or CPU is too hot.
Writes runs/NAME.log (the trainer's own output) and, every 10 minutes, a report to runs/NAME_health.log."""
import os, re, signal, statistics as st, subprocess, sys, time
from pathlib import Path

GPU_HOT, CPU_HOT, REPORT = 84, 97, float(os.environ.get("REPORT_S", 600))   # degrees C, seconds
GPU_COOL, CPU_COOL = 72, 95      # to resume; this CPU averages 92-93 C under light load in performance mode, so its margin is small
HERE = Path(__file__).resolve().parent
name, updates, extra = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
runs = HERE / "runs"; runs.mkdir(exist_ok=True)
log, health = runs / f"{name}.log", open(runs / f"{name}_health.log", "a", buffering=1)
CPU = next(h / "temp1_input" for h in Path("/sys/class/hwmon").iterdir() if (h / "name").read_text().strip() == "coretemp")
AC = next(Path("/sys/class/power_supply").glob("A*/online"))
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, file=health)


def sample():
    q = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20).stdout
    t, use, watt, mem = (float(x) for x in q.split(","))
    ram = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 2**20
    return dict(gpu=t, use=use, watt=watt, vram=mem / 1024, cpu=int(CPU.read_text()) / 1000, ram=ram)


def progress():
    """Averages of the last 50 updates."""
    text = log.read_text(errors="replace")
    last = lambda key: (lambda v: st.mean(v[-50:]) if v else float("nan"))([float(x) for x in re.findall(key + r":\s*(-?[\d.]+|nan)", text)])
    its = re.findall(r"Learning iteration (\d+)/(\d+)", text)
    if not its:
        return "still starting"
    fell, done = last("Episode_Termination/base_contact") + last("Episode_Termination/head_contact"), last("Episode_Termination/time_out")
    return (f"update {its[-1][0]}/{its[-1][1]}, {last('Iteration time'):.1f} s each | attempts ending in a fall {100 * fell / max(fell + done, 1e-9):.0f}%, "
            f"reward {last('Mean reward'):.1f}, attempt length {last('Mean episode length') * 0.02:.1f} s, stairs level {last('Curriculum/terrain_levels'):.2f}, "
            f"speed error {last('error_vel_xy'):.2f}, turn error {last('error_vel_yaw'):.2f}, randomness {last('Mean action std'):.2f}")


def report(rows, paused):
    if rows:
        top = lambda k: f"{st.mean(r[k] for r in rows):.0f} avg {max(r[k] for r in rows):.0f} max"
        say(f"HEALTH GPU {top('gpu')} C, {top('use')} %, {top('watt')} W, video memory max {max(r['vram'] for r in rows):.1f} GB | CPU {top('cpu')} C | "
            f"free RAM min {min(r['ram'] for r in rows):.0f} GB | paused {paused:.0f} s | mains {'on' if AC.read_text().strip() == '1' else 'OFF'}")
    say("PROGRESS", progress())


def stop_group():
    """Ends whatever is left of the trainer: wakes it, asks it to quit, kills it after 20 s."""
    for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 5)):
        try:
            os.killpg(job.pid, sig); os.killpg(job.pid, signal.SIGCONT)
            for _ in range(wait * 10):
                job.poll(); os.killpg(job.pid, 0); time.sleep(0.1)          # raises once the group is gone
        except ProcessLookupError:
            return


def quit_on(sig, _):
    raise SystemExit(f"supervisor got {signal.Signals(sig).name}")


env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
caught = [s for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT) if signal.getsignal(s) != signal.SIG_IGN]   # keeps nohup working
for s in caught:
    signal.signal(s, quit_on)
cpus, rows, hot, stopped, mark, paused, begin, job, why = [], [], 0, 0, 0, 0.0, time.time(), None, ""
try:
    job = subprocess.Popen(["nice", "-n", "10", "./train.sh", "--output", f"runs/{name}", "--updates", str(updates), *extra], cwd=HERE, env=env,
                           stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    say("START", name, updates, "updates", *extra, "| process group", job.pid)
    while job.poll() is None:
        time.sleep(5)
        try:
            r = sample()
        except Exception as e:
            say("WARNING no reading:", repr(e))
        else:
            rows.append(r); cpus = (cpus + [r["cpu"]])[-6:]                      # the last 30 s; single readings jump about
            hot = hot + 1 if r["gpu"] >= GPU_HOT or r["cpu"] >= CPU_HOT else 0
            if not stopped and hot >= 7:                                         # 7 readings 5 s apart: too hot for 30 s on end
                os.killpg(job.pid, signal.SIGSTOP); stopped = mark = time.time()
                say(f"PAUSE too hot: GPU {r['gpu']:.0f} C, CPU {r['cpu']:.0f} C")
            elif stopped and time.time() - stopped >= 30 and r["gpu"] <= GPU_COOL and st.mean(cpus) <= CPU_COOL:
                os.killpg(job.pid, signal.SIGCONT); paused += time.time() - mark; stopped = hot = 0
                say(f"RESUME cooled down: GPU {r['gpu']:.0f} C, CPU {st.mean(cpus):.0f} C average over 30 s")
        if time.time() - begin >= REPORT:
            if stopped:
                paused += time.time() - mark; mark = time.time()
            report(rows, paused); rows, paused, begin = [], 0.0, time.time()
except BaseException as e:
    why = str(e) or repr(e)
    raise
finally:
    for s in caught:
        signal.signal(s, signal.SIG_IGN)                                         # a second signal must not cut the clean-up short
    if job:
        stop_group()
    try:
        report(rows, paused + (time.time() - mark if stopped else 0))
    except Exception as e:
        say("WARNING no final report:", repr(e))
    ok = not why and job and job.returncode == 0 and "[train] DONE" in log.read_text(errors="replace")
    say("END OK" if ok else f"END FAILED, {why or f'exit {job.returncode}'}, see {log}")
