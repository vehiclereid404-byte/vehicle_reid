"""CPU training pilots/segments with independent time and memory watchdogs.

This is a partial training run, not a full epoch. All files and telemetry are local.
The system free percentage is macOS memory_pressure's estimate, not unused RAM.
Temperature cannot be monitored here. Sampling cannot prevent brief overshoots.
"""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import runpy
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
LIMIT_MIB = 1024
LIMIT_SECONDS = 120


def system_memory():
    pressure = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=3)
    vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=3)
    free = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure)
    page = re.search(r"page size of (\d+) bytes", vm)
    swaps = re.search(r"Swapouts:\s*(\d+)", vm)
    if not all((free, page, swaps)):
        raise RuntimeError("System memory monitoring unavailable; stopping conservatively.")
    return {"system_free_percent": int(free[1]),
            "swapouts_mib": int(swaps[1]) * int(page[1]) / 1024**2}


def stop_reason(sample, initial):
    if sample["system_free_percent"] < 20:
        return "system_memory_low"
    if sample["swapouts_mib"] - initial["swapouts_mib"] > 256:
        return "system_swapouts_increased"
    return None


def stop_worker(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def worker(args, directory):
    try:
        os.nice(10)
    except PermissionError:
        print("Scheduling priority cannot be changed in this sandbox; CPU threads remain limited to two.", flush=True)
    def watch():
        while True:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
            if peak > LIMIT_MIB:
                (directory / "memory_stop.json").write_text(json.dumps({"peak_mib": peak}))
                os._exit(124)
            time.sleep(0.05)
    threading.Thread(target=watch, daemon=True).start()
    if args.chunk:
        sys.argv = ["osnet_train_chunk", "--run", args.run]
        if args.resume:
            sys.argv.append("--resume")
        if args.steps:
            sys.argv.extend(["--steps", str(args.steps)])
        runpy.run_module("src.reid.osnet_train_chunk", run_name="__main__")
        return
    sys.argv = ["osnet_train", "--train", "--run", args.run, "--device", "cpu",
                "--epochs", "1", "--identities", "2", "--crops", "2", "--max-steps", "50"]
    runpy.run_module("src.reid.osnet_train", run_name="__main__")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--chunk", action="store_true", help="Save resumable progress; stop training after about 90 seconds")
    parser.add_argument("--resume", action="store_true", help="Continue the same chunk run")
    parser.add_argument("--steps", type=int, help="Optional per-segment test limit")
    parser.add_argument("--session", help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run) or sys.platform != "darwin":
        parser.error("Use a simple alphanumeric run name on macOS.")
    if (args.resume or args.steps is not None) and not args.chunk:
        parser.error("--resume and --steps require --chunk")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    directory = ROOT / "outputs/osnet_training_check" / args.run
    if args.chunk:
        from datetime import datetime
        args.session = args.session or datetime.now().strftime("segment_%Y%m%d_%H%M%S_%f")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.session):
            parser.error("Invalid session name")
        directory = directory / args.session
    if args.worker:
        worker(args, directory)
        return
    model_out = ROOT / "models/reid/osnet" / args.run
    if directory.exists() or (not args.resume and model_out.exists()):
        raise SystemExit("Run name already exists. Choose a new name.")
    if args.resume and not (model_out / "last.pt").is_file():
        raise SystemExit("No resumable checkpoint for this run.")
    import fcntl
    lock_dir = ROOT / "outputs/osnet_training_check"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir / f".{args.run}.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("This run is already active.")
    initial = system_memory()
    if stop_reason(initial, initial):
        raise SystemExit("Insufficient system memory to start.")
    directory.mkdir(parents=True)
    environment = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                       VECLIB_MAXIMUM_THREADS="2", MKL_NUM_THREADS="2")
    start = time.monotonic()
    status, samples = "starting", []
    mode = "resumable segment" if args.chunk else "50-update pilot"
    print(f"CPU {mode}; {LIMIT_MIB} MiB worker limit; {LIMIT_SECONDS} s wall limit.", flush=True)
    command = [sys.executable, "-u", "-m", "src.reid.local_guarded_train", "--run", args.run, "--worker"]
    if args.chunk:
        command.extend(["--chunk", "--session", args.session])
    if args.resume:
        command.append("--resume")
    if args.steps:
        command.extend(["--steps", str(args.steps)])
    with (directory / "training.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=log, stderr=subprocess.STDOUT)
        timed_out = threading.Event()
        def deadline():
            timed_out.set()
            if process.poll() is None:
                process.kill()
        timer = threading.Timer(LIMIT_SECONDS, deadline)
        timer.daemon = True
        timer.start()
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed >= LIMIT_SECONDS:
                    status = "stopped_time_limit"
                    break
                sample = {"elapsed_seconds": round(elapsed, 2), **system_memory()}
                samples.append(sample)
                with (directory / "system_memory.jsonl").open("a") as f:
                    f.write(json.dumps(sample) + "\n")
                reason = stop_reason(sample, initial)
                if reason:
                    status = "stopped_" + reason
                    break
                print(json.dumps(sample), flush=True)
                time.sleep(2)
            else:
                status = "completed" if process.returncode == 0 else "worker_failed"
        except BaseException:
            status = "stopped_monitor_error_or_interrupt"
            raise
        finally:
            timer.cancel()
            stop_worker(process)
            if timed_out.is_set():
                status = "stopped_time_limit"
            elif (directory / "memory_stop.json").exists():
                status = "stopped_worker_memory_limit"
            report = {"status": status, "exit_code": process.returncode,
                      "elapsed_seconds": round(time.monotonic() - start, 2),
                      "worker_memory_limit_mib": LIMIT_MIB, "wall_limit_seconds": LIMIT_SECONDS,
                      "system_free_percent_min": min((s["system_free_percent"] for s in samples), default=None),
                      "swapouts_growth_mib": max((s["swapouts_mib"] - initial["swapouts_mib"] for s in samples), default=0),
                      "temperature_monitored": False, "worker_exited": process.poll() is not None}
            (directory / "monitor_report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)
    if status != "completed":
        raise SystemExit("Pilot stopped; inspect monitoring and training logs.")


if __name__ == "__main__":
    main()
