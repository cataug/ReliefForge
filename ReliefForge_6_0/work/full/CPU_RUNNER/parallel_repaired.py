#!/usr/bin/env python3

import os
import sys
import time
import json
import fcntl
import traceback
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path("/home/tahiti/ReliefForge")
PROJECT = ROOT / "ReliefForge_6_0"
OUT = PROJECT / "work/full"
RUNNER = OUT / "CPU_RUNNER"
MODELS = OUT / "MODELS"
LOGS = RUNNER / "logs"

MODELS.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)

MAX_WORKERS = 4
THREADS = 4
CPU_LIMIT = 85.0
RAM_RESERVE = 12.0
POLL = 10

METHODS = [
    "unet",
    "attention",
    "UnetPlusPlus",
    "FPN",
    "DeepLabV3Plus",
    "segformer0",
    "segformer2",
    "convnext",
    "dinov2",
    "dinov3",
]

def log(*args):
    print(
        datetime.now().strftime("[%H:%M:%S]"),
        *args,
        flush=True
    )

def cpu_sample():
    vals = list(map(
        int,
        Path("/proc/stat").read_text()
        .splitlines()[0].split()[1:9]
    ))
    return sum(vals), vals[3] + vals[4]

def ram_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    return 0.0

def key(job):
    task, method, seed = job
    return f"{task}_{method}_{seed}"

def worker(task, method, seed):
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(RUNNER))

    import torch
    import learning_repaired as learning_cpu

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)

    seed = int(seed)
    job = (task, method, seed)
    name = key(job)
    path = MODELS / (name + ".csv")
    error = MODELS / (name + ".error")

    if path.exists():
        log("SKIP DONE", name)
        return

    log(
        "START", name,
        "threads", THREADS,
        "pid", os.getpid()
    )

    try:
        learning_cpu.fit(
            task,
            method,
            seed,
            MODELS,
            path,
            False
        )

        error.unlink(missing_ok=True)
        log("DONE", name)

    except Exception:
        error.write_text(traceback.format_exc())
        traceback.print_exc()
        raise

def aggregate():
    import pandas as pd

    files = sorted(MODELS.glob("*.csv"))
    frames = []

    for f in files:
        try:
            d = pd.read_csv(f)
            if not d.empty:
                frames.append(d)
        except Exception as exc:
            log("CSV ERROR", f.name, exc)

    if not frames:
        return

    d = pd.concat(frames, ignore_index=True)

    stats = OUT / "STATS"
    stats.mkdir(exist_ok=True)

    tmp = stats / "neural.csv.tmp"
    d.to_csv(tmp, index=False)
    tmp.replace(stats / "neural.csv")

    metrics = [
        c for c in [
            "iou", "dice", "precision",
            "recall", "fpr", "mcc"
        ] if c in d.columns
    ]

    summary = (
        d.groupby(["task", "method"])[metrics]
        .mean()
        .round(5)
    )

    summary.to_csv(stats / "neural_summary.csv")

    print("\n========== CURRENT RESULTS ==========")
    print(summary.to_string(), flush=True)

def main():
    import pandas as pd

    lock = open(OUT / "lock", "a")

    try:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        sys.exit(
            "ReliefForge is already running. Stop the old runner first."
        )

    if not (RUNNER / "learning_cpu.py").exists():
        sys.exit("Missing CPU_RUNNER/learning_cpu.py")

    vision = pd.read_csv(OUT / "STATS/vision.csv")

    if vision.groupby("digest").split.nunique().max() > 1:
        sys.exit("VISION split leakage")

    jobs = [
        (task, method, seed)
        for seed in range(3)
        for method in METHODS
        for task in ["synthetic", "vision"]
    ]

    total = len(jobs)

    queue = [
        j for j in jobs
        if not (MODELS / (key(j) + ".csv")).exists()
    ]

    queue.sort(
        key=lambda j: not (
            MODELS / (key(j) + ".cpu.pt")
        ).exists()
    )

    done = total - len(queue)
    failed = []
    active = {}

    env = os.environ.copy()

    env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    })

    log("ReliefForge E06 parallel CPU scheduler")
    log("CPU logical cores", os.cpu_count())
    log("MAX WORKERS", MAX_WORKERS)
    log("THREADS EACH", THREADS)
    log("CPU LIMIT", CPU_LIMIT)
    log("RAM RESERVE", RAM_RESERVE, "GiB")
    log("TOTAL", total, "EXISTING", done)

    last_cpu = cpu_sample()
    started = time.monotonic()

    try:
        while queue or active:
            time.sleep(2 if not active else POLL)

            current_cpu = cpu_sample()
            delta = current_cpu[0] - last_cpu[0]
            idle = current_cpu[1] - last_cpu[1]

            cpu = 100.0 * (
                1.0 - idle / max(delta, 1)
            )

            last_cpu = current_cpu
            ram = ram_available()

            changed = False

            for name in list(active):
                proc, fh, launch = active[name]
                rc = proc.poll()

                if rc is None:
                    continue

                fh.close()
                del active[name]

                elapsed = time.monotonic() - launch

                if rc == 0 and (
                    MODELS / (name + ".csv")
                ).exists():
                    done += 1
                    log(
                        "DONE", name,
                        f"{elapsed/60:.1f} min"
                    )
                    changed = True
                else:
                    failed.append(name)
                    log(
                        "FAILED", name,
                        "exit", rc,
                        "log", LOGS / (name + ".log")
                    )

            if changed:
                aggregate()

            can_start = (
                queue
                and len(active) < MAX_WORKERS
                and ram > RAM_RESERVE + 4
                and (cpu < CPU_LIMIT or not active)
            )

            if can_start:
                job = queue.pop(0)
                name = key(job)
                fh = open(LOGS / (name + ".log"), "a")

                proc = subprocess.Popen(
                    [
                        "nice", "-n", "10",
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--worker",
                        job[0],
                        job[1],
                        str(job[2])
                    ],
                    cwd=PROJECT,
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT
                )

                active[name] = (
                    proc, fh, time.monotonic()
                )

                log("LAUNCH", name, "PID", proc.pid)

            status = {
                "total": total,
                "done": done,
                "failed": failed,
                "active": {
                    n: p.pid
                    for n, (p, f, t) in active.items()
                },
                "queued": len(queue),
                "cpu_percent": round(cpu, 1),
                "ram_available_gib": round(ram, 2),
                "elapsed_min": round(
                    (time.monotonic() - started)/60, 2
                )
            }

            tmp = RUNNER / "status.tmp"
            tmp.write_text(json.dumps(status, indent=2))
            tmp.replace(RUNNER / "status.json")

            log(
                f"GLOBAL {done}/{total}",
                f"({100*done/total:.1f}%)",
                f"running={len(active)}",
                f"queued={len(queue)}",
                f"failed={len(failed)}",
                f"CPU={cpu:.0f}%",
                f"RAM={ram:.1f}GiB",
                f"elapsed={status['elapsed_min']:.1f}min"
            )

            for name in active:
                try:
                    with open(
                        LOGS / (name + ".log"),
                        "rb"
                    ) as f:
                        f.seek(0, 2)
                        f.seek(max(0, f.tell() - 1500))
                        lines = f.read().decode(
                            errors="replace"
                        ).strip().splitlines()

                    if lines:
                        log("  ", name, "|", lines[-1][:130])
                except Exception:
                    pass

    except KeyboardInterrupt:
        log("STOP requested. Existing checkpoints preserved.")

        for proc, fh, launch in active.values():
            if proc.poll() is None:
                proc.terminate()

        for proc, fh, launch in active.values():
            proc.wait()
            fh.close()

        aggregate()
        return

    aggregate()

    log("FINISHED", done, "/", total)

    if failed:
        log("FAILED JOBS", failed)

    (OUT / "neural_issues.txt").write_text(
        "\n".join(failed)
    )

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(*sys.argv[2:])
    else:
        main()
