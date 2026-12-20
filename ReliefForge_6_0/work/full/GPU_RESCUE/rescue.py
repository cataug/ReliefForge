#!/usr/bin/env python3

import os
import sys
import time
import json
import fcntl
import traceback
import subprocess
import shutil
from pathlib import Path
from datetime import datetime

ROOT = Path("/home/tahiti/ReliefForge")
PROJECT = ROOT / "ReliefForge_6_0"
OUT = PROJECT / "work/full"
MODELS = OUT / "MODELS"
CPU = OUT / "CPU_RUNNER"
GPU = OUT / "GPU_RESCUE"
LOGS = GPU / "logs"
TEMP = GPU / "MODELS"

for p in [GPU, LOGS, TEMP]:
    p.mkdir(parents=True, exist_ok=True)

RESERVE = 4096
MAX_WORKERS = 2
POLL = 10

ESTIMATE = {
    "DeepLabV3Plus": 3500,
    "dinov2": 2200,
    "dinov3": 2200,
    "unet": 2000,
    "attention": 2200,
    "UnetPlusPlus": 3500,
    "FPN": 3000,
    "segformer0": 3000,
    "segformer2": 4500,
    "convnext": 4000,
}

def log(*args):
    print(
        datetime.now().strftime("[%H:%M:%S]"),
        *args,
        flush=True
    )

def gpu_info():
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", "0",
            "--query-gpu=memory.total,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits"
        ],
        text=True
    ).strip()

    return [int(x.strip()) for x in raw.split(",")]

def parse(name):
    task, method, seed = name.rsplit("_", 2)
    return task, method, int(seed)

def scheduler_status():
    try:
        return json.loads(
            (CPU / "status.json").read_text()
        )
    except Exception:
        return None

def build_module():
    src = (PROJECT / "learning.py").read_text()

    anchor = "        opt.zero_grad(set_to_none=True)"

    if src.count(anchor) != 1:
        raise RuntimeError("Unexpected learning.py")

    patch = """
        if m == "DeepLabV3Plus":
            x2, y2 = tile(
                tr[rng.integers(len(tr))],
                90000 + j,
                seed * 100000 + 50000 + j
            )

            X = torch.cat([
                X,
                torch.from_numpy(x2[None]).cuda()
            ], dim=0)

            Y = torch.cat([
                Y,
                torch.from_numpy(y2[None]).cuda()
            ], dim=0)
"""

    src = src.replace(anchor, patch + "\n" + anchor)
    src = src.replace("% 100 == 0", "% 50 == 0")

    dst = GPU / "learning_gpu.py"

    compile(src, str(dst), "exec")
    dst.write_text(src)

def worker(name, cap):
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(GPU))

    import torch
    import pandas as pd
    import learning_gpu

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    torch.cuda.set_device(0)

    total, free, util, temp = gpu_info()

    if free < RESERVE + cap:
        log("VRAM changed, postpone", name)
        return 75

    torch.cuda.set_per_process_memory_fraction(
        cap / total,
        device=0
    )

    task, method, seed = parse(name)

    target = MODELS / (name + ".csv")
    local = TEMP / (name + ".csv")

    if target.exists():
        return 0

    log(
        "GPU START", name,
        "cap", cap, "MiB",
        "device", torch.cuda.get_device_name(0)
    )

    try:
        learning_gpu.fit(
            task,
            method,
            seed,
            TEMP,
            local,
            False
        )

        d = pd.read_csv(local)

        if d.empty:
            raise RuntimeError("Empty result")

        if set(d["method"]) != {method}:
            raise RuntimeError("Method mismatch")

        if set(d["task"]) != {task}:
            raise RuntimeError("Task mismatch")

        expected = 64 if task == "synthetic" else 98

        if len(d) != expected:
            raise RuntimeError(
                f"Expected {expected} rows, received {len(d)}"
            )

        try:
            os.link(local, target)
        except FileExistsError:
            log("Result already present", name)

        error = MODELS / (name + ".error")

        if error.exists():
            shutil.copy2(
                error,
                LOGS / (name + ".original_error")
            )
            error.unlink(missing_ok=True)

        peak = torch.cuda.max_memory_allocated() / 1024**2

        log("GPU DONE", name, "peak", round(peak), "MiB")

        return 0

    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        return 76

    except Exception:
        (GPU / (name + ".error")).write_text(
            traceback.format_exc()
        )
        traceback.print_exc()
        return 1

def main():
    lock = open(GPU / "rescue.lock", "a")

    try:
        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        sys.exit("GPU rescue already running")

    build_module()

    # Отдельные checkpoint и общие исходные данные VISION
    vision = GPU / "VISION"

    if not vision.exists():
        vision.symlink_to(
            OUT / "VISION",
            target_is_directory=True
        )

    active = {}
    failed = set()
    retries = {}
    completed = set()
    known = set()

    env = os.environ.copy()

    env.update({
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    })

    log("ReliefForge E06 GPU RESCUE")
    log("Independent from CPU scheduler")
    log("Reserve", RESERVE, "MiB")
    log("Maximum GPU workers", MAX_WORKERS)

    try:
        while True:
            status = scheduler_status()

            if status is None:
                log("Waiting for CPU status.json")
                time.sleep(POLL)
                continue

            cpu_active = set(status.get("active", {}))
            cpu_failed = set(status.get("failed", []))

            known.update(cpu_failed)

            for name in list(active):
                proc, fh, started, cap = active[name]
                rc = proc.poll()

                if rc is None:
                    continue

                fh.close()
                del active[name]

                if rc == 0:
                    completed.add(name)
                    log("RECOVERED", name)

                elif rc == 75:
                    log("POSTPONED", name)

                elif rc == 76:
                    retries[name] = retries.get(name, 0) + 1

                    if retries[name] >= 3:
                        failed.add(name)
                        log("OOM LIMIT", name)
                    else:
                        log("RETRY WITH HIGHER CAP", name)

                else:
                    failed.add(name)
                    log("FAILED", name)

                    p = LOGS / (name + ".log")

                    if p.exists():
                        print(
                            p.read_text(errors="replace")[-1200:],
                            flush=True
                        )

            pending = sorted(
                name for name in known
                if name not in active
                and name not in cpu_active
                and name not in failed
                and not (MODELS / (name + ".csv")).exists()
            )

            total, free, util, temp = gpu_info()

            for name in pending:
                if len(active) >= MAX_WORKERS:
                    break

                task, method, seed = parse(name)

                cap = (
                    ESTIMATE.get(method, 3500)
                    + retries.get(name, 0) * 1500
                )

                # Консервативный учёт уже запущенных процессов
                committed = sum(
                    v[3] for v in active.values()
                )

                if free < RESERVE + cap + committed:
                    continue

                if temp >= 80:
                    continue

                fh = open(LOGS / (name + ".log"), "a")

                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--worker",
                        name,
                        str(cap)
                    ],
                    cwd=PROJECT,
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT
                )

                active[name] = (
                    proc, fh, time.monotonic(), cap
                )

                log(
                    "LAUNCH GPU",
                    name,
                    "PID", proc.pid,
                    "CAP", cap, "MiB"
                )

            finished = len(list(MODELS.glob("*.csv")))

            log(
                f"GLOBAL {finished}/60",
                f"({100*finished/60:.1f}%)",
                f"CPU_active={len(cpu_active)}",
                f"GPU_active={len(active)}",
                f"rescued={len(completed)}",
                f"GPU_failed={len(failed)}",
                f"VRAM_free={free}MiB",
                f"GPU_util={util}%",
                f"T={temp}C"
            )

            for name in active:
                p = LOGS / (name + ".log")

                try:
                    lines = p.read_text(
                        errors="replace"
                    ).strip().splitlines()

                    if lines:
                        log(" ", name, "|", lines[-1][:120])

                except Exception:
                    pass

            state = {
                "total_completed": finished,
                "gpu_active": list(active),
                "gpu_recovered": sorted(completed),
                "gpu_failed": sorted(failed),
                "gpu_pending": pending,
                "vram_free": free
            }

            (GPU / "status.json").write_text(
                json.dumps(state, indent=2)
            )

            if finished >= 60 and not active:
                break

            if (
                status.get("queued", 1) == 0
                and not cpu_active
                and not active
                and not pending
            ):
                break

            time.sleep(POLL)

    except KeyboardInterrupt:
        log("Stopping GPU rescue only")

        for proc, fh, started, cap in active.values():
            if proc.poll() is None:
                proc.terminate()

        for proc, fh, started, cap in active.values():
            proc.wait()
            fh.close()

        return

    log("GPU RESCUE FINISHED")
    log("Recovered:", sorted(completed))
    log("Failed:", sorted(failed))

    # Отдельная сводка, не конфликтующая с CPU
    import pandas as pd

    files = sorted(MODELS.glob("*.csv"))

    if files:
        d = pd.concat(
            [pd.read_csv(f) for f in files],
            ignore_index=True
        )

        d.to_csv(GPU / "neural_combined.csv", index=False)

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

        summary.to_csv(GPU / "summary.csv")

        print(summary.to_string())

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        sys.exit(worker(sys.argv[2], int(sys.argv[3])))
    else:
        main()
