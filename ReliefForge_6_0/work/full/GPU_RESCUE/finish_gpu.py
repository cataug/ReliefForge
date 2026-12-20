#!/usr/bin/env python3

import os
import sys
import time
import json
import fcntl
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path("/home/tahiti/ReliefForge")
PROJECT = ROOT / "ReliefForge_6_0"
OUT = PROJECT / "work/full"
GPU = OUT / "GPU_RESCUE"
MODELS = OUT / "MODELS"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(GPU))

import rescue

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
    "dinov3"
]

ALL = [
    f"{task}_{method}_{seed}"
    for seed in range(3)
    for method in METHODS
    for task in ["synthetic", "vision"]
]

def log(*args):
    print(
        datetime.now().strftime("[%H:%M:%S]"),
        *args,
        flush=True
    )

def gpu_queue():
    return {
        "total": 60,
        "active": {},
        "queued": 0,
        "failed": [
            name for name in ALL
            if not (MODELS / (name + ".csv")).exists()
        ]
    }

original_build = rescue.build_module

def build_module():
    original_build()

    p = GPU / "learning_gpu.py"
    s = p.read_text()

    anchor = '        torch.cuda.set_rng_state(state["cuda"])'

    if anchor not in s:
        raise RuntimeError("Unexpected checkpoint code")

    s = s.replace(
        anchor,
        '''        if state.get("cuda") is not None:
            torch.cuda.set_rng_state(state["cuda"])
        print(
            "[RESUME GPU]",
            checkpoint.name,
            "step", start,
            flush=True
        )'''
    )

    compile(s, str(p), "exec")
    p.write_text(s)

    log("[OK] GPU training module ready")

def import_checkpoints():
    import torch

    target_dir = GPU / "MODELS"
    target_dir.mkdir(exist_ok=True)

    def step(p):
        if not p.exists():
            return -1
        try:
            state = torch.load(
                p,
                map_location="cpu",
                weights_only=True
            )
            n = int(state["step"])
            del state
            return n
        except Exception as exc:
            log("[INVALID CHECKPOINT]", p.name, str(exc))
            return -1

    imported = 0

    for name in ALL:

        if (MODELS / (name + ".csv")).exists():
            continue

        dst = target_dir / (name + ".pt")

        candidates = [
            MODELS / (name + ".cpu.pt"),
            MODELS / (name + ".pt")
        ]

        best = step(dst)

        for src in candidates:
            if not src.exists():
                continue

            n = step(src)

            if n > best:
                tmp = dst.with_suffix(".transfer")
                shutil.copy2(src, tmp)
                tmp.replace(dst)

                log(
                    "[CPU -> GPU]",
                    name,
                    f"step={n}/1200"
                )

                best = n
                imported += 1

    log("[CHECKPOINT TRANSFERS]", imported)

def report():
    import pandas as pd

    files = [
        MODELS / (name + ".csv")
        for name in ALL
        if (MODELS / (name + ".csv")).exists()
    ]

    print("\n========== FINAL STATUS ==========")
    print("Completed:", len(files), "/ 60")

    if not files:
        return

    d = pd.concat(
        [pd.read_csv(f) for f in files],
        ignore_index=True
    )

    stats = OUT / "STATS"
    stats.mkdir(exist_ok=True)

    d.to_csv(
        stats / "neural.csv",
        index=False
    )

    metrics = [
        c for c in [
            "iou",
            "dice",
            "precision",
            "recall",
            "fpr",
            "mcc"
        ] if c in d.columns
    ]

    summary = (
        d.groupby(["task", "method"])[metrics]
        .mean()
        .round(5)
    )

    summary.to_csv(
        stats / "neural_summary.csv"
    )

    print("\n========== NEURAL RESULTS ==========")
    print(summary.to_string())

    missing = [
        name for name in ALL
        if not (MODELS / (name + ".csv")).exists()
    ]

    (OUT / "neural_issues.txt").write_text(
        "\n".join(missing)
    )

    print("\n========== MISSING ==========")

    for name in missing:
        print(name)

    print("\nRemaining:", len(missing))
    print("Output:", stats)

def main():

    cpu_lock = open(OUT / "lock", "a")

    try:
        fcntl.flock(
            cpu_lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        sys.exit(
            "CPU scheduler still running. "
            "Stop it with Ctrl+C first."
        )

    check = open(GPU / "rescue.lock", "a")

    try:
        fcntl.flock(
            check,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        sys.exit(
            "Old GPU Rescue still running. "
            "Stop it with Ctrl+C first."
        )

    fcntl.flock(check, fcntl.LOCK_UN)
    check.close()

    completed = sum(
        (MODELS / (name + ".csv")).exists()
        for name in ALL
    )

    log("========== RELIEFFORGE GPU FINISHER ==========")
    log("Total:", len(ALL))
    log("Previously completed:", completed)
    log("Remaining:", len(ALL) - completed)
    log("GPU workers: 2")
    log("VRAM reserve: 4096 MiB")
    log("CPU training: disabled")

    import_checkpoints()

    rescue.scheduler_status = gpu_queue
    rescue.build_module = build_module

    rescue.MAX_WORKERS = 2
    rescue.RESERVE = 4096
    rescue.POLL = 5

    rescue.main()

    report()

if __name__ == "__main__":
    main()
