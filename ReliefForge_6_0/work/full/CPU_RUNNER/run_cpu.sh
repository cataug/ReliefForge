#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/tahiti/ReliefForge
D="$ROOT/ReliefForge_6_0"
PY="$ROOT/.venv_rfbench/bin/python"
OUT="$D/work/full"
RUNNER="$OUT/CPU_RUNNER"

cd "$D"

export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "========== RESOURCES =========="
free -h
uptime
nproc

echo "========== EXISTING RESULTS =========="
mkdir -p "$OUT/MODELS"

echo "Completed models:"
find "$OUT/MODELS" -maxdepth 1 -name '*.csv' | wc -l

echo "Checkpoints:"
find "$OUT/MODELS" -maxdepth 1 -name '*.pt' | wc -l

echo "========== BUILD CPU RUNNER =========="

"$PY" -u - <<'PY'
from pathlib import Path
import py_compile
import importlib.util
import torch

src = Path("learning.py")
dst = Path("work/full/CPU_RUNNER/learning_cpu.py")

s = src.read_text()

s = s.replace(
    '''    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA. Run CPU study independently.")
''',
    ''
)

s = s.replace(
    '''        if torch.cuda.mem_get_info()[0] < 10 * 2**30:
            raise RuntimeError("GPU needs >=10 GiB free, rerun neural later")
''',
    ''
)

s = s.replace(
    'torch.set_num_threads(2)',
    'torch.set_num_threads(6)'
)

s = s.replace('.cuda()', '.cpu()')

s = s.replace(
    'torch.cuda.reset_peak_memory_stats()',
    'pass'
)

s = s.replace(
    'torch.cuda.empty_cache()',
    'pass'
)

s = s.replace(
    'torch.cuda.max_memory_allocated()',
    '0'
)

s = s.replace(
    'torch.cuda.get_rng_state()',
    'None'
)

s = s.replace(
    'torch.cuda.set_rng_state(state["cuda"])',
    'pass'
)

s = s.replace('[GPU ', '[CPU ')

s = s.replace(
    '% 100 == 0',
    '% 50 == 0'
)

s = s.replace(
    '    checkpoint = path.with_suffix(".pt")',
    '''    checkpoint = path.with_suffix(".cpu.pt")
    original = path.with_suffix(".pt")
    if not checkpoint.exists() and original.exists():
        import shutil
        shutil.copy2(original, checkpoint)
        print("[IMPORT GPU CHECKPOINT]", original.name, flush=True)'''
)

s = s.replace(
    '        start = state["step"]',
    '''        start = state["step"]
        print("[RESUME]", checkpoint.name, start, flush=True)'''
)

s = s.replace(
    '''        if path.exists():
            continue''',
    '''        if path.exists():
            print(f"[SKIP DONE {j}/{len(jobs)}]", key, flush=True)
            continue'''
)

s = s.replace(
    '''            fit(task, m, seed, folder, path, quick)''',
    '''            fit(task, m, seed, folder, path, quick)
            print(f"[DONE {j}/{len(jobs)}]", key, flush=True)'''
)

if 'torch.cuda.' in s or '.cuda()' in s:
    raise RuntimeError(
        "Unexpected CUDA calls remain. Original code preserved."
    )

dst.write_text(s)
py_compile.compile(str(dst), doraise=True)

print("[OK] CPU runner compiled")
print("[OK] Torch:", torch.__version__)
print("[OK] CUDA visible:", torch.cuda.is_available())
print("[OK] CPU threads: 6")

for name in [
    "torch",
    "torchvision",
    "transformers",
    "timm",
    "segmentation_models_pytorch"
]:
    available = importlib.util.find_spec(name) is not None
    print(
        f"{name:35}",
        "AVAILABLE" if available else "MISSING"
    )
PY

echo "========== START E06 CPU =========="

nice -n 10 "$PY" -u - <<'PY' 2>&1 | tee -a "$RUNNER/cpu_training.log"
import sys
import os
import gc
import fcntl
import traceback
from pathlib import Path

root = Path("/home/tahiti/ReliefForge")
project = root / "ReliefForge_6_0"
out = project / "work/full"
runner = out / "CPU_RUNNER"

sys.path.insert(0, str(project))
sys.path.insert(0, str(runner))

lock = open(out / "lock", "a")

try:
    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )
except BlockingIOError:
    raise SystemExit(
        "Another ReliefForge process is already running."
    )

import torch
import pandas as pd
import learning_cpu

torch.set_num_threads(6)
torch.set_num_interop_threads(1)

print("[DEVICE] CPU")
print("[THREADS]", torch.get_num_threads())
print("[OUTPUT]", out)
print("[MODE] FULL TRAINING")
print("[BUDGET] 1200 updates per model")
print("[PLANNED] 60 model fits")
print("[CHECKPOINT] every 50 updates")

error = None

try:
    learning_cpu.run(root, out, False)
except Exception:
    error = traceback.format_exc()
    print(error)
finally:
    gc.collect()

    files = sorted((out / "MODELS").glob("*.csv"))
    failures = sorted((out / "MODELS").glob("*.error"))

    print("\n========== E06 STATUS ==========")
    print("Completed:", len(files), "/ 60")
    print("Errors:", len(failures))

    if files:
        frames = []

        for f in files:
            try:
                frames.append(pd.read_csv(f))
            except Exception as e:
                print("[READ ERROR]", f.name, e)

        if frames:
            df = pd.concat(frames, ignore_index=True)
            df.to_csv(out / "STATS/neural.csv", index=False)

            metrics = [
                c for c in [
                    "iou", "dice", "precision",
                    "recall", "fpr", "mcc"
                ] if c in df.columns
            ]

            summary = (
                df.groupby(["task", "method"])[metrics]
                .mean()
                .round(5)
            )

            print(summary.to_string())

            summary.to_csv(
                out / "STATS/neural_summary.csv"
            )

    if failures:
        print("\n========== FAILED MODELS ==========")
        for f in failures:
            print(f.name)
            print(f.read_text()[-350:])

    (out / "neural_issues.txt").write_text(error or "")

    print("\n[OUTPUT]", out)

if error:
    raise SystemExit(1)
PY
