#!/usr/bin/env bash
set -euo pipefail

D=/home/tahiti/ReliefForge/ReliefForge_6_0
R="$D/work/full/CPU_RUNNER"
PY=/home/tahiti/ReliefForge/.venv_rfbench/bin/python

cd "$D"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "========== REPAIR DEEPLAB =========="

"$PY" -u - <<'PY'
from pathlib import Path
import py_compile

r = Path("work/full/CPU_RUNNER")

src = r / "learning_cpu.py"
dst = r / "learning_repaired.py"

s = src.read_text()

anchor = "        opt.zero_grad(set_to_none=True)"

if s.count(anchor) != 1:
    raise RuntimeError("Unexpected learning_cpu.py structure")

patch = """
        if m == "DeepLabV3Plus":
            x2, y2 = tile(
                tr[rng.integers(len(tr))],
                90000 + j,
                seed * 100000 + 50000 + j
            )

            X = torch.cat(
                [X, torch.from_numpy(x2[None]).cpu()],
                dim=0
            )

            Y = torch.cat(
                [Y, torch.from_numpy(y2[None]).cpu()],
                dim=0
            )
"""

s = s.replace(anchor, patch + "\n" + anchor)

dst.write_text(s)
py_compile.compile(str(dst), doraise=True)

p = (r / "parallel.py").read_text()

if "import learning_cpu" not in p:
    raise RuntimeError("Unexpected parallel.py structure")

p = p.replace(
    "import learning_cpu",
    "import learning_repaired as learning_cpu"
)

p = p.replace(
    "MAX_WORKERS = 6",
    "MAX_WORKERS = 4"
)

target = r / "parallel_repaired.py"
target.write_text(p)

py_compile.compile(str(target), doraise=True)

print("[OK] DeepLabV3Plus batch size = 2")
print("[OK] Other architectures unchanged")
print("[OK] Original scripts preserved")
PY

echo "========== DEEPLAB SMOKE TEST =========="

"$PY" -u - <<'PY'
import sys
import torch

sys.path.insert(0, "work/full/CPU_RUNNER")

import learning_repaired as lr

torch.set_num_threads(2)

for k in [1, 2]:
    net = lr.model("DeepLabV3Plus", k)
    net.train()

    x = torch.randn(2, 3, 224, 224)

    y = lr.predict(net, x)

    loss = y.square().mean()

    loss.backward()

    print(
        "[PASS] DeepLabV3Plus",
        "classes=", k,
        "output=", tuple(y.shape)
    )
PY

echo "========== DOWNLOAD DINO WEIGHTS =========="

unset HF_HUB_OFFLINE
unset TRANSFORMERS_OFFLINE

export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=30

"$PY" -u - <<'PY'
import sys
import gc
import torch
import traceback

sys.path.insert(0, "work/full/CPU_RUNNER")

import learning_repaired as lr

torch.set_num_threads(2)

for name in ["dinov2", "dinov3"]:

    print("\n[DOWNLOAD]", name, flush=True)

    try:
        net = lr.model(name, 1)
        net.eval()

        with torch.no_grad():
            x = torch.randn(1, 3, 224, 224)
            y = lr.predict(net, x)

        print(
            "[PASS]", name,
            "output=", tuple(y.shape),
            "parameters=", sum(
                p.numel() for p in net.parameters()
            )
        )

        del net
        gc.collect()

    except Exception:
        print("[DOWNLOAD FAILED]", name)
        traceback.print_exc()

print("\n[DOWNLOAD STAGE FINISHED]")
PY

echo "========== WAIT FOR CURRENT RUN =========="

while ! flock -n "$D/work/full/lock" -c true; do

    echo "[$(date +%T)] Current scheduler is working."

    echo "Completed:"
    find "$D/work/full/MODELS" \
        -maxdepth 1 -name '*.csv' | wc -l

    echo "Failed:"
    find "$D/work/full/MODELS" \
        -maxdepth 1 -name '*.error' | wc -l

    sleep 30
done

echo "========== RETRY INCOMPLETE TASKS =========="

"$PY" -u "$R/parallel_repaired.py" \
    2>&1 | tee -a "$R/repair.log"

echo "========== UPDATE REPORT =========="

bash run.sh report
