#!/usr/bin/env bash
# Five grouped folds, two models. No automatic CUDA use unless requested.
set -euo pipefail
s="$(cd "$(dirname "$0")" && pwd -P)"
run="$s/work/ti34"
out="$s/work/ti_oof"
if [[ ! -f "$run/FILES.sha256" ]];then bash "$s/quick.sh" "${1:-$(dirname "$s")}";fi
if [[ -x "$s/.venv/bin/python" ]];then export PYTHON="$s/.venv/bin/python";fi
bash "$s/run.sh" train --run "$run" --out "$out" --domains ti --weak --mode height --models unet geo \
 --tile 128 --batch 2 --steps 50 --device "${DEVICE:-cpu}" --gpu-gib "${GPU_GIB:-3}"
"${PYTHON:-python3}" -B "$s/tests/check_nn.py" "$run" "$out"
bash "$s/run.sh" compare --run "$run" --trained "$out" --out "$s/work/comparison_oof"
cat "$s/work/comparison_oof/comparison.csv"
