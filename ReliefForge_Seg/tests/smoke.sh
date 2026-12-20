#!/usr/bin/env bash
# Synthetic integration exercise in an empty scratch directory
set -euo pipefail
s="$(cd "$(dirname "$0")/.." && pwd -P)"
: "${PYTHON:=$s/.venv/bin/python}"
export PYTHON
d="$(mktemp -d)"
echo "Smoke test directory $d"
PYTHONPATH="$s/src" "$PYTHON" -B -c 'from selftest import fixtures,Path,sys; fixtures(Path(sys.argv[1]))' "$d"
run() { bash "$s/run.sh" "$@"; }
run run --data "$d" --out "$d/run" --inference --jobs 2
run verify --out "$d/run"
common=(--run "$d/run" --device cpu --steps 2 --batch 2 --tile 96 --fold 0)
run train "${common[@]}" --out "$d/vision" --domains vision --models unet --mode rgb
run predict --run "$d/run" --domains vision --device cpu --split inference --checkpoint "$d/vision/unet/fold0/model.pt" --out "$d/infer"
run train "${common[@]}" --out "$d/distill" --domains micro --mode distill
run train "${common[@]}" --out "$d/joint" --domains micro znse --scheme domain --held znse --mode auto
run evaluate --run "$d/run" --trained "$d/joint" --out "$d/score"
echo "SMOKE PASS $d"
