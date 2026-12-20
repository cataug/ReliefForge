#!/usr/bin/env bash
# Run from the unpacked subdirectory or from the project root.
set -euo pipefail
s="$(cd "$(dirname "$0")" && pwd -P)"
data="${1:-$(dirname "$s")}"
n="${JOBS:-2}"
out="$s/work/ti34"
bash "$s/setup.sh"
export PYTHON="$s/.venv/bin/python"
bash "$s/run.sh" test
bash "$s/run.sh" run --data "$data" --out "$out" --domains ti --require-ti --jobs "$n"
bash "$s/run.sh" verify --out "$out"
bash "$s/run.sh" compare --run "$out" --out "$s/work/comparison"
cat "$out/SUMMARY.txt"
cat "$out/summary_1d.csv"
printf '\n%s\n%s\n' "$out/Review.html" "$s/work/comparison/RFSeg_Atlas34.html"
