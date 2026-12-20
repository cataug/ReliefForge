#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = adaptive ]; then
 export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
fi
cd /home/tahiti/ReliefForge/ReliefForgeBench_v2_5313536702
/home/tahiti/ReliefForge/.venv_rfbench/bin/python -u -m rfbench "$@"
