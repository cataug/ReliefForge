#!/usr/bin/env bash

set -euo pipefail

ROOT=/home/tahiti/ReliefForge
V5="$ROOT/ReliefForge_5_0"
PY="$ROOT/.venv_rfbench/bin/python"

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CMD="${1:-status}"
shift || true

case "$CMD" in

    prepare)
        "$PY" -u "$V5/src/prepare.py" "$@"
        ;;

    smoke)
        "$PY" -u "$V5/src/engine.py" run \
            --mode smoke "$@"
        ;;

    full)
        "$PY" -u "$V5/src/engine.py" run \
            --mode full "$@"
        ;;

    plan)
        "$PY" -u "$V5/src/engine.py" plan \
            --mode full "$@"
        ;;

    status)
        "$PY" -u "$V5/src/engine.py" status
        ;;

    stats)
        "$PY" -u "$V5/src/engine.py" stats
        ;;

    figures)
        "$PY" -u "$V5/src/figures.py"
        ;;

    report)
        "$PY" -u "$V5/src/engine.py" stats
        "$PY" -u "$V5/src/figures.py"
        ;;

    *)
        echo "Usage:"
        echo "  $0 prepare"
        echo "  $0 smoke --workers 8"
        echo "  $0 plan"
        echo "  $0 full --workers 16"
        echo "  $0 status"
        echo "  $0 report"
        exit 1
        ;;
esac
