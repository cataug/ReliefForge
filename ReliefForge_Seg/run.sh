#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "$0")" && pwd -P)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUTF8=1
unset PYTHONHOME PYTHONPATH
if [ -f "$s/FILES.sha256" ]; then (cd "$s" && sha256sum --quiet -c FILES.sha256); fi
exe=""
for p in "${PYTHON:-$s/.venv/bin/python}" "$s/../.venv_rfbench/bin/python" python3; do
 if command -v "$p" >/dev/null && "$p" -c 'import numpy,scipy,skimage,PIL,sys; assert sys.version_info>=(3,10)' >/dev/null 2>&1; then exe="$p"; break; fi
done
if [ -z "$exe" ]; then echo "Run bash $s/setup.sh first";exit 2;fi
case "${1:-}" in
 train|predict|benchmark) script=train.py ;;
 test) script=selftest.py;shift ;;
 evaluate) script=evaluate.py;shift ;;
 compare) script=../compare.py;shift ;;
 sam) script=sam_auto.py;shift ;;
 *) script=run.py ;;
esac
exec timeout -k 15s "${RF_TOTAL_TIMEOUT:-86400}" "$exe" -Bu "$s/src/$script" "$@"
