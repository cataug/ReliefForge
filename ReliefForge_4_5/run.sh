#!/usr/bin/env bash
# Linux, Bash. Do not modify the environment of other projects.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
command -v timeout >/dev/null || { echo "Install GNU coreutils (timeout)." >&2; exit 2; }
(cd "$here" && sha256sum --quiet -c FILES.sha256)
if [[ -n "${PYTHON:-}" ]]; then
    candidates=("$PYTHON")
else
    candidates=("$here/.venv/bin/python" "$here/../.venv_rfbench/bin/python" "$HOME/ReliefForge/.venv_rfbench/bin/python" python3 python3.12 python3.11 python3.10)
fi
exe=""
for cand in "${candidates[@]}"; do
    if command -v "$cand" >/dev/null 2>&1 && timeout 30 "$cand" -I -c 'import sys; assert sys.version_info>=(3,10); import numpy,scipy,scipy.ndimage,scipy.optimize,scipy.interpolate' 2>/dev/null; then
        exe="$(command -v "$cand")"; break
    fi
done
if [[ -z "$exe" ]]; then
   echo "Need Python >=3.10 with NumPy and SciPy. Set PYTHON=/absolute/path/bin/python or run bash \"$here/setup.sh\"." >&2
   exit 2
fi
printf 'ReliefForge 4.5.0 | CPU only | %s\n' "$exe"
exec timeout -k 15s "${RF_TOTAL_TIMEOUT:-3600}" "$exe" -Bu "$here/src/server.py" "$@"
