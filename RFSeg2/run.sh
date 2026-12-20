#!/usr/bin/env bash
set -eu
D="$(cd "$(dirname "$0")" && pwd)"
R="$(cd "$D/.." && pwd)"
for PY in "$R/.venv_rfbench/bin/python" python3 /home/tahiti/Malashin_Projects/.venv_a100/bin/python; do
  if "$PY" -c 'import numpy,scipy,PIL' 2>/dev/null; then
    echo "Python $PY"
    exec "$PY" -Bu "$D/seg.py" --root "$R" "$@"
  fi
done
echo 'Need numpy scipy pillow' >&2
exit 1
