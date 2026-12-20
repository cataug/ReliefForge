#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
cd "$D"
for py in "$D/../.venv_rfbench/bin/python" /home/tahiti/Malashin_Projects/.venv_a100/bin/python python3; do
 if "$py" -c 'import numpy,pandas,scipy,sklearn,PIL,matplotlib' 2>/dev/null; then
 echo "Python $py"
 "$py" - <<'PY'
from importlib.util import find_spec
print('Unavailable optional modules:',[m for m in ['torch','timm','segmentation_models_pytorch','transformers','pymoo','pywt','skimage','pycocotools'] if not find_spec(m)])
PY
 exec "$py" -Bu main.py "$@"
 fi
done
echo 'Need existing Python with numpy pandas scipy sklearn Pillow matplotlib' >&2
exit 2
