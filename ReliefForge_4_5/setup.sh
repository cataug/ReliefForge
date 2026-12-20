#!/usr/bin/env bash
# Optional dependency install. Confined to a project-private virtual environment.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
cd "$here"
sha256sum --quiet -c FILES.sha256
unset PYTHONPATH PYTHONHOME
exe="${PYTHON:-python3}"
"$exe" -I -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,13), "Choose Python 3.10 to 3.13 for this lock file"'
if [[ -e .venv && ! -f .venv/.rf45env ]]; then
    echo "Use a fresh directory, .venv already exists.";exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
    "$exe" -m venv .venv
    touch .venv/.rf45env
fi
.venv/bin/python -m pip --disable-pip-version-check install --timeout 40 --retries 2 --only-binary=:all: -r requirements.txt
.venv/bin/python -I -c 'import scipy,numpy; print("NumPy",numpy.__version__,"SciPy",scipy.__version__)'
