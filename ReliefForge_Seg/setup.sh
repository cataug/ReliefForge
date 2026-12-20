#!/usr/bin/env bash
# No writes to the original project environment. Default installs only CPU processing tools.
set -euo pipefail
s="$(cd "$(dirname "$0")" && pwd -P)"
cd "$s"
if [[ -f FILES.sha256 ]]; then sha256sum --quiet -c FILES.sha256; fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONHOME PYTHONPATH
case "${1:-core}" in core|models|cpu-models) ;; *) echo 'Usage: bash setup.sh [core|models|cpu-models]';exit 2;; esac
base="${PYTHON:-$s/../.venv_rfbench/bin/python}"
if ! command -v "$base" >/dev/null; then base=python3;fi
if [[ ! -x .venv/bin/python ]]; then
 "$base" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,13), "Python 3.10 through 3.13 required"'
 "$base" -m venv .venv
 # Place existing packages after the private site-packages directory.
 "$base" -I -c 'import sys,os;print("\n".join(p for p in sys.path if os.path.isdir(p) and p.endswith(("/site-packages","/dist-packages"))))' > .venv/parent-libs
 vlib="$(.venv/bin/python -I -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
 cp .venv/parent-libs "$vlib/rfseg_parent.pth"
fi
py="$s/.venv/bin/python"
"$py" -I -c 'import sys; assert sys.prefix != sys.base_prefix'
if ! "$py" -I -c 'import numpy,scipy,skimage,PIL,pycocotools.mask' 2>/dev/null; then
 "$py" -I -m pip install -r requirements.txt
fi
"$py" -I -c 'import numpy,scipy,skimage,PIL,pycocotools.mask;print("CPU ready",numpy.__version__,scipy.__version__,skimage.__version__)'
if [[ "${1:-core}" != core ]];then
 if ! "$py" -I -c 'import torch,torchvision;assert tuple(map(int,torch.__version__.split(".")[:2]))>=(2,6)' 2>/dev/null; then
  if [[ "$1" != cpu-models ]]; then
   echo 'Use a parent Python with matching torch >=2.6 and torchvision, or run bash setup.sh cpu-models.';exit 2
  fi
  "$py" -I -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu torchvision==0.21.0+cpu
 fi
 if ! "$py" -I -c 'import segmentation_models_pytorch as s,segment_anything; assert hasattr(s,"Segformer")' 2>/dev/null; then
  "$py" -I -m pip install -r requirements-models.txt
 fi
 "$py" -I -c 'import torch,torchvision,segmentation_models_pytorch as s,segment_anything;print("Neural ready",torch.__version__,torchvision.__version__,s.__version__, "CUDA available:",torch.cuda.is_available())'
fi
"$py" -I -m pip freeze --all > .venv/resolved.txt
