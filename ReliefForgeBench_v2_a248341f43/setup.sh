#!/usr/bin/env bash
set -euo pipefail
rf_code_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
rf_root="${1:-/home/tahiti/ReliefForge}"
rf_base_python="${RF_BASE_PYTHON:-/home/tahiti/Malashin_Projects/.venv_a100/bin/python}"
if [ ! -x "$rf_base_python" ]; then rf_base_python="$(command -v python3)"; fi
rf_env="$rf_root/.venv_rfbench"
mkdir -p "$rf_root"
if [ ! -x "$rf_env/bin/python" ]; then "$rf_base_python" -m venv --system-site-packages "$rf_env"; fi
# An isolated overlay reuses the existing torch/CUDA install, without changing the parent venv.
"$rf_base_python" - "$rf_env" <<'PY'
import json,site,sys,sysconfig
from pathlib import Path
overlay=Path(sys.argv[1])
target=next(overlay.glob('lib/python*/site-packages'))
paths=[p for p in site.getsitepackages() if Path(p).exists()]
(target/'reliefforge_parent.pth').write_text('\n'.join(paths)+'\n')
print('Reusing packages from:',paths)
PY
rf_python="$rf_env/bin/python"
if ! "$rf_python" -c 'import torch; print("Torch",torch.__version__,"CUDA",torch.cuda.is_available())'; then
  "$rf_python" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
fi
"$rf_python" -m pip install -r "$rf_code_dir/requirements.txt"
if ! "$rf_python" -c 'import torch,torchvision'; then
  rf_tv_version="$("$rf_python" -c 'import torch; v=torch.__version__.split("+")[0].split("."); assert v[0]=="2"; print("0."+str(int(v[1])+15)+".0")')"
  rf_torch_index="$("$rf_python" -c 'import torch; print("https://download.pytorch.org/whl/"+("cu"+torch.version.cuda.replace(".","") if torch.version.cuda else "cpu"))')"
  "$rf_python" -m pip install --ignore-installed --no-deps "torchvision==$rf_tv_version" --index-url "$rf_torch_index"
fi
"$rf_python" -c 'import torch,torchvision; print("torch",torch.__version__,"torchvision",torchvision.__version__)'
if ! "$rf_python" - <<'RF_DA3_VERSION'
import importlib.metadata,json
try:
    info=json.loads(importlib.metadata.distribution('depth-anything-3').read_text('direct_url.json') or '{}')
    assert info.get('vcs_info',{}).get('commit_id')=='3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
except (importlib.metadata.PackageNotFoundError,ValueError,AssertionError):
    raise SystemExit(1)
print('Reusing pinned Depth Anything 3 install')
RF_DA3_VERSION
then
  "$rf_python" -m pip install --no-deps 'git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
fi
"$rf_python" - "$rf_code_dir" "$rf_root" <<'PY'
from pathlib import Path
import shlex,sys
folder,root=map(Path,sys.argv[1:])
python=root/'.venv_rfbench/bin/python'
script='#!/usr/bin/env bash\nset -euo pipefail\nif [ "${1:-}" = adaptive ]; then\n export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\nfi\ncd '+shlex.quote(str(folder))+'\n'+shlex.quote(str(python))+' -u -m rfbench "$@"\n'
launcher=root/'rfbench.sh'
launcher.write_text(script)
launcher.chmod(0o755)
print('Launcher:',launcher)
PY
nice -n 15 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 bash "$rf_root/rfbench.sh" selftest
printf '\nReady. Adaptive foreground run:\n  bash %q adaptive --root %q\n' "$rf_root/rfbench.sh" "$rf_root"
