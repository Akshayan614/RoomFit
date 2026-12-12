#!/bin/bash
# Build the splat stage's environment at RoomFit/.venv-splat.
#
# It is a thin virtual environment on top of the DA3 / SAM3 environment: that environment's packages
# (PyTorch above all) are used read-only through a .pth file, and gsplat is installed only here, so
# the base environment is not changed.
#
#   pipeline/setup_splat_env.sh /path/to/da3-environment/bin/python
#
# gsplat compiles its CUDA code the first time it runs: that needs ninja (installed here) and a CUDA
# toolkit (CUDA_HOME, or /usr/local/cuda-*; roomfit.py finds the latter by itself).
set -euo pipefail
BASE_PYTHON=${1:?usage: setup_splat_env.sh /path/to/da3-environment/bin/python}
cd "$(dirname "$0")/.."
[ -d .venv-splat ] || "$BASE_PYTHON" -m venv .venv-splat
SITE=$(.venv-splat/bin/python -c "import site; print(site.getsitepackages()[0])")
"$BASE_PYTHON" -c "import site; print(site.getsitepackages()[0])" > "$SITE/base_env.pth"
.venv-splat/bin/python -c "import torch; print('torch', torch.__version__)"
.venv-splat/bin/pip install --no-input gsplat==1.5.3 pytorch-msssim
.venv-splat/bin/pip install --no-input --ignore-installed --no-deps ninja   # the ninja binary has to be in this environment's bin/
echo "Done. Test it with: python roomfit.py --scene <name> --only splat,editor"
