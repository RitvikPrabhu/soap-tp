#!/bin/bash
# Run on the login node; borrow the verified ROCm stack read-only.
set -euo pipefail

root=$(realpath "$(dirname "$0")/../..")
env=${1:?Usage: bash experiments/reference/setup.sh /absolute/path/to/new-reference-env}
test ! -e "$env"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
"$root/.venv/bin/python" "$root/experiments/reference/check_sources.py"

"$root/.venv/bin/python" -m venv "$env"
site=$("$env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
"$root/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))' > "$site/verified-rocm.pth"

# --no-deps prevents pip from replacing the borrowed Torch/ROCm stack.
"$env/bin/python" -m pip install --no-deps \
    numpy==1.26.4 absl-py==2.3.1 einops==0.8.1 \
    packaging==26.0 psutil==7.2.2 PyYAML==6.0.3

# Use the complete source trees directly, without building CUDA-only extensions.
printf '%s\n' "$root/experiments/reference/SOAP" "$root/experiments/reference/Megatron-Canzona" \
    "$root/experiments/reference/Emerging-Optimizers" > "$site/reference-sources.pth"
