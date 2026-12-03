#!/bin/bash
# Login-node only. Borrow both provisioned environments without modifying either.
set -euo pipefail

repo=$(realpath "$(dirname "$0")/../..")
root=${1:?Usage: bash experiments/training/setup.sh /absolute/training-root [reference-env] [application-root]}
reference=${2:-/lustre/orion/gen150/scratch/$USER/soap-reference-20261203-v001/env}
applications=${3:-/lustre/orion/gen150/scratch/$USER/soap-applications-qwen3-20261203-v001}
test "${root:0:1}" = /
test ! -e "$root/env"

"$reference/bin/python" "$repo/experiments/reference/check_sources.py"
mkdir -p "$root/results" "$root/cache" "$root/tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

"$reference/bin/python" -m venv "$root/env"
site=$("$root/env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')

# Reuse the source paths and qualified Torch stack already selected by reference setup.
"$reference/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))' > "$site/provisioned.pth"
"$applications/env/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))' >> "$site/provisioned.pth"
cat "$reference"/lib/python*/site-packages/*.pth >> "$site/provisioned.pth"

# Adding a borrowed site directory does not process its editable-install .pth files.
printf '%s\n' "$repo/src" >> "$site/provisioned.pth"

"$root/env/bin/python" -m pip freeze > "$root/requirements-resolved.txt"
